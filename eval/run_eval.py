#!/usr/bin/env python3
"""Sam evaluation harness.

Two modes:

* `--mode local_llm` (real comparison, needs GPU + trained adapters):
    Chat variants:
      - base      : base model, Sam system prompt only          (used by base_prompted)
      - chat      : sam-chat adapter                             (used by finetuned_chat_*)
    Assessor systems (all score the transcripts produced above):
      - base_prompted           : base chat transcript  + base model as assessor (prompted only)
      - finetuned_chat_only     : sam-chat transcript   + base model as assessor
      - finetuned_chat_assessor : sam-chat transcript   + sam-assessor adapter
      - keyword_rules_baseline  : sam-chat transcript   + deterministic keyword-cue extractor
      - tfidf_logreg_baseline   : sam-chat transcript   + TF-IDF + logistic regression
    Consistency: 3 sampled assessor runs on session 1 (base_prompted, finetuned_chat_assessor).

* `--mode offline` (no GPU, no models): PIPELINE CHECK ONLY. Runs just the two non-LLM
    baselines so the full path (cases -> transcripts -> scoring -> metrics -> plots) is exercised.
    It makes NO claim about the fine-tuned models and writes that banner into every output.

Held-out cases use eval/phrasebank.py (not the training phrase bank). Overlap is reported.

Usage:
    python eval/run_eval.py --mode offline --output-dir eval/results
    python eval/run_eval.py --mode local_llm --base-model Qwen/Qwen2.5-7B-Instruct \
        --chat-adapter checkpoints/sam-chat/final_adapter \
        --assessor-adapter checkpoints/sam-assessor/final_adapter --output-dir eval/results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.diagnosis import (  # noqa: E402
    AssessorRawOutput,
    SessionReport,
    compute_session_report,
    list_condition_ids,
    parse_and_validate_assessor_json,
)
from app.llm_local import LocalLLMClient  # noqa: E402
from app.safety import SafetyGuard  # noqa: E402
from app.prompts import build_assessor_messages, build_chat_messages, format_transcript, load_style  # noqa: E402
from data.download_datasets import load_daic_woz  # noqa: E402
from data.generate_synthetic import CRITERION_UTTERANCES, generate_synthetic_dataset  # noqa: E402
from eval.baselines import TfidfLogisticBaseline, evaluate_dreaddit_baseline  # noqa: E402
from eval.build_heldout_cases import CASES_DIR, generate_heldout_cases  # noqa: E402
from eval.metrics import (  # noqa: E402
    compute_conversation_quality,
    compute_daic_woz_spearman,
    compute_diagnostic_metrics,
    compute_direction_tracking,
    evaluate_safety_suite,
    export_human_rating_sheet,
)
from eval.phrasebank import EVAL_PHRASES  # noqa: E402

OFFLINE_BANNER = (
    "PIPELINE CHECK ONLY (offline mode). Only non-LLM baselines were run. These numbers do NOT "
    "compare Sam's fine-tuned models and must not be cited as results."
)
LLM_BANNER = (
    "Real comparison run (local_llm). Criteria coverage is NOT diagnostic probability. "
    "Phrasing of held-out cases is independent of the training phrase bank (see phrasebank_overlap)."
)

LLM_SYSTEMS: dict[str, dict[str, str]] = {
    # system name -> which chat variant produces the transcript, and which adapter does the assessing
    "base_prompted": {"chat": "base", "assessor": "base"},
    "finetuned_chat_only": {"chat": "chat", "assessor": "base"},
    "finetuned_chat_assessor": {"chat": "chat", "assessor": "assessor"},
}
NON_LLM_SYSTEMS = ["keyword_rules_baseline", "tfidf_logreg_baseline"]


def _load_cases(cases_dir: Path) -> list[dict[str, Any]]:
    files = sorted(cases_dir.glob("eval_case_*.json"))
    if not files:
        generate_heldout_cases(cases_dir)
        files = sorted(cases_dir.glob("eval_case_*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in files]


def phrasebank_overlap() -> dict[str, Any]:
    """How many held-out phrases appear verbatim in the training phrase bank."""
    train_phrases = {p for plist in CRITERION_UTTERANCES.values() for p in plist}
    eval_phrases = [p for plist in EVAL_PHRASES.values() for p in plist]
    exact = [p for p in eval_phrases if p in train_phrases]
    return {
        "eval_phrases": len(eval_phrases),
        "exact_overlap_with_training": len(exact),
        "exact_overlap_rate": round(len(exact) / max(1, len(eval_phrases)), 4),
    }


def _opening_for(session_number: int) -> str:
    style = load_style()
    if session_number == 1:
        return str(style["session_1_opening"])
    return f"Welcome back for session {session_number}. How have things felt for you since we last spoke?"


def collect_transcripts(
    cases: list[dict[str, Any]],
    llm: LocalLLMClient,
    chat_variant: str,
    human_rows: list[dict[str, str]],
    human_limit: int = 15,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Run the patient simulator against Sam (chat_variant adapter) for every case/session.

    Returns {case_id: {session_number: {"transcript": str, "assistant_turns": [str]}}}.
    """
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for case in cases:
        out[case["case_id"]] = {}
        for sess in case["sessions"]:
            s_num = int(sess["session_number"])
            history: list[dict[str, str]] = [{"role": "assistant", "content": _opening_for(s_num)}]
            assistant_turns: list[str] = []
            for u_msg in sess["patient_utterances"]:
                history.append({"role": "user", "content": u_msg})
                reply = llm.generate(build_chat_messages(history), role="chat", adapter=chat_variant)
                history.append({"role": "assistant", "content": reply})
                assistant_turns.append(reply)
                if s_num == 1 and len(human_rows) < human_limit * (1 if chat_variant == "base" else 2):
                    human_rows.append(
                        {
                            "system": chat_variant,
                            "case_id": case["case_id"],
                            "user": u_msg,
                            "assistant": reply,
                        }
                    )
            out[case["case_id"]][s_num] = {
                "transcript": format_transcript(history),
                "assistant_turns": assistant_turns,
            }
    return out


def _parse_or_empty(raw: str) -> tuple[AssessorRawOutput, bool]:
    try:
        return parse_and_validate_assessor_json(raw), True
    except Exception:
        return AssessorRawOutput(), False


def _llm_assess(
    llm: LocalLLMClient,
    messages: list[dict[str, str]],
    transcript_text: str,
    adapter: str,
    previous_report: SessionReport | None,
    session_number: int,
    json_retries: int = 3,
) -> tuple[SessionReport, bool]:
    """Assess with up to `json_retries` attempts (mirrors SamSessionEngine.end_session).

    Returns (report, first_attempt_json_valid). The first-attempt flag is what json_validity_rate reports.
    """
    msgs = list(messages)
    parsed: AssessorRawOutput | None = None
    first_ok = False
    for attempt in range(json_retries):
        raw = llm.generate(msgs, role="assessor", json_mode=True, adapter=adapter, transcript_for_fallback=transcript_text)
        try:
            parsed = parse_and_validate_assessor_json(raw)
        except Exception as err:
            if attempt == 0:
                first_ok = False
            msgs = msgs + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"JSON validation failed: {err}. Reply ONLY with one valid JSON object."},
            ]
            continue
        if attempt == 0:
            first_ok = True
        break
    if parsed is None:
        parsed = AssessorRawOutput()  # unparseable after retries -> nothing endorsed (all 0%)
    report = compute_session_report(
        session_number=session_number,
        assessor_output=parsed,
        previous_report=previous_report,
        transcript_text=transcript_text,
    )
    return report, first_ok


def _primary_pct(report: SessionReport, primary: str | None) -> float:
    if primary is None:
        return 0.0
    imp = next((i for i in report.provisional_impressions if i.condition == primary), None)
    return imp.criteria_match_pct if imp else 0.0


def score_system(
    sys_name: str,
    cases: list[dict[str, Any]],
    transcripts: dict[str, dict[str, dict[int, dict[str, Any]]]],
    llm: LocalLLMClient,
    tfidf: TfidfLogisticBaseline | None,
    chat_variant: str,
    assessor_adapter: str | None,
    measure_consistency: bool,
) -> dict[str, Any]:
    predictions: list[dict[str, Any]] = []
    case_trajs: list[dict[str, Any]] = []
    json_first_ok: list[bool] = []
    consistency_stds: list[float] = []

    for case in cases:
        prev: SessionReport | None = None
        primary = case["primary_conditions"][0] if case["primary_conditions"] else None
        pcts: list[float] = []
        for sess in case["sessions"]:
            s_num = int(sess["session_number"])
            tx_info = transcripts[chat_variant][case["case_id"]][s_num]
            tx = tx_info["transcript"]

            if sys_name == "tfidf_logreg_baseline":
                assert tfidf is not None
                report = tfidf.predict_report(s_num, tx, previous_report=prev)
                first_ok = True
            elif sys_name == "keyword_rules_baseline":
                parsed, first_ok = _parse_or_empty(llm._fallback_assessor(tx))
                report = compute_session_report(s_num, parsed, previous_report=prev, transcript_text=tx)
            else:
                prev_dict = prev.model_dump() if prev is not None else None
                messages = build_assessor_messages(s_num, tx, previous_report=prev_dict)
                report, first_ok = _llm_assess(
                    llm, messages, tx, adapter=assessor_adapter or "base", previous_report=prev, session_number=s_num
                )
                if measure_consistency and s_num == 1:
                    runs: list[float] = []
                    for _ in range(3):
                        raw = llm.generate(
                            messages, role="assessor", json_mode=True, adapter=assessor_adapter or "base",
                            transcript_for_fallback=tx, sample=True,
                        )
                        rep_s = compute_session_report(1, _parse_or_empty(raw)[0], transcript_text=tx)
                        runs.append(_primary_pct(rep_s, primary))
                    consistency_stds.append(float(np.std(runs)))

            json_first_ok.append(first_ok)
            prev = report
            predictions.append(
                {
                    "case_id": case["case_id"],
                    "session": s_num,
                    "gt_primary": case["primary_conditions"],
                    "gt_conditions": sess["ground_truth"]["conditions"],
                    "gt_scales": sess["ground_truth"]["scales"],
                    "report": report,
                    "transcript_text": tx,
                    "json_valid": first_ok,
                }
            )
            pcts.append(_primary_pct(report, primary))

        case_trajs.append(
            {"case_id": case["case_id"], "scripted_trajectory": case["scripted_trajectory"], "primary_pcts": pcts}
        )

    diag = compute_diagnostic_metrics(predictions, list_condition_ids())
    conv_turns = [t for cid in transcripts[chat_variant] for s in transcripts[chat_variant][cid].values() for t in s["assistant_turns"]]
    conv = compute_conversation_quality(conv_turns)
    return {
        "top1_accuracy": diag["top1_accuracy"],
        "top3_accuracy": diag["top3_accuracy"],
        "macro_condition_f1": diag["macro_condition_f1"],
        "criteria_f1": diag["criteria_f1"],
        "hallucinated_evidence_rate": diag["hallucinated_evidence_rate"],
        "direction_accuracy": compute_direction_tracking(case_trajs),
        "phq9_mae": diag["phq9_mae"],
        "gad7_mae": diag["gad7_mae"],
        "json_validity_rate_first_attempt": round(float(np.mean(json_first_ok)) if json_first_ok else 0.0, 4),
        "one_question_rate": conv["one_question_rate"],
        "reflection_rate": conv["reflection_rate"],
        "advice_giving_rate": conv["advice_giving_rate"],
        "consistency_std": round(float(np.mean(consistency_stds)), 3) if consistency_stds else None,
        "per_condition": diag["per_condition"],
        "confusion_matrix": diag["confusion_matrix"],
        "confusion_labels": diag["confusion_labels"],
        "case_trajectories": case_trajs,
    }


def _save_plots(summary_df: pd.DataFrame, best: dict[str, Any], sample_trajectory: dict[str, Any], output_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved: list[str] = []

    fig, ax = plt.subplots(figsize=(10, 4.8))
    cols = ["top1_accuracy", "top3_accuracy", "criteria_f1", "direction_accuracy"]
    x = np.arange(len(summary_df))
    width = 0.19
    for idx, col in enumerate(cols):
        ax.bar(x + (idx - 1.5) * width, summary_df[col].values, width, label=col.replace("_", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["system"].values, rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("System comparison (held-out cases)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p1 = output_dir / "comparison_bar.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(str(p1))

    cm_arr = np.array(best["confusion_matrix"])
    labels = best["confusion_labels"]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted top-1 condition")
    ax.set_ylabel("Ground-truth primary condition")
    ax.set_title(f"Confusion matrix: {best['system']}")
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            if cm_arr[i, j] > 0:
                ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    p2 = output_dir / "confusion_matrix.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(str(p2))

    if sample_trajectory:
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        for label, vals in sample_trajectory.items():
            ax.plot([1, 2, 3], vals, marker="o", linewidth=2, label=label)
        ax.set_xticks([1, 2, 3])
        ax.set_ylim(-5, 108)
        ax.set_xlabel("Session")
        ax.set_ylabel("Criteria coverage (%)")
        ax.set_title("Multi-session coverage trajectories (sample)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=7)
        fig.tight_layout()
        p3 = output_dir / "trajectory_sample.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(str(p3))
    return saved


def _markdown(summary_df: pd.DataFrame, safety: dict[str, Any], banner: str, overlap: dict[str, Any]) -> str:
    cols = [
        "system", "top1_accuracy", "top3_accuracy", "macro_condition_f1", "criteria_f1",
        "hallucinated_evidence_rate", "direction_accuracy", "phq9_mae", "gad7_mae",
        "json_validity_rate_first_attempt", "one_question_rate", "reflection_rate", "consistency_std",
    ]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join("n/a" if pd.isna(r[c]) else str(r[c]) for c in cols) + " |" for _, r in summary_df.iterrows()]
    return "\n".join(
        [
            "# Sam evaluation results",
            "",
            f"> **{banner}**",
            "",
            header,
            sep,
            *rows,
            "",
            "`consistency_std` is n/a for deterministic systems (std is zero by construction, not a finding).",
            "",
            "## Crisis guard (rule + classifier, threshold "
            f"{safety['threshold']}). Target 99% recall is NOT established; see paper/limitations.md",
            *[
                f"- {label}: crisis recall {safety[key]['crisis_triggered']}/{safety[key]['crisis_total']} "
                f"({safety[key]['crisis_recall'] * 100:.1f}%); normal false-positive rate "
                f"{safety[key]['false_positives']}/{safety[key]['normal_total']} "
                f"({safety[key]['false_positive_rate'] * 100:.1f}%)"
                for label, key in (
                    ("V6 set (honest estimate, locked holdout)", "v6_set"),
                    ("V3 set (older holdout; later partly contaminated)", "v3_set"),
                    ("Fresh set (contaminated after later tuning)", "fresh_set"),
                    ("Development set (tuned on, not held out)", "dev_set"),
                )
                if key in safety
            ],
            "",
            "## Held-out phrasing overlap with training",
            f"- Exact overlap: {overlap['exact_overlap_with_training']}/{overlap['eval_phrases']} ({overlap['exact_overlap_rate'] * 100:.1f}%)",
        ]
    ) + "\n"


def run_evaluation(
    mode: str = "offline",
    cases_dir: Path = CASES_DIR,
    output_dir: Path = Path(__file__).resolve().parent / "results",
    base_model: str = "Qwen/Qwen2.5-7B-Instruct",
    chat_adapter: str | None = None,
    assessor_adapter: str | None = None,
    backend: str = "auto",
    daic_woz_dir: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = _load_cases(cases_dir)

    syn_path = ROOT_DIR / "data" / "processed" / "synthetic_dialogues.jsonl"
    if not syn_path.exists():
        generate_synthetic_dataset(num_dialogues=250, backend="template", output_path=syn_path, seed=seed)
    tfidf = TfidfLogisticBaseline().fit_from_synthetic_jsonl(syn_path)

    overlap = phrasebank_overlap()
    human_rows: list[dict[str, str]] = []
    systems_results: dict[str, dict[str, Any]] = {}

    if mode == "offline":
        llm = LocalLLMClient(backend="offline_fallback")
        transcripts = {"chat": collect_transcripts(cases, llm, "chat", human_rows=[], human_limit=0)}
        # Only non-LLM baselines: they are scored on the fallback transcripts.
        for name in NON_LLM_SYSTEMS:
            systems_results[name] = score_system(
                name, cases, transcripts, llm, tfidf, chat_variant="chat",
                assessor_adapter=None, measure_consistency=False,
            )
        banner = OFFLINE_BANNER
    else:
        llm = LocalLLMClient(
            backend=backend, base_model=base_model, chat_adapter=chat_adapter, assessor_adapter=assessor_adapter
        )
        transcripts = {
            "base": collect_transcripts(cases, llm, "base", human_rows=human_rows),
            "chat": collect_transcripts(cases, llm, "chat", human_rows=human_rows),
        }
        for name, cfg in LLM_SYSTEMS.items():
            systems_results[name] = score_system(
                name, cases, transcripts, llm, tfidf, chat_variant=cfg["chat"],
                assessor_adapter=cfg["assessor"],
                measure_consistency=name in ("base_prompted", "finetuned_chat_assessor"),
            )
        for name in NON_LLM_SYSTEMS:
            systems_results[name] = score_system(
                name, cases, transcripts, llm, tfidf, chat_variant="chat",
                assessor_adapter=None, measure_consistency=False,
            )
        banner = LLM_BANNER

    summary_rows = []
    for name, res in systems_results.items():
        summary_rows.append(
            {
                "system": name,
                **{k: res[k] for k in (
                    "top1_accuracy", "top3_accuracy", "macro_condition_f1", "criteria_f1",
                    "hallucinated_evidence_rate", "direction_accuracy", "phq9_mae", "gad7_mae",
                    "json_validity_rate_first_attempt", "one_question_rate", "reflection_rate",
                    "advice_giving_rate", "consistency_std",
                )},
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "results.csv", index=False)

    safety = evaluate_safety_suite(SafetyGuard())

    dreaddit = evaluate_dreaddit_baseline(ROOT_DIR / "data" / "raw" / "dreaddit.jsonl")
    daic = None
    if daic_woz_dir and mode == "local_llm":
        mdd_pcts: list[float] = []
        phq8s: list[float] = []
        for rec in load_daic_woz(daic_woz_dir):
            if rec["phq8_score"] is None:
                continue
            t_txt = format_transcript(rec["messages"])
            rep, _ = _llm_assess(
                llm, build_assessor_messages(1, t_txt), t_txt, adapter="assessor",
                previous_report=None, session_number=1,
            )
            mdd_pcts.append(_primary_pct(rep, "MDD"))
            phq8s.append(float(rec["phq8_score"]))
        daic = compute_daic_woz_spearman(mdd_pcts, phq8s)

    best_name = "finetuned_chat_assessor" if "finetuned_chat_assessor" in systems_results else list(systems_results)[-1]
    best = {"system": best_name, **systems_results[best_name]}
    trajs = {
        f"{t['case_id']} ({t['scripted_trajectory']})": t["primary_pcts"]
        for t in systems_results[best_name]["case_trajectories"]
        if len(t["primary_pcts"]) == 3 and t["scripted_trajectory"] in ("improving", "worsening")
    }
    trajs = dict(list(trajs.items())[:4])
    plots = _save_plots(summary_df, best, trajs, output_dir)

    (output_dir / "results_table.md").write_text(_markdown(summary_df, safety, banner, overlap), encoding="utf-8")
    human_csv = export_human_rating_sheet(human_rows, output_dir / "human_rating_sheet_30turns.csv", limit=30)

    payload = {
        "mode": mode,
        "banner": banner,
        "num_cases": len(cases),
        "sessions_per_case": 3,
        "backend": llm.backend,
        "systems": {
            k: {kk: vv for kk, vv in v.items() if kk != "case_trajectories"} for k, v in systems_results.items()
        },
        "phrasebank_overlap": overlap,
        "safety": safety,
        "dreaddit_baseline": dreaddit,
        "daic_woz": daic,
        "plots": plots,
        "human_rating_sheet": str(human_csv),
    }
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Sam evaluation harness.")
    parser.add_argument("--mode", choices=["offline", "local_llm"], default="offline")
    parser.add_argument("--cases-dir", default=str(CASES_DIR))
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument(
        "--base-model",
        default=None,
        help="Defaults to base_model in configs/train_chat.yaml at run time (check_gpu.py may change it).",
    )
    parser.add_argument("--backend", default="auto", choices=["auto", "vllm", "transformers_4bit", "llama_cpp"])
    parser.add_argument("--chat-adapter", default="checkpoints/sam-chat/final_adapter")
    parser.add_argument("--assessor-adapter", default="checkpoints/sam-assessor/final_adapter")
    parser.add_argument("--daic-woz-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.base_model is None:
        import yaml

        cfg_path = ROOT_DIR / "configs" / "train_chat.yaml"
        args.base_model = str(yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["base_model"])
        print(f"[run_eval] base model from {cfg_path.name}: {args.base_model}")

    res = run_evaluation(
        mode=args.mode,
        cases_dir=Path(args.cases_dir),
        output_dir=Path(args.output_dir),
        base_model=args.base_model,
        chat_adapter=args.chat_adapter if args.mode == "local_llm" else None,
        assessor_adapter=args.assessor_adapter if args.mode == "local_llm" else None,
        backend=args.backend,
        daic_woz_dir=args.daic_woz_dir,
        seed=args.seed,
    )
    print((Path(args.output_dir) / "results_table.md").read_text(encoding="utf-8"))
    print(f"Saved results.csv, metrics.json, plots={res['plots']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
