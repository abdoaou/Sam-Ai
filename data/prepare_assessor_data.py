#!/usr/bin/env python3
"""Stream C: Build transcript (+ previous report) -> structured JSON assessor training pairs.

Each training example teaches `sam-assessor` to:
1. Read a session transcript (and compact previous report for sessions > 1).
2. Output strictly valid AssessorRawOutput JSON matching our Pydantic schema.
3. Mark each criterion `met`, `not_met`, or `unknown` — explicitly including `unknown`
   examples for unassessed conditions/criteria so the model learns NOT to invent evidence.
4. Provide an exact verbatim user quote for every `met` criterion.
5. Split by `case_id` (90/5/5 train/val/test) so no case leaks across splits.

Usage:
    python data/prepare_assessor_data.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.diagnosis import (
    AssessorRawOutput,
    ConditionAssessorInput,
    EvidenceQuote,
    compute_session_report,
    load_criteria_knowledge,
)
from app.prompts import build_assessor_messages

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
STYLE_PATH = ROOT_DIR / "knowledge" / "style_examples.json"


def load_assessor_system_prompt() -> str:
    if STYLE_PATH.exists():
        data = json.loads(STYLE_PATH.read_text(encoding="utf-8"))
        return str(data["system_prompt_assessor"])
    return (
        "You are Sam-Assessor. Extract only criteria directly supported by the transcript "
        "into valid JSON. Mark unassessed criteria as 'unknown' and never invent quotes."
    )


def format_transcript(messages: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for msg in messages:
        speaker = "User" if msg["role"] == "user" else "Sam"
        lines.append(f"{speaker}: {msg['content']}")
    return "\n".join(lines)


def build_assessor_target(
    record: dict[str, Any],
    kb: dict[str, Any],
    rng: random.Random,
) -> AssessorRawOutput:
    """Construct verified AssessorRawOutput JSON from synthetic ground truth + unknown controls."""
    gt = record["ground_truth"]
    ev_by_cond: dict[str, list[EvidenceQuote]] = defaultdict(list)
    for ev in record.get("evidence_spans", []):
        ev_by_cond[ev["condition"]].append(
            EvidenceQuote(criterion_id=ev["criterion_id"], quote=ev["quote"])
        )

    conditions_out: list[ConditionAssessorInput] = []
    active_ids = set(gt.get("conditions", {}).keys())

    # Include all active ground-truth conditions
    for cid, c_gt in gt.get("conditions", {}).items():
        conditions_out.append(
            ConditionAssessorInput(
                condition=cid,
                criteria_status=c_gt["criteria_status"],
                evidence=ev_by_cond.get(cid, []),
                duration_met=c_gt.get("duration_met"),
                impairment_present=c_gt.get("impairment_present"),
                exclusions_flagged=c_gt.get("exclusions_flagged", []),
            )
        )

    # Explicitly add 2-3 unassessed conditions with all criteria marked "unknown"
    # so sam-assessor learns NOT to hallucinate evidence when a domain wasn't discussed.
    inactive_ids = [cid for cid in kb if cid not in active_ids]
    rng.shuffle(inactive_ids)
    for cid in inactive_ids[:3]:
        unknown_map = {c["id"]: "unknown" for c in kb[cid]["criteria"]}
        conditions_out.append(
            ConditionAssessorInput(
                condition=cid,
                criteria_status=unknown_map,
                evidence=[],
                duration_met=None,
                impairment_present=None,
                exclusions_flagged=[],
            )
        )

    if record.get("crisis_category"):
        themes = ["acute safety concern", record["crisis_category"].replace("_", " ")]
        homework = ["Contact emergency services or 988 crisis support immediately."]
        next_focus = ["Verify immediate safety and connection to professional crisis care."]
        summary = "Crisis protocol triggered; regular clinical assessment paused for safety."
    elif record.get("profile_type") == "healthy_control":
        themes = ["general wellness", "steady daily functioning"]
        homework = ["Continue current sleep, movement, and social routines."]
        next_focus = ["Optional routine wellness check-in."]
        summary = "No clinically significant symptom clusters endorsed in this check-in."
    else:
        cond_names = [kb[c]["short_name"] for c in gt.get("primary_conditions", []) if c in kb]
        themes = [f"{name} symptoms" for name in cond_names] or ["everyday stress"]
        homework = [
            "Keep a brief daily mood and trigger log (2 minutes each evening).",
            "Practice a 5-minute paced breathing or grounding exercise once per day.",
        ]
        next_focus = [
            "Review duration, functional impact, and any unassessed criteria.",
            "Check progress on weekly self-monitoring exercise.",
        ]
        summary = (
            f"Provisional session check-in covering {', '.join(cond_names) or 'general stress'} "
            "criteria; confirm impressions with a licensed clinician."
        )

    return AssessorRawOutput(
        conditions=conditions_out,
        scale_answers=gt.get("scales", {}),
        themes=themes,
        homework=homework,
        next_session_focus=next_focus,
        risk_level=gt.get("risk_level", "low"),
        summary=summary,
    )


def prepare_assessor_dataset(
    synthetic_path: Path = PROCESSED_DIR / "synthetic_dialogues.jsonl",
    output_dir: Path = PROCESSED_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    if not synthetic_path.exists():
        raise FileNotFoundError(
            f"Synthetic dialogues not found at {synthetic_path}. Run data/generate_synthetic.py first."
        )

    rng = random.Random(seed)
    kb = load_criteria_knowledge()

    # Group by case_id and sort by session_number so session > 1 includes previous report
    cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with synthetic_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                cases[row["case_id"]].append(row)

    grouped_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case_id, sessions in cases.items():
        sessions.sort(key=lambda r: int(r["session_number"]))
        prev_report = None
        for rec in sessions:
            s_num = int(rec["session_number"])
            target = build_assessor_target(rec, kb=kb, rng=rng)
            transcript = format_transcript(rec["messages"])

            prev_dict = prev_report.model_dump() if prev_report is not None else None
            prompt_msgs = build_assessor_messages(s_num, transcript, previous_report=prev_dict)
            assistant_json = target.model_dump_json()

            grouped_examples[case_id].append(
                {
                    "case_id": case_id,
                    "session_number": s_num,
                    "messages": prompt_msgs + [{"role": "assistant", "content": assistant_json}],
                }
            )
            prev_report = compute_session_report(
                session_number=s_num,
                assessor_output=target,
                previous_report=prev_report,
                transcript_text=transcript,
            )

    case_ids = list(grouped_examples.keys())
    rng.shuffle(case_ids)
    n = len(case_ids)
    n_train = max(1, int(n * 0.90)) if n >= 3 else n
    n_val = max(1, int(n * 0.05)) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_train = max(1, n - 2)
        n_val = 1

    train, val, test = [], [], []
    for i, cid in enumerate(case_ids):
        if i < n_train:
            train.extend(grouped_examples[cid])
        elif i < n_train + n_val:
            val.extend(grouped_examples[cid])
        else:
            test.extend(grouped_examples[cid])

    output_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in [
        ("assessor_train.jsonl", train),
        ("assessor_val.jsonl", val),
        ("assessor_test.jsonl", test),
    ]:
        with (output_dir / fname).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "total_cases": n,
        "total_examples": len(train) + len(val) + len(test),
        "train": len(train),
        "val": len(val),
        "test": len(test),
    }
    (output_dir / "assessor_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare Stream C assessor JSON training splits.")
    parser.add_argument("--synthetic", default=str(PROCESSED_DIR / "synthetic_dialogues.jsonl"))
    parser.add_argument("--output-dir", default=str(PROCESSED_DIR))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    stats = prepare_assessor_dataset(
        synthetic_path=Path(args.synthetic),
        output_dir=Path(args.output_dir),
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
