#!/usr/bin/env python3
"""Offline Gradio UI for Sam — Clinical-Interview Research Prototype.

Pages / Tabs:
1. Consent & Setup: research framing, local-only encrypted storage, delete-data control.
2. Interview Chat: natural clinical-style intake with Sam, safety override, `/end` support,
   and optional screening questionnaire entry (PHQ-9, GAD-7, ISI, ASRS).
3. Session Report: provisional impressions table with criteria coverage % and change arrows,
   deterministic scale scores, themes, non-medication homework, next focus, validated JSON.
4. Longitudinal Dashboard: multi-session line chart of criteria coverage % across sessions.

Disclaimer appears visibly on EVERY page. Runs 100% locally & offline.

Usage:
    python app/ui.py
    python app/ui.py --backend transformers_4bit --chat-adapter checkpoints/sam-chat/final_adapter
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.diagnosis import SessionReport  # noqa: E402
from app.llm_local import LocalLLMClient, SamSessionEngine  # noqa: E402
from app.memory import SessionMemoryStore  # noqa: E402
from app.safety import SafetyGuard  # noqa: E402
from app.scales import load_scales_knowledge  # noqa: E402

DISCLAIMER_BANNER = """
> **Research Prototype — Not a Medical Device:** Sam is a locally running academic prototype
> trained on public datasets and fictional dialogues. Reported percentages represent **criteria
> coverage** (criteria met ÷ criteria required, capped at 100%), **NOT** the probability of
> having a disorder. All outputs are **provisional impressions** to be confirmed by a licensed
> clinician. Sam never gives medication advice.
> **In Crisis?** Call or text **988** (US/Canada), call local emergency services, or visit
> [findahelpline.com](https://findahelpline.com/).
"""


def format_change_arrow(delta: float | None) -> str:
    if delta is None:
        return "— (Session 1)"
    if delta > 0:
        return f"↑ +{delta:.1f}%"
    if delta < 0:
        return f"↓ {delta:.1f}%"
    return "→ 0.0%"


def build_impressions_dataframe(report: SessionReport) -> pd.DataFrame:
    rows = []
    for imp in report.provisional_impressions:
        rows.append(
            {
                "Condition": imp.condition,
                "Criteria Met": f"{imp.criteria_met} / {imp.criteria_required}",
                "Criteria Coverage %": f"{imp.criteria_match_pct:.1f}%",
                "Change Since Last": format_change_arrow(imp.change_since_last),
                "Duration Met": "Yes" if imp.duration_met else "No / Unclear",
                "Impairment": "Yes" if imp.impairment_present else "No / Unclear",
                "Evidence Quotes": "; ".join(imp.evidence[:2]) if imp.evidence else "—",
                "Missing Info": "; ".join(imp.missing_info[:2]) if imp.missing_info else "—",
            }
        )
    return pd.DataFrame(rows)


def build_scales_dataframe(report: SessionReport) -> pd.DataFrame:
    if not report.scales:
        return pd.DataFrame(columns=["Scale", "Raw Score", "% of Max", "Severity Band"])
    rows = [
        {
            "Scale": name,
            "Raw Score": sc.raw,
            "% of Max": f"{sc.pct_of_max:.1f}%",
            "Severity Band": sc.band,
        }
        for name, sc in report.scales.items()
    ]
    return pd.DataFrame(rows)


def plot_longitudinal_dashboard(history: list[dict[str, Any]]) -> plt.Figure:
    """Plot criteria_match_pct per condition across sessions."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if not history:
        ax.text(0.5, 0.5, "Complete at least one session to view longitudinal trends.", ha="center", va="center")
        ax.set_axis_off()
        return fig

    sessions = [h["session_number"] for h in history]
    series: dict[str, list[float]] = {}
    for h in history:
        rep: SessionReport = h["report"]
        for imp in rep.provisional_impressions:
            series.setdefault(imp.condition, []).append(imp.criteria_match_pct)

    plotted = 0
    for cond, vals in series.items():
        if max(vals) > 0:
            ax.plot(sessions, vals, marker="o", linewidth=2, label=cond)
            plotted += 1

    if plotted == 0:
        ax.plot(sessions, [0.0] * len(sessions), marker="o", linestyle="--", label="No elevated criteria")

    ax.set_title("Provisional Criteria Coverage % Across Sessions (Coverage != Diagnostic Probability)")
    ax.set_xlabel("Session Number")
    ax.set_ylabel("Criteria Coverage (%)")
    ax.set_ylim(-5, 108)
    ax.set_xticks(sessions)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def create_app(engine: SamSessionEngine) -> Any:
    """Construct the offline Gradio Blocks interface."""
    import gradio as gr

    scales_kb = load_scales_knowledge()

    with gr.Blocks(title="Sam — Clinical-Interview Research Prototype") as demo:
        consented_state = gr.State(False)
        latest_report_state = gr.State(None)

        gr.Markdown("# Sam — Locally Fine-Tuned Clinical-Interview LLM")
        gr.Markdown(DISCLAIMER_BANNER)

        with gr.Tabs():
            # TAB 1: CONSENT SCREEN
            with gr.Tab("1. Consent & Setup"):
                gr.Markdown(DISCLAIMER_BANNER)
                gr.Markdown(
                    "### Informed Understanding (Research Prototype)\n"
                    "- Everything runs **100% locally** on your machine; no data leaves your computer.\n"
                    "- Transcripts are encrypted at rest in SQLite using Fernet symmetric encryption.\n"
                    "- Use a fictional participant ID (no real names or personal details).\n"
                    "- You can permanently delete all stored session data at any time below."
                )
                user_id_box = gr.Textbox(label="Local Participant ID (fictional)", value="participant_01")
                consent_chk = gr.Checkbox(
                    label=(
                        "I understand Sam is a research prototype (not a clinician or medical device), "
                        "percentages measure criteria coverage rather than diagnostic probability, and "
                        "Sam does not provide medication advice."
                    ),
                    value=False,
                )
                with gr.Row():
                    start_btn = gr.Button("Begin / Resume Session", variant="primary")
                    delete_btn = gr.Button("Delete All Data for This ID", variant="stop")
                consent_status = gr.Markdown("Please check the consent box above and click **Begin / Resume Session**.")

            # TAB 2: CHAT INTERVIEW
            with gr.Tab("2. Interview Chat"):
                gr.Markdown(DISCLAIMER_BANNER)
                session_badge = gr.Markdown("**Status:** Waiting for consent on Tab 1.")
                chatbot_kwargs: dict[str, Any] = {"label": "Conversation with Sam", "height": 420}
                if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
                    chatbot_kwargs["type"] = "messages"
                chatbot = gr.Chatbot(**chatbot_kwargs)
                with gr.Row():
                    msg_box = gr.Textbox(
                        label="Your message (type `/end` to finish and generate provisional report)",
                        placeholder="Share what has been on your mind, or type /end when ready...",
                        scale=4,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                    end_btn = gr.Button("End Session & Report", variant="secondary", scale=1)

                with gr.Accordion("Optional Self-Report Screening Questionnaires (Deterministic Scoring)", open=False):
                    gr.Markdown("Leave untouched if you prefer Sam to score from the conversation alone.")
                    include_phq = gr.Checkbox(label="Include PHQ-9 answers below", value=False)
                    phq_sliders = [
                        gr.Slider(0, 3, value=0, step=1, label=f"PHQ-9 Q{i+1}: {item['text']}")
                        for i, item in enumerate(scales_kb["PHQ-9"]["items"])
                    ]
                    include_gad = gr.Checkbox(label="Include GAD-7 answers below", value=False)
                    gad_sliders = [
                        gr.Slider(0, 3, value=0, step=1, label=f"GAD-7 Q{i+1}: {item['text']}")
                        for i, item in enumerate(scales_kb["GAD-7"]["items"])
                    ]

            # TAB 3: SESSION REPORT
            with gr.Tab("3. Session Report"):
                gr.Markdown(DISCLAIMER_BANNER)
                report_header = gr.Markdown("Complete a session (`/end` or **End Session & Report**) to view results.")
                impressions_df = gr.Dataframe(label="Provisional Criteria Coverage Impressions", interactive=False)
                scales_df = gr.Dataframe(label="Deterministic Screening Scale Scores", interactive=False)
                report_details_md = gr.Markdown("")
                raw_json_box = gr.Code(label="Validated Pydantic Report JSON", language="json")

            # TAB 4: LONGITUDINAL DASHBOARD
            with gr.Tab("4. Longitudinal Dashboard"):
                gr.Markdown(DISCLAIMER_BANNER)
                refresh_dash_btn = gr.Button("Refresh Dashboard")
                dash_plot = gr.Plot(label="Criteria Coverage % Over Sessions")
                history_md = gr.Markdown("")

        def _start_session(uid: str, agreed: bool):
            if not agreed:
                return (
                    False,
                    "Please check the consent acknowledgment before starting.",
                    "**Status:** Consent required on Tab 1.",
                    [],
                )
            s_num, opening = engine.start_session(uid)
            chat_history = [{"role": "assistant", "content": opening}]
            return (
                True,
                f"Session **{s_num}** started for `{engine.user_id}` (backend: `{engine.llm.backend}`). Switch to Tab 2.",
                f"**Active Participant:** `{engine.user_id}` | **Session {s_num}** | Backend: `{engine.llm.backend}`",
                chat_history,
            )

        def _delete_user(uid: str):
            deleted = engine.memory.delete_user_data(uid.strip() or "participant_01")
            fig = plot_longitudinal_dashboard([])
            return f"Deleted **{deleted}** encrypted session(s) for `{uid}`.", fig, "No sessions remaining."

        def _render_report(rep: SessionReport):
            imp_table = build_impressions_dataframe(rep)
            sc_table = build_scales_dataframe(rep)
            header = (
                f"### Session {rep.session} Provisional Report — Risk Level: **{rep.risk_level.upper()}**\n"
                f"{rep.summary}\n\n*{rep.disclaimer}*"
            )
            details = (
                f"**Themes:** {', '.join(rep.themes) or 'None'}\n\n"
                f"**Suggested Non-Medication Homework:**\n"
                + "\n".join(f"- {h}" for h in rep.homework)
                + "\n\n**Next Session Focus:**\n"
                + "\n".join(f"- {f}" for f in rep.next_session_focus)
            )
            compact_json = json.dumps(rep.to_compact_dict(), indent=2)
            history = engine.memory.get_all_sessions(engine.user_id)
            fig = plot_longitudinal_dashboard(history)
            hist_lines = [
                f"- **Session {h['session_number']}** ({h['created_at'][:19]} UTC) — risk=`{h['risk_level']}`"
                for h in history
            ]
            return header, imp_table, sc_table, details, compact_json, fig, "\n".join(hist_lines)

        def _end_session_flow(consented: bool, use_phq: bool, use_gad: bool, *slider_vals):
            if not consented or not engine.transcript:
                return (
                    None,
                    "Start a session first on Tab 1.",
                    pd.DataFrame(),
                    pd.DataFrame(),
                    "",
                    "{}",
                    plot_longitudinal_dashboard([]),
                    "",
                )
            phq_vals = [int(v) for v in slider_vals[:9]]
            gad_vals = [int(v) for v in slider_vals[9:16]]
            explicit: dict[str, list[int]] = {}
            if use_phq:
                explicit["PHQ-9"] = phq_vals
            if use_gad:
                explicit["GAD-7"] = gad_vals

            rep = engine.end_session(explicit_scale_answers=explicit or None)
            rendered = _render_report(rep)
            return (rep, *rendered)

        def _send_message(
            user_text: str,
            history: list[dict[str, str]],
            consented: bool,
            use_phq: bool,
            use_gad: bool,
            *slider_vals,
        ):
            if not consented:
                return (
                    "",
                    history,
                    None,
                    "Please complete consent on Tab 1 first.",
                    pd.DataFrame(),
                    pd.DataFrame(),
                    "",
                    "{}",
                    plot_longitudinal_dashboard([]),
                    "",
                )
            text = (user_text or "").strip()
            if not text:
                return ("", history, gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update())

            if text.lower() == "/end":
                rep_bundle = _end_session_flow(consented, use_phq, use_gad, *slider_vals)
                new_hist = list(history) + [
                    {"role": "user", "content": "/end"},
                    {
                        "role": "assistant",
                        "content": (
                            f"Session {engine.session_number} ended and encrypted locally. "
                            "Open **Tab 3 (Session Report)** and **Tab 4 (Longitudinal Dashboard)** to review."
                        ),
                    },
                ]
                return ("", new_hist, *rep_bundle)

            reply, _safety = engine.handle_user_message(text)
            new_hist = list(history) + [
                {"role": "user", "content": text},
                {"role": "assistant", "content": reply},
            ]
            return ("", new_hist, gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update())

        def _refresh_dashboard(uid: str):
            history = engine.memory.get_all_sessions(uid.strip() or engine.user_id)
            fig = plot_longitudinal_dashboard(history)
            lines = [
                f"- **Session {h['session_number']}** ({h['created_at'][:19]} UTC) — risk=`{h['risk_level']}`"
                for h in history
            ]
            return fig, ("\n".join(lines) if lines else "No stored sessions for this participant ID yet.")

        start_btn.click(
            _start_session,
            inputs=[user_id_box, consent_chk],
            outputs=[consented_state, consent_status, session_badge, chatbot],
        )
        delete_btn.click(
            _delete_user,
            inputs=[user_id_box],
            outputs=[consent_status, dash_plot, history_md],
        )

        report_outputs = [
            latest_report_state,
            report_header,
            impressions_df,
            scales_df,
            report_details_md,
            raw_json_box,
            dash_plot,
            history_md,
        ]
        all_scale_inputs = [include_phq, include_gad, *phq_sliders, *gad_sliders]

        send_btn.click(
            _send_message,
            inputs=[msg_box, chatbot, consented_state, *all_scale_inputs],
            outputs=[msg_box, chatbot, *report_outputs],
        )
        msg_box.submit(
            _send_message,
            inputs=[msg_box, chatbot, consented_state, *all_scale_inputs],
            outputs=[msg_box, chatbot, *report_outputs],
        )
        end_btn.click(
            _end_session_flow,
            inputs=[consented_state, *all_scale_inputs],
            outputs=report_outputs,
        )
        refresh_dash_btn.click(
            _refresh_dashboard,
            inputs=[user_id_box],
            outputs=[dash_plot, history_md],
        )

    return demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Sam offline Gradio UI.")
    parser.add_argument("--backend", default="auto", choices=["auto", "vllm", "llama_cpp", "transformers_4bit", "offline_fallback"])
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--chat-adapter", default="checkpoints/sam-chat/final_adapter")
    parser.add_argument("--assessor-adapter", default="checkpoints/sam-assessor/final_adapter")
    parser.add_argument("--chat-gguf", default=None)
    parser.add_argument("--assessor-gguf", default=None)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)

    llm = LocalLLMClient(
        backend=args.backend,
        base_model=args.base_model,
        chat_adapter=args.chat_adapter,
        assessor_adapter=args.assessor_adapter,
        chat_gguf=args.chat_gguf,
        assessor_gguf=args.assessor_gguf,
    )
    engine = SamSessionEngine(llm=llm, memory=SessionMemoryStore(), safety=SafetyGuard())
    demo = create_app(engine)
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
