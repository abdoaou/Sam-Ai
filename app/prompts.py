"""Single source of truth for chat and assessor prompt formats.

Training (data/prepare_assessor_data.py), inference (app/llm_local.py), and
evaluation (eval/run_eval.py) must all build prompts with these functions so that
the fine-tuned adapters see exactly the format they were trained on.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
STYLE_PATH = ROOT_DIR / "knowledge" / "style_examples.json"

ASSESSOR_OUTPUT_INSTRUCTION = "Output strictly valid AssessorRawOutput JSON:"


def load_style() -> dict[str, Any]:
    return json.loads(STYLE_PATH.read_text(encoding="utf-8"))


def chat_system_prompt() -> str:
    return str(load_style()["system_prompt_chat"])


def assessor_system_prompt() -> str:
    return str(load_style()["system_prompt_assessor"])


def format_transcript(messages: list[dict[str, str]]) -> str:
    """Render chat messages as 'User: ...' / 'Sam: ...' lines (system messages skipped)."""
    lines: list[str] = []
    for msg in messages:
        if msg["role"] == "system":
            continue
        speaker = "User" if msg["role"] == "user" else "Sam"
        lines.append(f"{speaker}: {msg['content']}")
    return "\n".join(lines)


def compact_previous_report(report_dict: dict[str, Any] | None) -> dict[str, Any] | None:
    """Compact view of a previous SessionReport used as assessor context.

    Expects a dict with keys: session, provisional_impressions (list of dicts with
    condition / criteria_match_pct), scales (dict of name -> {raw, pct_of_max, band}).
    """
    if report_dict is None:
        return None
    return {
        "session": report_dict["session"],
        "top_impressions": [
            {"condition": i["condition"], "criteria_match_pct": i["criteria_match_pct"]}
            for i in report_dict.get("provisional_impressions", [])
            if i.get("criteria_match_pct", 0) > 0
        ],
        "scales": report_dict.get("scales", {}),
    }


def build_assessor_user_prompt(
    session_number: int,
    transcript_text: str,
    previous_report: dict[str, Any] | None = None,
) -> str:
    parts = [f"Session: {session_number}"]
    compact = compact_previous_report(previous_report)
    if compact is not None:
        parts.append("Previous Session Report:\n" + json.dumps(compact, ensure_ascii=False))
    parts.append("Transcript:\n" + transcript_text)
    parts.append(ASSESSOR_OUTPUT_INSTRUCTION)
    return "\n\n".join(parts)


def build_assessor_messages(
    session_number: int,
    transcript_text: str,
    previous_report: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": assessor_system_prompt()},
        {
            "role": "user",
            "content": build_assessor_user_prompt(session_number, transcript_text, previous_report),
        },
    ]


def build_chat_messages(
    transcript: list[dict[str, str]],
    prior_context: str = "",
) -> list[dict[str, str]]:
    """Chat-model messages: system prompt (+ optional prior-session context) then the dialogue."""
    system = chat_system_prompt()
    if prior_context:
        system = system + "\n\n" + prior_context
    return [{"role": "system", "content": system}] + [
        {"role": m["role"], "content": m["content"]} for m in transcript if m["role"] in ("user", "assistant")
    ]
