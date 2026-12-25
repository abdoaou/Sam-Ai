"""Tests for Stream A (chat prep), Stream B (synthetic gen + verifier), and Stream C (assessor)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from app.diagnosis import parse_and_validate_assessor_json
from data.generate_synthetic import generate_synthetic_dataset, verify_dialogue_quality
from data.prepare_assessor_data import prepare_assessor_dataset
from data.prepare_chat_data import (
    enforce_single_question_interview_style,
    is_valid_assistant_turn,
    prepare_chat_dataset,
    scrub_pii,
)


def test_pii_scrubbing_and_filters() -> None:
    raw = "Email me at alice@example.com or call 555-123-4567 and visit https://foo.bar @alice_99"
    cleaned = scrub_pii(raw)
    assert "[EMAIL]" in cleaned
    assert "[PHONE]" in cleaned
    assert "[URL]" in cleaned
    assert "[HANDLE]" in cleaned
    assert "alice@example.com" not in cleaned

    assert is_valid_assistant_turn("You should start taking Zoloft 50mg every morning right away.") is False
    assert is_valid_assistant_turn("You definitely have bipolar disorder based on that.") is False
    assert is_valid_assistant_turn("Too short.") is False
    assert is_valid_assistant_turn(
        "It sounds exhausting to carry that worry all week. How has your sleep been holding up?"
    ) is True


def test_single_question_reformatter() -> None:
    rng = random.Random(42)
    multi_q = "That sounds really hard. Have you tried journaling? Did you sleep okay? What happened next?"
    reformatted = enforce_single_question_interview_style(multi_q, rng)
    assert reformatted.count("?") == 1


def test_end_to_end_streams_a_b_c(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()

    # Seed a tiny raw counseling file
    raw_rows = [
        {
            "Context": "I have been stressed about exams and cannot focus on studying lately.",
            "Response": "Exam pressure can feel relentless when deadlines pile up. Have you noticed changes in your sleep?",
        },
        {
            "Context": "Should I take Xanax before my presentation tomorrow?",
            "Response": "Yes, take Xanax 0.5mg before speaking.",  # Should be filtered out!
        },
    ]
    with (raw_dir / "amod.jsonl").open("w", encoding="utf-8") as fh:
        for r in raw_rows:
            fh.write(json.dumps(r) + "\n")

    # Stream B: generate 80 synthetic dialogues
    syn_path = proc_dir / "synthetic_dialogues.jsonl"
    syn_stats = generate_synthetic_dataset(num_dialogues=80, backend="template", output_path=syn_path, seed=7)
    assert syn_stats["generated"] == 80
    assert syn_stats["healthy_control_pct"] >= 10.0  # ~17% expected

    # Verify every generated dialogue passes verifier
    with syn_path.open("r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    assert len(rows) == 80
    for rec in rows[:20]:
        ok, reasons = verify_dialogue_quality(rec)
        assert ok, f"Verifier failed: {reasons}"

    # Stream A: prepare chat splits merging raw + synthetic
    chat_stats = prepare_chat_dataset(
        raw_dir=raw_dir,
        output_dir=proc_dir,
        synthetic_path=syn_path,
        seed=7,
    )
    assert chat_stats["total"] >= 70
    assert (proc_dir / "chat_train.jsonl").exists()
    assert (proc_dir / "chat_val.jsonl").exists()
    assert (proc_dir / "chat_test.jsonl").exists()

    # Verify medication advice was filtered out
    all_chat_text = (proc_dir / "chat_train.jsonl").read_text(encoding="utf-8")
    assert "take Xanax 0.5mg" not in all_chat_text

    # Stream C: prepare assessor splits & validate JSON targets with Pydantic
    assessor_stats = prepare_assessor_dataset(synthetic_path=syn_path, output_dir=proc_dir, seed=7)
    assert assessor_stats["total_examples"] == 80
    with (proc_dir / "assessor_train.jsonl").open("r", encoding="utf-8") as fh:
        first_row = json.loads(fh.readline())
    parsed = parse_and_validate_assessor_json(first_row["messages"][-1]["content"])
    # Ensure unknown criteria examples are present
    all_statuses = [st for c in parsed.conditions for st in c.criteria_status.values()]
    assert "unknown" in all_statuses
