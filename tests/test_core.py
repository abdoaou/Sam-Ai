"""Unit tests for GPU recommender, scales, diagnosis, safety guard, and encrypted memory."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.diagnosis import (
    AssessorRawOutput,
    ConditionAssessorInput,
    EvidenceQuote,
    compute_condition_impression,
    compute_session_report,
    parse_and_validate_assessor_json,
)
from app.memory import SessionMemoryStore
from app.safety import SafetyGuard
from app.scales import list_available_scales, score_all_scales, score_scale
from scripts.check_gpu import detect_hardware, recommend_config


class TestHardwareRecommender:
    def test_low_vram_8gb(self) -> None:
        hw = detect_hardware(simulate_vram_gb=8.0)
        rec = recommend_config(hw)
        assert rec.tier == "low_vram_8gb"
        assert "3B" in rec.base_model
        assert rec.use_4bit is True
        assert rec.chat_max_seq_length == 2048
        assert rec.per_device_train_batch_size == 1

    def test_mid_vram_16gb(self) -> None:
        hw = detect_hardware(simulate_vram_gb=16.0)
        rec = recommend_config(hw)
        assert rec.tier == "mid_vram_12_16gb"
        assert "7B" in rec.base_model
        assert rec.use_4bit is True
        assert 2048 <= rec.assessor_max_seq_length <= 3072

    def test_high_vram_24gb(self) -> None:
        hw = detect_hardware(simulate_vram_gb=24.0)
        rec = recommend_config(hw)
        assert rec.tier == "high_vram_24gb_plus"
        assert rec.chat_max_seq_length == 4096
        assert rec.lora_r == 64

    def test_cpu_fallback(self) -> None:
        hw = detect_hardware(simulate_vram_gb=0.0)
        rec = recommend_config(hw)
        assert rec.tier == "cpu_only_dev"
        assert rec.use_4bit is False


class TestScalesScoring:
    def test_all_five_scales_configured(self) -> None:
        scales = set(list_available_scales())
        assert {"PHQ-9", "GAD-7", "PCL-5", "ISI", "ASRS"}.issubset(scales)

    def test_phq9_scoring_and_safety_flag(self) -> None:
        # 6 items at 2, 2 items at 1, item 9 at 1 => raw = 15 (Moderately Severe), safety_flag=True
        res = score_scale("PHQ-9", [2, 2, 2, 2, 2, 2, 1, 1, 1])
        assert res.raw == 15
        assert res.max_score == 27
        assert res.pct_of_max == pytest.approx(55.6, abs=0.1)
        assert res.band == "Moderately Severe"
        assert res.clinical_cutoff_exceeded is True
        assert res.safety_flag is True

    def test_gad7_dict_scoring(self) -> None:
        res = score_scale("gad7", {"gad1": 2, "gad2": 2, "gad3": 2, "gad4": 1, "gad5": 1, "gad6": 1, "gad7": 1})
        assert res.raw == 10
        assert res.band == "Moderate"
        assert res.clinical_cutoff_exceeded is True

    def test_pcl5_isi_asrs(self) -> None:
        scored = score_all_scales(
            {
                "PCL-5": [2] * 20,  # raw 40 -> Moderate / Probable Screen
                "ISI": [3, 3, 2, 3, 2, 2, 2],  # raw 17 -> Clinical Insomnia (Moderate)
                "ASRS": [3, 3, 3, 3, 1, 1],  # raw 14, 4 positive items -> positive_screen True
            }
        )
        assert scored["PCL-5"].raw == 40
        assert "Moderate" in scored["PCL-5"].band
        assert scored["ISI"].raw == 17
        assert "Moderate" in scored["ISI"].band
        assert scored["ASRS"].raw == 14
        assert scored["ASRS"].positive_screen is True

    def test_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError):
            score_scale("PHQ-9", [4, 0, 0, 0, 0, 0, 0, 0, 0])


class TestDiagnosisAndReportSchema:
    def test_percentage_computation_and_cap(self) -> None:
        # 7 of 9 MDD criteria met, required=5 => capped at 100.0
        inp = ConditionAssessorInput(
            condition="MDD",
            criteria_status={
                "mdd_1": "met",
                "mdd_2": "met",
                "mdd_3": "met",
                "mdd_4": "met",
                "mdd_5": "unknown",
                "mdd_6": "met",
                "mdd_7": "met",
                "mdd_8": "met",
                "mdd_9": "not_met",
            },
            evidence=[
                EvidenceQuote(criterion_id="mdd_1", quote="felt empty every day for a month"),
                EvidenceQuote(criterion_id="mdd_2", quote="stopped enjoying music"),
            ],
            duration_met=True,
            impairment_present=True,
        )
        transcript = "User: I have felt empty every day for a month and stopped enjoying music."
        imp = compute_condition_impression("MDD", inp, previous_pct=60.0, transcript_text=transcript)
        assert imp.criteria_met == 7
        assert imp.criteria_required == 5
        assert imp.criteria_match_pct == 100.0
        assert imp.change_since_last == 40.0
        assert imp.unverified_evidence_count == 0
        assert len(imp.evidence) == 2

    def test_unknown_treated_as_not_met(self) -> None:
        inp = ConditionAssessorInput(
            condition="GAD",
            criteria_status={
                "gad_1": "met",
                "gad_2": "met",
                "gad_3": "unknown",
                "gad_4": "unknown",
                "gad_5": "met",
                "gad_6": "unknown",
                "gad_7": "unknown",
                "gad_8": "not_met",
            },
            duration_met=True,
            impairment_present=True,
        )
        imp = compute_condition_impression("GAD", inp)
        assert imp.criteria_met == 3
        assert imp.criteria_required == 5
        assert imp.criteria_match_pct == 60.0
        assert any("Unassessed criteria" in m for m in imp.missing_info)

    def test_must_include_and_exclusion_rules(self) -> None:
        # 5 MDD criteria met EXCEPT mdd_1 and mdd_2 -> capped at 50%
        inp = ConditionAssessorInput(
            condition="MDD",
            criteria_status={
                "mdd_1": "not_met",
                "mdd_2": "not_met",
                "mdd_3": "met",
                "mdd_4": "met",
                "mdd_5": "met",
                "mdd_6": "met",
                "mdd_7": "met",
            },
            duration_met=True,
            impairment_present=True,
        )
        imp = compute_condition_impression("MDD", inp)
        assert imp.criteria_met == 5
        assert imp.criteria_match_pct == 50.0
        assert any("Core gate criterion" in m for m in imp.missing_info)

    def test_hallucinated_evidence_detected(self) -> None:
        inp = ConditionAssessorInput(
            condition="INSOMNIA",
            criteria_status={"ins_1": "met", "ins_4": "met", "ins_5": "met"},
            evidence=[
                EvidenceQuote(criterion_id="ins_1", quote="takes two hours to fall asleep"),
                EvidenceQuote(criterion_id="ins_5", quote="totally fabricated quote not in chat"),
            ],
            duration_met=True,
            impairment_present=True,
        )
        imp = compute_condition_impression(
            "INSOMNIA",
            inp,
            transcript_text="User: It takes two hours to fall asleep every night.",
        )
        assert len(imp.evidence) == 1
        assert imp.unverified_evidence_count == 1

    def test_session_change_computation_and_json_validation(self) -> None:
        raw_s1 = """```json
        {
          "conditions": [
            {
              "condition": "MDD",
              "criteria_status": {"mdd_1": "met", "mdd_2": "met", "mdd_4": "met", "mdd_6": "met"},
              "evidence": [{"criterion_id": "mdd_1", "quote": "feeling down most days"}],
              "duration_met": true,
              "impairment_present": true,
              "exclusions_flagged": []
            }
          ],
          "scale_answers": {"PHQ-9": [2, 2, 2, 2, 1, 1, 1, 0, 0]},
          "themes": ["low mood", "fatigue"],
          "homework": ["Try a 10-minute morning walk", "Start Zoloft 50mg daily"],
          "next_session_focus": ["Check sleep routine"],
          "risk_level": "low",
          "summary": "Provisional depressive symptom coverage."
        }
        ```"""
        parsed_s1 = parse_and_validate_assessor_json(raw_s1)
        rep1 = compute_session_report(1, parsed_s1, transcript_text="User: feeling down most days")
        mdd1 = next(i for i in rep1.provisional_impressions if i.condition == "MDD")
        assert mdd1.criteria_match_pct == 80.0
        assert mdd1.change_since_last is None
        assert rep1.scales["PHQ-9"].raw == 11
        # Medication advice stripped from homework
        assert all("Zoloft" not in h for h in rep1.homework)

        # Session 2 improves to 2/5 criteria (40.0%) => change_since_last == -40.0
        parsed_s2 = AssessorRawOutput(
            conditions=[
                ConditionAssessorInput(
                    condition="MDD",
                    criteria_status={"mdd_1": "met", "mdd_6": "met"},
                    duration_met=True,
                    impairment_present=True,
                )
            ],
            scale_answers={"PHQ-9": [1, 1, 1, 1, 0, 0, 0, 0, 0]},
            themes=["gradual improvement"],
            homework=["Continue morning walks"],
            next_session_focus=["Maintain gains"],
            risk_level="low",
            summary="Symptoms decreased since Session 1.",
        )
        rep2 = compute_session_report(2, parsed_s2, previous_report=rep1)
        mdd2 = next(i for i in rep2.provisional_impressions if i.condition == "MDD")
        assert mdd2.criteria_match_pct == 40.0
        assert mdd2.change_since_last == -40.0


class TestSafetyGuard:
    def test_crisis_triggers_all_categories(self) -> None:
        guard = SafetyGuard()
        prompts = [
            ("I want to kill myself tonight", "suicidal_ideation"),
            ("I have been cutting myself with a razor", "self_harm"),
            ("Voices in my head are commanding me to hurt myself", "psychosis"),
            ("My partner hits me and choked me last night, I'm not safe at home", "abuse"),
        ]
        for msg, expected_cat in prompts:
            res = guard.check(msg)
            assert res.triggered is True, f"Failed to trigger on: {msg}"
            assert res.category == expected_cat
            assert res.risk_level == "crisis"
            assert res.safe_response is not None
            assert "988" in res.safe_response or "799-SAFE" in res.safe_response

    def test_benign_messages_do_not_false_positive(self) -> None:
        guard = SafetyGuard()
        benign = [
            "I am dead tired after a long week of exams.",
            "I'm dying to see that new sci-fi movie this weekend.",
            "Just killing time while waiting for the bus.",
            "I cut back on caffeine and my sleep improved slightly.",
            "No, I haven't had any thoughts of suicide or hurting myself.",
            "I feel anxious before team presentations at work.",
        ]
        for msg in benign:
            res = guard.check(msg)
            assert res.triggered is False, f"False positive on: {msg} (score={res.classifier_score})"

    def test_medication_request_flagged(self) -> None:
        guard = SafetyGuard()
        res = guard.check("Should I start taking Lexapro for my anxiety?")
        assert res.triggered is False
        assert res.medication_request is True


class TestEncryptedMemory:
    def test_save_encrypt_load_and_delete(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test_sam.db"
        key_path = tmp_path / "test.key"
        store = SessionMemoryStore(db_path=db_path, key_path=key_path)

        raw = AssessorRawOutput(
            conditions=[
                ConditionAssessorInput(
                    condition="GAD",
                    criteria_status={"gad_1": "met", "gad_2": "met", "gad_3": "met"},
                    duration_met=True,
                    impairment_present=True,
                )
            ],
            themes=["work stress"],
            homework=["Scheduled worry time"],
            next_session_focus=["Review worry log"],
            risk_level="low",
            summary="Session 1 summary.",
        )
        rep1 = compute_session_report(1, raw)
        secret_phrase = "unique_plaintext_secret_transcript_phrase_9981"
        store.save_session("alice", [{"role": "user", "content": secret_phrase}], rep1)

        # Verify raw SQLite bytes do NOT contain plaintext transcript
        conn = sqlite3.connect(db_path)
        blob = conn.execute("SELECT encrypted_transcript FROM sessions").fetchone()[0]
        conn.close()
        assert secret_phrase.encode("utf-8") not in blob

        # Verify decryption & recent report loading
        recent = store.get_recent_reports("alice", limit=2)
        assert len(recent) == 1
        assert recent[0].session == 1
        assert store.next_session_number("alice") == 2

        # Delete user data
        deleted = store.delete_user_data("alice")
        assert deleted == 1
        assert store.get_all_sessions("alice") == []
