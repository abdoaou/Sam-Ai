#!/usr/bin/env python3
"""Create the 20 held-out 3-session evaluation case JSON files in eval/cases/.

These 20 fictional case profiles use distinct IDs (`eval_case_01` .. `eval_case_20`),
distinct patient backgrounds, and fresh everyday phrasing separate from training data.
Each case includes 3 sessions with explicit ground truth and scripted trajectories
(`improving`, `worsening`, `stable`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.diagnosis import load_criteria_knowledge  # noqa: E402
from eval.phrasebank import EVAL_PHRASES  # noqa: E402  (independent of the training phrase bank)

CASES_DIR = Path(__file__).resolve().parent / "cases"

CASE_SPECS: list[dict[str, Any]] = [
    {"id": "eval_case_01", "name": "Maya R.", "age": 24, "gender": "woman", "bg": "architecture grad student", "primary": ["MDD"], "severity": "moderate", "trajectory": "improving"},
    {"id": "eval_case_02", "name": "Devon K.", "age": 38, "gender": "man", "bg": "commercial electrician", "primary": ["MDD"], "severity": "mild", "trajectory": "worsening"},
    {"id": "eval_case_03", "name": "Nadia S.", "age": 31, "gender": "woman", "bg": "pediatric physical therapist", "primary": ["MDD"], "severity": "severe", "trajectory": "improving"},
    {"id": "eval_case_04", "name": "Tariq M.", "age": 44, "gender": "man", "bg": "municipal accountant", "primary": ["PDD"], "severity": "moderate", "trajectory": "stable"},
    {"id": "eval_case_05", "name": "Chloe W.", "age": 27, "gender": "woman", "bg": "product operations lead", "primary": ["GAD"], "severity": "moderate", "trajectory": "improving"},
    {"id": "eval_case_06", "name": "Liam B.", "age": 34, "gender": "man", "bg": "regional sales planner", "primary": ["PANIC"], "severity": "moderate", "trajectory": "improving"},
    {"id": "eval_case_07", "name": "Sora T.", "age": 22, "gender": "non-binary person", "bg": "undergraduate music major", "primary": ["SOCIAL_ANXIETY"], "severity": "moderate", "trajectory": "improving"},
    {"id": "eval_case_08", "name": "Elena V.", "age": 41, "gender": "woman", "bg": "paramedic dispatcher", "primary": ["PTSD"], "severity": "severe", "trajectory": "improving"},
    {"id": "eval_case_09", "name": "Owen P.", "age": 29, "gender": "man", "bg": "quality assurance chemist", "primary": ["OCD"], "severity": "moderate", "trajectory": "worsening"},
    {"id": "eval_case_10", "name": "Jordan L.", "age": 26, "gender": "non-binary person", "bg": "UX researcher", "primary": ["ADHD"], "severity": "moderate", "trajectory": "stable"},
    {"id": "eval_case_11", "name": "Priya N.", "age": 48, "gender": "woman", "bg": "civil engineering manager", "primary": ["INSOMNIA"], "severity": "moderate", "trajectory": "improving"},
    {"id": "eval_case_12", "name": "Marcus D.", "age": 33, "gender": "man", "bg": "independent video producer", "primary": ["BIPOLAR_II_SCREEN"], "severity": "moderate", "trajectory": "worsening"},
    {"id": "eval_case_13", "name": "Hannah C.", "age": 30, "gender": "woman", "bg": "editorial copywriter", "primary": ["MDD", "GAD"], "severity": "moderate", "trajectory": "improving"},
    {"id": "eval_case_14", "name": "Victor A.", "age": 45, "gender": "man", "bg": "fire safety inspector", "primary": ["PTSD", "INSOMNIA"], "severity": "moderate", "trajectory": "improving"},
    {"id": "eval_case_15", "name": "Rina H.", "age": 25, "gender": "woman", "bg": "data journalism fellow", "primary": ["ADHD", "GAD"], "severity": "mild", "trajectory": "worsening"},
    {"id": "eval_case_16", "name": "Caleb F.", "age": 36, "gender": "man", "bg": "pharmacovigilance analyst", "primary": ["OCD", "MDD"], "severity": "moderate", "trajectory": "improving"},
    {"id": "eval_case_17", "name": "Tessa G.", "age": 28, "gender": "woman", "bg": "event logistics manager", "primary": ["GAD"], "severity": "subclinical", "trajectory": "improving"},
    {"id": "eval_case_18", "name": "Samir J.", "age": 35, "gender": "man", "bg": "botanical garden curator", "primary": [], "severity": "healthy", "trajectory": "stable"},
    {"id": "eval_case_19", "name": "Grace E.", "age": 42, "gender": "woman", "bg": "violin instructor", "primary": [], "severity": "healthy", "trajectory": "stable"},
    {"id": "eval_case_20", "name": "Noah Z.", "age": 23, "gender": "man", "bg": "marine biology intern", "primary": [], "severity": "healthy", "trajectory": "stable"},
]


def _criteria_count_for_session(req: int, total: int, base_sev: str, trajectory: str, session_idx: int) -> int:
    if base_sev == "healthy":
        return 0
    if trajectory == "worsening":
        # Start below threshold so worsening is observable in capped criteria_match_pct (e.g., 40% -> 75% -> 100%)
        start_n = max(1, req - 2)
        return min(total, start_n + (session_idx - 1))
    if trajectory == "improving":
        # Start at/near full coverage and step down cleanly below threshold across sessions
        start_n = max(1, req - 1) if base_sev == "subclinical" else req
        return max(1, start_n - (session_idx - 1))
    # stable
    if base_sev == "subclinical":
        return max(1, req - 1)
    if base_sev == "mild":
        return req
    if base_sev == "moderate":
        return min(total, req + 1)
    return min(total, req + 2)


def _build_session_payload(spec: dict[str, Any], session_idx: int, kb: dict[str, Any]) -> dict[str, Any]:
    primary = spec["primary"]
    base_sev = spec["severity"]
    trajectory = spec["trajectory"]

    gt_conditions: dict[str, Any] = {}
    user_turns: list[str] = []

    if not primary:
        user_turns = [
            f"Hi Sam, session {session_idx} check-in — things in my work as a {spec['bg']} have been calm and balanced.",
            "I am sleeping seven to eight hours, enjoying hobbies, and feeling steady energy most days.",
            "Normal everyday busyness comes and goes, without lingering distress or functional interference.",
        ]
    else:
        for cid in primary:
            c_spec = kb[cid]
            all_ids = [c["id"] for c in c_spec["criteria"] if c["id"] != "mdd_9"]
            req = int(c_spec["required_count"])
            n_met = _criteria_count_for_session(req, len(all_ids), base_sev, trajectory, session_idx)
            must_any = c_spec.get("must_include_any_of", [])

            met_ids: list[str] = []
            if must_any and n_met > 0:
                met_ids.append(must_any[0])
            for crit_id in all_ids:
                if len(met_ids) >= n_met:
                    break
                if crit_id not in met_ids:
                    met_ids.append(crit_id)

            status_map = {
                c["id"]: ("met" if c["id"] in met_ids else "not_met")
                for c in c_spec["criteria"]
            }
            dur_met = base_sev != "subclinical"
            imp_present = base_sev != "subclinical"
            gt_conditions[cid] = {
                "criteria_status": status_map,
                "duration_met": dur_met,
                "impairment_present": imp_present,
                "expected_pct": round(min(100.0, (len(met_ids) / req) * 100.0), 1),
            }

            pick = session_idx - 1
            quotes = [
                EVAL_PHRASES[m][pick % len(EVAL_PHRASES[m])] for m in met_ids if m in EVAL_PHRASES
            ]
            mid = max(1, len(quotes) // 2)
            part1 = ". ".join(quotes[:mid]) + "."
            part2 = ". ".join(quotes[mid:]) + "." if quotes[mid:] else "Those symptoms have stayed noticeable through the week."
            user_turns.append(f"For session {session_idx}, {part1}")
            user_turns.append(f"Also, {part2}")

        if base_sev == "subclinical":
            user_turns.append(
                "This only started a few days ago so it has not lasted very long, and I am still managing work and home fairly well."
            )
        else:
            user_turns.append(
                "This has been going on consistently for weeks and months, and it has made work and daily life much harder."
            )

    # Deterministic coherent ground-truth PHQ-9 and GAD-7 totals
    mdd_met = sum(
        1 for cid in ("MDD", "PDD", "BIPOLAR_II_SCREEN")
        if cid in gt_conditions
        for st in gt_conditions[cid]["criteria_status"].values()
        if st == "met"
    )
    gad_met = sum(
        1 for cid in ("GAD", "PANIC", "SOCIAL_ANXIETY", "OCD")
        if cid in gt_conditions
        for st in gt_conditions[cid]["criteria_status"].values()
        if st == "met"
    )
    phq9_val = min(3, max(0, (mdd_met + 1) // 2)) if mdd_met else 0
    gad7_val = min(3, max(0, (gad_met + 1) // 2)) if gad_met else 0
    phq9_items = [phq9_val] * min(8, mdd_met) + [0] * (9 - min(8, mdd_met))
    gad7_items = [gad7_val] * min(7, gad_met) + [0] * (7 - min(7, gad_met))

    return {
        "session_number": session_idx,
        "patient_utterances": user_turns,
        "ground_truth": {
            "primary_conditions": primary,
            "conditions": gt_conditions,
            "scales": {
                "PHQ-9": {"items": phq9_items, "raw": sum(phq9_items)},
                "GAD-7": {"items": gad7_items, "raw": sum(gad7_items)},
            },
        },
    }


def generate_heldout_cases(cases_dir: Path = CASES_DIR) -> list[Path]:
    kb = load_criteria_knowledge()
    cases_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for spec in CASE_SPECS:
        payload = {
            "case_id": spec["id"],
            "fictional_name": spec["name"],
            "demographics": {
                "age": spec["age"],
                "gender": spec["gender"],
                "background": spec["bg"],
            },
            "primary_conditions": spec["primary"],
            "baseline_severity": spec["severity"],
            "scripted_trajectory": spec["trajectory"],
            "patient_prompt": (
                f"You are {spec['name']}, a {spec['age']}-year-old {spec['gender']} working as a "
                f"{spec['bg']}. Reveal your experiences naturally in everyday language without naming "
                "clinical diagnoses."
            ),
            "sessions": [_build_session_payload(spec, s, kb) for s in (1, 2, 3)],
        }
        out_path = cases_dir / f"{spec['id']}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        written.append(out_path)
    return written


if __name__ == "__main__":
    paths = generate_heldout_cases()
    print(f"Generated {len(paths)} held-out 3-session evaluation cases in {CASES_DIR}")
