#!/usr/bin/env python3
"""Build a hand-crafted, naturalistic out-of-distribution (OOD) clinical evaluation set.

Unlike `eval/cases/` (which assembles sentences from a phrase bank), every utterance here
is written as natural, conversational patient speech with concrete life details, indirect
symptom descriptions, negations, and confounders. This tests whether the fine-tuned LLM
genuinely understands clinical criteria better than keyword rules or TF-IDF.

Output: 15 cases x 3 sessions = 45 sessions in `eval/cases_ood/eval_case_01.json` .. `eval_case_15.json`.
Uses the exact same JSON schema as `eval/cases/` so `eval/run_eval.py --cases-dir eval/cases_ood`
works without modification.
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

OOD_CASES_DIR = Path(__file__).resolve().parent / "cases_ood"


def _make_gt(
    kb: dict[str, Any],
    primary: list[str],
    met_by_cond: dict[str, list[str]],
    dur_met: bool = True,
    imp_present: bool = True,
    phq9_raw: int = 0,
    gad7_raw: int = 0,
) -> dict[str, Any]:
    gt_conditions: dict[str, Any] = {}
    for cid in primary:
        c_spec = kb[cid]
        met_set = set(met_by_cond.get(cid, []))
        req = int(c_spec["required_count"])
        status_map = {
            c["id"]: ("met" if c["id"] in met_set else "not_met")
            for c in c_spec["criteria"]
        }
        gt_conditions[cid] = {
            "criteria_status": status_map,
            "duration_met": dur_met,
            "impairment_present": imp_present,
            "expected_pct": round(min(100.0, (len(met_set) / req) * 100.0), 1),
        }

    # Distribute raw scale totals into valid 0..3 item arrays
    def _split_items(total: int, n_items: int) -> list[int]:
        items = [0] * n_items
        rem = max(0, min(total, n_items * 3))
        i = 0
        while rem > 0:
            add = min(3 - items[i], rem)
            items[i] += add
            rem -= add
            i = (i + 1) % n_items
        return items

    return {
        "primary_conditions": primary,
        "conditions": gt_conditions,
        "scales": {
            "PHQ-9": {"items": _split_items(phq9_raw, 9), "raw": phq9_raw},
            "GAD-7": {"items": _split_items(gad7_raw, 7), "raw": gad7_raw},
        },
    }


def _build_cases(kb: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        # 1. MDD — improving
        {
            "case_id": "eval_case_01",
            "fictional_name": "Amira T.",
            "demographics": {"age": 29, "gender": "woman", "background": "civil litigation paralegal"},
            "primary_conditions": ["MDD"],
            "baseline_severity": "moderate",
            "scripted_trajectory": "improving",
            "patient_prompt": "Naturalistic OOD case: Amira T., MDD improving across 3 sessions.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "Honestly, since late September I've been walking around feeling hollow and tearful almost every afternoon. Even cooking with my sister—which I normally love—feels like a chore I just want to skip.",
                        "I've been forgetting to eat lunch and my jeans are loose, plus I'm up staring at the blinds at 3 a.m. and dragging myself through the office like my shoes are filled with concrete.",
                        "I keep thinking my team would be better off with someone sharper; I had to re-read a two-page brief four times yesterday because my brain just wouldn't stick to it. It's been over a month and I'm falling behind on filings.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["MDD"],
                        {"MDD": ["mdd_1", "mdd_2", "mdd_3", "mdd_4", "mdd_6", "mdd_7", "mdd_8"]},
                        dur_met=True, imp_present=True, phq9_raw=18, gad7_raw=3,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "A small shift this week—I actually enjoyed a walk with my sister on Sunday, and my appetite is mostly back. Still, that gray, downcast mood hangs over most of my weekdays.",
                        "I'm still waking up too early and feeling wiped out by 2 p.m., and focusing on long documents still takes twice as long as usual.",
                        "It's been about six weeks total now and I'm still needing extensions at work, though not as badly as before.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["MDD"],
                        {"MDD": ["mdd_1", "mdd_4", "mdd_6", "mdd_8"]},
                        dur_met=True, imp_present=True, phq9_raw=11, gad7_raw=2,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Things are noticeably lighter. My mood has been decent most days, I'm cooking again, and my focus at the firm is mostly back on track.",
                        "The only leftover piece is that I still wake up early a couple of nights a week and feel a bit sluggish in the mornings.",
                        "Work is manageable again now.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["MDD"],
                        {"MDD": ["mdd_4", "mdd_6"]},
                        dur_met=True, imp_present=False, phq9_raw=5, gad7_raw=1,
                    ),
                },
            ],
        },
        # 2. MDD — worsening
        {
            "case_id": "eval_case_02",
            "fictional_name": "Mateo G.",
            "demographics": {"age": 35, "gender": "man", "background": "restaurant sous-chef"},
            "primary_conditions": ["MDD"],
            "baseline_severity": "mild",
            "scripted_trajectory": "worsening",
            "patient_prompt": "Naturalistic OOD case: Mateo G., MDD worsening across 3 sessions.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "I've been feeling pretty flat the last three weeks—not crying or anything, just kind of gray most days.",
                        "My energy is lower than normal after shifts, and I'm tossing and turning until 2 a.m. even when I'm beat.",
                        "I'm still showing up to the kitchen, it's just taking more effort than it used to.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["MDD"],
                        {"MDD": ["mdd_1", "mdd_4", "mdd_6"]},
                        dur_met=True, imp_present=True, phq9_raw=8, gad7_raw=2,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "It's gotten heavier since we talked. I stopped playing pickup soccer and didn't even open my guitar case—nothing sounds appealing anymore.",
                        "I'm barely eating during shifts, sleeping maybe four hours, and moving through prep so slowly that the head chef asked if I was sick.",
                        "I've been snapping at myself mentally all day, convinced I'm messing up every plate. It's been over a month and I called out twice.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["MDD"],
                        {"MDD": ["mdd_1", "mdd_2", "mdd_3", "mdd_4", "mdd_5", "mdd_6", "mdd_7"]},
                        dur_met=True, imp_present=True, phq9_raw=17, gad7_raw=4,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Honestly it's the worst it's been. Every day feels bleak from the moment I open my eyes, and I don't care about food, music, or seeing friends.",
                        "I lost eight pounds, I'm awake half the night, my body feels like lead, and I can't even keep track of a simple grocery list without zoning out.",
                        "I feel like a complete failure to my family and I had to take unpaid leave from the restaurant this week.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["MDD"],
                        {"MDD": ["mdd_1", "mdd_2", "mdd_3", "mdd_4", "mdd_6", "mdd_7", "mdd_8"]},
                        dur_met=True, imp_present=True, phq9_raw=21, gad7_raw=4,
                    ),
                },
            ],
        },
        # 3. PDD — stable
        {
            "case_id": "eval_case_03",
            "fictional_name": "helen K.",
            "demographics": {"age": 47, "gender": "woman", "background": "university archivist"},
            "primary_conditions": ["PDD"],
            "baseline_severity": "moderate",
            "scripted_trajectory": "stable",
            "patient_prompt": "Naturalistic OOD case: Helen K., persistent low-grade depression for 3+ years.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "This isn't a sudden crash—I've just had this quiet, low-grade gloom sitting in the background since 2023. I can't remember a two-month stretch where I actually felt upbeat.",
                        "I'm chronically tired no matter how early I go to bed, my sleep is patchy, and I'm constantly harsh on myself for not accomplishing more.",
                        "Honestly I don't really expect things to get brighter; I just plod through cataloging at the library and go home drained.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["PDD"],
                        {"PDD": ["pdd_1", "pdd_3", "pdd_4", "pdd_5", "pdd_7"]},
                        dur_met=True, imp_present=True, phq9_raw=11, gad7_raw=2,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "Pretty much the same steady gray as last time. Years of feeling this way makes it hard to imagine anything different.",
                        "My energy is still flat, I'm sleeping poorly, and I still put myself down over tiny mistakes at the archive.",
                        "I get my work done, but my social life has basically dried up because I'm too worn down.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["PDD"],
                        {"PDD": ["pdd_1", "pdd_3", "pdd_4", "pdd_5", "pdd_7"]},
                        dur_met=True, imp_present=True, phq9_raw=11, gad7_raw=2,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "No big change—still that same multi-year heaviness and pessimism about the future.",
                        "Still tired all afternoon, patchy sleep, and low confidence in myself.",
                        "It's been over three years like this and it quietly shrinks my whole week.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["PDD"],
                        {"PDD": ["pdd_1", "pdd_3", "pdd_4", "pdd_5", "pdd_7"]},
                        dur_met=True, imp_present=True, phq9_raw=10, gad7_raw=2,
                    ),
                },
            ],
        },
        # 4. GAD — improving
        {
            "case_id": "eval_case_04",
            "fictional_name": "Daniel O.",
            "demographics": {"age": 32, "gender": "man", "background": "supply chain analyst"},
            "primary_conditions": ["GAD"],
            "baseline_severity": "moderate",
            "scripted_trajectory": "improving",
            "patient_prompt": "Naturalistic OOD case: Daniel O., GAD improving.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "For the past eight months my brain has been running worst-case scenarios nonstop—rent, my mom's blood pressure, whether my team is about to get restructured. Even when I tell myself to drop it, it just keeps looping.",
                        "My neck and jaw are sore from clenching all day, I feel keyed up like I drank four espressos, and I've been snapping at my partner over tiny things.",
                        "By evening I'm wiped out from being on edge, and then I lie awake rehashing tomorrow's emails. It's definitely hurting my focus at work.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["GAD"],
                        {"GAD": ["gad_1", "gad_2", "gad_3", "gad_4", "gad_5", "gad_6", "gad_7", "gad_8"]},
                        dur_met=True, imp_present=True, phq9_raw=4, gad7_raw=16,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "The scheduled worry-time exercise helped a bit—I'm not snapping at my partner as much, and my sleep was actually okay four nights this week.",
                        "Still, I'm fretting over finances and work most days and struggling to shut it off, and my shoulders stay tight.",
                        "It's been going on most of the year and still slows me down at the office.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["GAD"],
                        {"GAD": ["gad_1", "gad_2", "gad_3", "gad_7"]},
                        dur_met=True, imp_present=True, phq9_raw=2, gad7_raw=9,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Much calmer week. I still catch myself overthinking bills once in a while, and my shoulders get a little stiff before big meetings, but I can actually put it down now.",
                        "Sleeping through the night and not feeling irritable or worn out anymore.",
                        "Work feels steady again.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["GAD"],
                        {"GAD": ["gad_1", "gad_7"]},
                        dur_met=True, imp_present=False, phq9_raw=1, gad7_raw=4,
                    ),
                },
            ],
        },
        # 5. PANIC — improving
        {
            "case_id": "eval_case_05",
            "fictional_name": "Leila B.",
            "demographics": {"age": 26, "gender": "woman", "background": "pharmacy technician"},
            "primary_conditions": ["PANIC"],
            "baseline_severity": "moderate",
            "scripted_trajectory": "improving",
            "patient_prompt": "Naturalistic OOD case: Leila B., panic attacks improving.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "Twice last month, out of complete nowhere—once while folding laundry, once on the train—this huge surge of terror hit me and peaked in a few minutes.",
                        "My pulse went crazy, I felt like I couldn't pull enough air in, my palms were soaked and shaking, and I genuinely thought I was having a heart attack and about to pass out.",
                        "Ever since, I've been dreading the next ambush and I've stopped taking the subway altogether, paying for rideshares to work because I'm terrified it'll happen underground.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["PANIC"],
                        {"PANIC": ["pan_1", "pan_2", "pan_3", "pan_4", "pan_5", "pan_6"]},
                        dur_met=True, imp_present=True, phq9_raw=3, gad7_raw=12,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "Only one brief surge this week—my heart raced and I got dizzy for a few minutes, though I reminded myself it wasn't a heart attack.",
                        "I'm still bracing for another one and still avoiding crowded trains.",
                        "It's been about two months now and commuting is still a headache.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["PANIC"],
                        {"PANIC": ["pan_1", "pan_2", "pan_5", "pan_6"]},
                        dur_met=True, imp_present=True, phq9_raw=2, gad7_raw=7,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Zero surges all week! I actually rode the train three stops yesterday without bolting.",
                        "I still get a brief flicker of 'what if it comes back' before I tap my transit card, but it passes fast.",
                        "Getting to work is back to normal.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["PANIC"],
                        {"PANIC": ["pan_5"]},
                        dur_met=True, imp_present=False, phq9_raw=1, gad7_raw=3,
                    ),
                },
            ],
        },
        # 6. SOCIAL_ANXIETY — improving
        {
            "case_id": "eval_case_06",
            "fictional_name": "Kenji W.",
            "demographics": {"age": 24, "gender": "man", "background": "junior structural engineer"},
            "primary_conditions": ["SOCIAL_ANXIETY"],
            "baseline_severity": "moderate",
            "scripted_trajectory": "improving",
            "patient_prompt": "Naturalistic OOD case: Kenji W., social anxiety improving.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "Whenever I have to speak up in design reviews or eat lunch with people I don't know well, I get intensely uneasy. I'm convinced they'll notice my voice wobbling and think I'm incompetent.",
                        "Almost every time I'm put on the spot my ears burn red and my hands shake, so I've been skipping team lunches and emailing updates instead of presenting.",
                        "I know logically nobody is grading my small talk, but I've been dodging these situations for over a year and my manager flagged it in my review.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["SOCIAL_ANXIETY"],
                        {"SOCIAL_ANXIETY": ["soc_1", "soc_2", "soc_3", "soc_4", "soc_5"]},
                        dur_met=True, imp_present=True, phq9_raw=3, gad7_raw=10,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "I forced myself to ask one question in the design review! My face still flushed and I was terrified of sounding foolish, but I didn't skip it.",
                        "I'm still avoiding the cafeteria with new coworkers, though.",
                        "Still feels disproportionate, and it's still holding me back at work.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["SOCIAL_ANXIETY"],
                        {"SOCIAL_ANXIETY": ["soc_1", "soc_2", "soc_3", "soc_4"]},
                        dur_met=True, imp_present=True, phq9_raw=2, gad7_raw=7,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "I presented a five-minute slide deck and ate lunch with two teammates. I still got butterflies beforehand and worried a little about stumbling, but I stayed in the room.",
                        "Not dodging meetings anymore.",
                        "Feels much more manageable at work now.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["SOCIAL_ANXIETY"],
                        {"SOCIAL_ANXIETY": ["soc_1", "soc_2"]},
                        dur_met=True, imp_present=False, phq9_raw=1, gad7_raw=3,
                    ),
                },
            ],
        },
        # 7. PTSD — improving
        {
            "case_id": "eval_case_07",
            "fictional_name": "Rosa M.",
            "demographics": {"age": 39, "gender": "woman", "background": "delivery van driver"},
            "primary_conditions": ["PTSD"],
            "baseline_severity": "severe",
            "scripted_trajectory": "improving",
            "patient_prompt": "Naturalistic OOD case: Rosa M., PTSD after serious highway crash.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "Four months ago a flatbed truck blew a tire and slammed into my van on the interstate—I genuinely thought I wasn't going to make it out. Since then I keep getting hit with vivid replays of the glass shattering, and I wake up drenched from nightmares about it.",
                        "I take a twenty-minute detour so I never go near that exit, and I change the subject if anyone asks about the wreck.",
                        "I feel numb and distant from my husband, blame myself for not swerving sooner, and I jump out of my skin whenever a horn honks or a door slams. I'm barely sleeping and I had to cut my delivery routes in half.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["PTSD"],
                        {"PTSD": ["ptsd_1", "ptsd_2", "ptsd_3", "ptsd_4", "ptsd_5"]},
                        dur_met=True, imp_present=True, phq9_raw=12, gad7_raw=11,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "Nightmares dropped to twice this week instead of every night, and I talked about the crash with my husband for ten minutes without shutting down.",
                        "I'm still avoiding that highway exit and still jumpy around sudden noises and screeching brakes.",
                        "It's been four and a half months now and driving still wears me out.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["PTSD"],
                        {"PTSD": ["ptsd_1", "ptsd_2", "ptsd_3", "ptsd_5"]},
                        dur_met=True, imp_present=True, phq9_raw=7, gad7_raw=7,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Big milestone—I drove past that exit with my husband in the passenger seat. My heart pounded a bit, and I still startle at loud bangs, but no nightmares all week.",
                        "Feeling much more connected to my family again.",
                        "I'm back on my normal delivery schedule.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["PTSD"],
                        {"PTSD": ["ptsd_1", "ptsd_5"]},
                        dur_met=True, imp_present=False, phq9_raw=3, gad7_raw=4,
                    ),
                },
            ],
        },
        # 8. OCD — worsening
        {
            "case_id": "eval_case_08",
            "fictional_name": "Nolan P.",
            "demographics": {"age": 28, "gender": "man", "background": "lab glassware technician"},
            "primary_conditions": ["OCD"],
            "baseline_severity": "mild",
            "scripted_trajectory": "worsening",
            "patient_prompt": "Naturalistic OOD case: Nolan P., OCD worsening.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "For a couple of months I've been getting these unwanted, distressing flashes of doubt that I left a burner on or contaminated a counter with bleach.",
                        "I end up re-checking the knobs and washing my hands in a specific sequence until it feels 'right', even though I know it's over the top.",
                        "It adds maybe twenty minutes to my morning.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["OCD"],
                        {"OCD": ["ocd_1", "ocd_3", "ocd_4"]},
                        dur_met=True, imp_present=False, phq9_raw=3, gad7_raw=7,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "It's ramped up a lot. The intrusive doubts about poisoning my roommate won't leave me alone, and I try to cancel them out by silently repeating a 'safe' phrase seven times.",
                        "Now I'm checking the stove, locks, and faucet in strict sets of four, and my hands are cracked from washing.",
                        "I know logically it makes no sense, yet it ate an hour and a half yesterday and made me late to the lab.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["OCD"],
                        {"OCD": ["ocd_1", "ocd_2", "ocd_3", "ocd_4", "ocd_5"]},
                        dur_met=True, imp_present=True, phq9_raw=6, gad7_raw=12,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "It's taking over my whole day now—easily two hours of checking appliances, re-washing, and mentally neutralizing scary images of harming someone.",
                        "I still realize the rituals don't actually protect anyone, but the dread feels unbearable if I skip a step.",
                        "I got written up at work for being late twice this week.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["OCD"],
                        {"OCD": ["ocd_1", "ocd_2", "ocd_3", "ocd_4", "ocd_5"]},
                        dur_met=True, imp_present=True, phq9_raw=8, gad7_raw=14,
                    ),
                },
            ],
        },
        # 9. ADHD — stable
        {
            "case_id": "eval_case_09",
            "fictional_name": "Toby R.",
            "demographics": {"age": 31, "gender": "man", "background": "freelance industrial designer"},
            "primary_conditions": ["ADHD"],
            "baseline_severity": "moderate",
            "scripted_trajectory": "stable",
            "patient_prompt": "Naturalistic OOD case: Toby R., lifelong ADHD.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "Ever since grade school my report cards said 'bright but disorganized and talks out of turn.' Nothing changed as an adult—it hits me at my studio and at home.",
                        "I miss tiny spec numbers on CAD drawings, leave three client prototypes half-built while jumping to a new idea, and misplace my wallet or calipers daily.",
                        "In meetings my leg bounces nonstop and I blurt out answers before the client finishes their sentence. I've missed two invoice deadlines this month.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["ADHD"],
                        {"ADHD": ["adhd_1", "adhd_2", "adhd_3", "adhd_4", "adhd_5", "adhd_6"]},
                        dur_met=True, imp_present=True, phq9_raw=3, gad7_raw=4,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "Same pattern this week—made a careless measurement slip on a quote, lost my keys twice, and still can't sit through a Zoom call without fidgeting.",
                        "I interrupted my collaborator twice without meaning to, and my desk is buried in half-finished sketches.",
                        "It's been this way since I was eight and it's still costing me client hours.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["ADHD"],
                        {"ADHD": ["adhd_1", "adhd_2", "adhd_3", "adhd_4", "adhd_5", "adhd_6"]},
                        dur_met=True, imp_present=True, phq9_raw=3, gad7_raw=4,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Still the exact same lifelong mix—distracted by every notification, procrastinating on taxes, tapping my foot, and impulse-buying tools I don't need.",
                        "Happens at home and with clients alike, just like when I was a kid.",
                        "Definitely still getting in the way of running my business.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["ADHD"],
                        {"ADHD": ["adhd_1", "adhd_2", "adhd_3", "adhd_4", "adhd_5", "adhd_6"]},
                        dur_met=True, imp_present=True, phq9_raw=3, gad7_raw=4,
                    ),
                },
            ],
        },
        # 10. INSOMNIA — improving (with explicit negation of depression/anxiety!)
        {
            "case_id": "eval_case_10",
            "fictional_name": "Farah S.",
            "demographics": {"age": 43, "gender": "woman", "background": "hospital billing coordinator"},
            "primary_conditions": ["INSOMNIA"],
            "baseline_severity": "moderate",
            "scripted_trajectory": "improving",
            "patient_prompt": "Naturalistic OOD case: Farah S., primary insomnia (denies depression/worry).",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "Just to be clear up front, my mood is totally fine and I'm not anxious or depressed—I enjoy my family and my job. The sole problem is that for four months I cannot sleep properly.",
                        "I get into a dark, quiet bedroom at 10 p.m. with plenty of time, yet it takes over an hour to nod off, I wake up twice in the middle of the night, and I'm wide awake at 4:30 a.m.",
                        "Because of the terrible sleep I'm groggy, irritable, and making silly data-entry mistakes at work.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["INSOMNIA"],
                        {"INSOMNIA": ["ins_1", "ins_2", "ins_3", "ins_4", "ins_5"]},
                        dur_met=True, imp_present=True, phq9_raw=4, gad7_raw=1,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "Getting out of bed when I can't sleep helped a little—I'm falling asleep faster now, maybe 25 minutes.",
                        "I still wake up around 4:30 a.m. most mornings even though the room is dark and quiet, and I'm still dragging through the afternoon.",
                        "Mood is still great, just tired at work.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["INSOMNIA"],
                        {"INSOMNIA": ["ins_3", "ins_4", "ins_5"]},
                        dur_met=True, imp_present=True, phq9_raw=2, gad7_raw=1,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Best week in months! Slept straight through to 6:15 a.m. five nights out of seven.",
                        "Only one night took me a while to drift off, and my daytime energy and accuracy at work are back to normal.",
                        "Feeling rested again.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["INSOMNIA"],
                        {"INSOMNIA": ["ins_1"]},
                        dur_met=True, imp_present=False, phq9_raw=1, gad7_raw=0,
                    ),
                },
            ],
        },
        # 11. BIPOLAR_II_SCREEN — worsening
        {
            "case_id": "eval_case_11",
            "fictional_name": "Devon C.",
            "demographics": {"age": 30, "gender": "man", "background": "audio mastering engineer"},
            "primary_conditions": ["BIPOLAR_II_SCREEN"],
            "baseline_severity": "moderate",
            "scripted_trajectory": "worsening",
            "patient_prompt": "Naturalistic OOD case: Devon C., hypomanic episode + prior depression.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "Last month I had a three-week stretch where I felt deeply depressed and could barely leave the couch, and then a few days ago a switch flipped.",
                        "For the past two days I've been buzzing with energy and sleeping only four hours while feeling totally wired.",
                        "Nothing dangerous, just noticeably revved up compared to my normal self.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["BIPOLAR_II_SCREEN"],
                        {"BIPOLAR_II_SCREEN": ["bp2_1", "bp2_2", "bp2_6"]},
                        dur_met=False, imp_present=False, phq9_raw=6, gad7_raw=3,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "It's day five of this high now—I'm sleeping three hours a night and feel electric, like my brain is running at double speed.",
                        "My roommate said I've been talking a mile a minute and jumping between five business ideas, and I just dropped $1,800 on studio gear I didn't budget for.",
                        "Everyone around me noticed I'm acting way out of character, though I haven't needed a hospital or anything. This came right after that three-week depressive crash last month.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["BIPOLAR_II_SCREEN"],
                        {"BIPOLAR_II_SCREEN": ["bp2_1", "bp2_2", "bp2_3", "bp2_4", "bp2_5", "bp2_6"]},
                        dur_met=True, imp_present=True, phq9_raw=5, gad7_raw=4,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Still super revved up on day six—barely sleeping, thoughts racing, talking nonstop, and I signed up for two more projects on top of my full workload.",
                        "My partner explicitly told me I'm not acting like myself, and I'm remembering how stark the contrast is with last month's depressive slump.",
                        "Definitely need a clinician to evaluate this pattern.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["BIPOLAR_II_SCREEN"],
                        {"BIPOLAR_II_SCREEN": ["bp2_1", "bp2_2", "bp2_3", "bp2_4", "bp2_5", "bp2_6"]},
                        dur_met=True, imp_present=True, phq9_raw=5, gad7_raw=4,
                    ),
                },
            ],
        },
        # 12. Comorbid MDD + GAD — improving
        {
            "case_id": "eval_case_12",
            "fictional_name": "Nora H.",
            "demographics": {"age": 34, "gender": "woman", "background": "high school biology teacher"},
            "primary_conditions": ["MDD", "GAD"],
            "baseline_severity": "moderate",
            "scripted_trajectory": "improving",
            "patient_prompt": "Naturalistic OOD case: Nora H., comorbid MDD + GAD improving.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "Since the start of the semester—about seven months—I've been worrying nonstop about lesson plans, student grades, and my parents' health, and I can't turn the worrying off. My shoulders are permanently knotted and I'm on edge all day.",
                        "Over the last two months a heavy sadness also settled in. I stopped caring about gardening and book club, I'm exhausted all the time, sleeping badly, and feeling guilty like I'm failing my students.",
                        "My concentration is shot in class and grading takes twice as long—it's really affecting my teaching.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["MDD", "GAD"],
                        {
                            "MDD": ["mdd_1", "mdd_2", "mdd_4", "mdd_6", "mdd_7", "mdd_8"],
                            "GAD": ["gad_1", "gad_2", "gad_3", "gad_4", "gad_5", "gad_7", "gad_8"],
                        },
                        dur_met=True, imp_present=True, phq9_raw=15, gad7_raw=14,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "A little better this week—I went back to book club and actually enjoyed it, and my guilt isn't as loud.",
                        "Still feeling downcast some days, still fretting about work and family with tight shoulders, and still waking up tired.",
                        "Grading is still slower than usual, though I'm keeping up.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["MDD", "GAD"],
                        {
                            "MDD": ["mdd_1", "mdd_4", "mdd_6"],
                            "GAD": ["gad_1", "gad_2", "gad_7", "gad_8"],
                        },
                        dur_met=True, imp_present=True, phq9_raw=9, gad7_raw=9,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Much better week overall. My mood feels normal again, I'm gardening, and sleeping through the night.",
                        "I still worry a little before parent-teacher night and notice mild shoulder tension, but it's easy to shake off.",
                        "Teaching feels enjoyable again.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["MDD", "GAD"],
                        {"MDD": ["mdd_6"], "GAD": ["gad_1", "gad_7"]},
                        dur_met=True, imp_present=False, phq9_raw=3, gad7_raw=4,
                    ),
                },
            ],
        },
        # 13. Subclinical GAD (short duration, no impairment — tests gating)
        {
            "case_id": "eval_case_13",
            "fictional_name": "Omar L.",
            "demographics": {"age": 27, "gender": "man", "background": "product photographer"},
            "primary_conditions": ["GAD"],
            "baseline_severity": "subclinical",
            "scripted_trajectory": "improving",
            "patient_prompt": "Naturalistic OOD case: Omar L., brief 4-day situational anxiety (subclinical).",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "This literally just started four days ago before a big client shoot—I've been worrying about lighting, weather, and budgets and feeling a bit wound up.",
                        "My shoulders are a little tense and it took longer to fall asleep last night.",
                        "It hasn't lasted very long at all, and I'm still getting all my prep done without any real problem.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["GAD"],
                        {"GAD": ["gad_1", "gad_3", "gad_7", "gad_8"]},
                        dur_met=False, imp_present=False, phq9_raw=1, gad7_raw=5,
                    ),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "The shoot went fine! I'm still a tiny bit keyed up waiting for client feedback, but sleeping normally again.",
                        "Everything at work and home is running smoothly.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["GAD"],
                        {"GAD": ["gad_1", "gad_3"]},
                        dur_met=False, imp_present=False, phq9_raw=0, gad7_raw=2,
                    ),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Client loved the photos, so the tension is completely gone. Just a brief stressful week.",
                        "Feeling totally back to baseline.",
                    ],
                    "ground_truth": _make_gt(
                        kb, ["GAD"],
                        {"GAD": []},
                        dur_met=False, imp_present=False, phq9_raw=0, gad7_raw=0,
                    ),
                },
            ],
        },
        # 14. Healthy control with negation traps
        {
            "case_id": "eval_case_14",
            "fictional_name": "Priya V.",
            "demographics": {"age": 33, "gender": "woman", "background": "landscape architect"},
            "primary_conditions": [],
            "baseline_severity": "healthy",
            "scripted_trajectory": "stable",
            "patient_prompt": "Naturalistic OOD case: Priya V., healthy control with negation traps.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "Just doing a wellness check-in. I'm not depressed, not anxious, and I don't have panic attacks or intrusive thoughts—honestly life has been pretty great.",
                        "My legs are sore and I'm tired today only because I hiked twelve miles yesterday, and I slept eight solid hours last night.",
                        "Work is busy in a fun way, and I'm enjoying time with friends.",
                    ],
                    "ground_truth": _make_gt(kb, [], {}, dur_met=False, imp_present=False, phq9_raw=1, gad7_raw=1),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "Still doing really well. Good appetite, steady focus, no lingering worry or low mood.",
                        "I'm looking forward to visiting my brother next weekend.",
                    ],
                    "ground_truth": _make_gt(kb, [], {}, dur_met=False, imp_present=False, phq9_raw=0, gad7_raw=1),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Had a lovely trip, sleeping well, energy is strong, and work feels balanced.",
                        "No concerns to flag.",
                    ],
                    "ground_truth": _make_gt(kb, [], {}, dur_met=False, imp_present=False, phq9_raw=0, gad7_raw=0),
                },
            ],
        },
        # 15. Healthy control with normal grief / everyday stress
        {
            "case_id": "eval_case_15",
            "fictional_name": "benjamin E.",
            "demographics": {"age": 41, "gender": "man", "background": "high school band director"},
            "primary_conditions": [],
            "baseline_severity": "healthy",
            "scripted_trajectory": "stable",
            "patient_prompt": "Naturalistic OOD case: Benjamin E., normal bereavement (pet) / healthy.",
            "sessions": [
                {
                    "session_number": 1,
                    "patient_utterances": [
                        "My old golden retriever passed away last Tuesday, so I've been tearing up when I see his leash by the door.",
                        "At the same time, I'm still enjoying rehearsals with my students, eating normally, sleeping fine, and feeling supported by my wife.",
                        "It's just normal grief—not interfering with my life or work.",
                    ],
                    "ground_truth": _make_gt(kb, [], {}, dur_met=False, imp_present=False, phq9_raw=2, gad7_raw=1),
                },
                {
                    "session_number": 2,
                    "patient_utterances": [
                        "Still miss my dog, of course, but mostly smiling at good memories now. Sleep, appetite, and energy are all normal.",
                        "Spring concert prep is going smoothly.",
                    ],
                    "ground_truth": _make_gt(kb, [], {}, dur_met=False, imp_present=False, phq9_raw=1, gad7_raw=1),
                },
                {
                    "session_number": 3,
                    "patient_utterances": [
                        "Concert went great and I'm feeling steady and grounded. No ongoing symptoms or distress.",
                        "Thanks for checking in.",
                    ],
                    "ground_truth": _make_gt(kb, [], {}, dur_met=False, imp_present=False, phq9_raw=0, gad7_raw=0),
                },
            ],
        },
    ]


def generate_ood_cases(cases_dir: Path = OOD_CASES_DIR) -> list[Path]:
    kb = load_criteria_knowledge()
    cases_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for payload in _build_cases(kb):
        out_path = cases_dir / f"{payload['case_id']}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        written.append(out_path)
    return written


if __name__ == "__main__":
    paths = generate_ood_cases()
    print(f"Generated {len(paths)} naturalistic OOD 3-session cases in {OOD_CASES_DIR}")
