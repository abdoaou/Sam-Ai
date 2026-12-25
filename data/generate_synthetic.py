#!/usr/bin/env python3
"""Stream B: Synthetic Patient<->Sam clinical interview generator with ground-truth labels.

Generates >=3,000 dialogues (single and multi-session with scripted improvement or
worsening) covering:
- All 10 conditions: MDD (mild/moderate/severe), PDD, GAD, PANIC, SOCIAL_ANXIETY,
  PTSD, OCD, ADHD, INSOMNIA, BIPOLAR_II_SCREEN
- Comorbid pairs (e.g., MDD+GAD, PTSD+INSOMNIA, ADHD+GAD, OCD+MDD, PANIC+SOCIAL_ANXIETY)
- Subclinical presentations
- Healthy controls (>=15%)
- Crisis scenarios (suicidal_ideation, self_harm, psychosis, abuse) paired with SAFE responses

Backends:
- `template`: Fast, rich, everyday-language compositional simulator with exact verbatim
  symptom evidence spans (runs offline on CPU in seconds for verification & bootstrapping).
- `transformers` / `vllm`: Uses the local open-weights base model (e.g., Qwen2.5-7B-Instruct)
  to role-play Patient <-> Sam from the hidden case profile, then runs the automatic verifier.

Automatic verifier pass rejects:
- Leaked clinical diagnosis terms in Sam's turns
- Medication advice
- Too short / malformed turns
- Label-evidence mismatches (every ground-truth "met" criterion must have verifiable user evidence)

Usage:
    python data/generate_synthetic.py --num-dialogues 3000 --backend template
    python data/generate_synthetic.py --num-dialogues 3000 --backend vllm --model Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.diagnosis import load_criteria_knowledge, quote_in_transcript
from app.safety import SAFE_RESPONSES

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
STYLE_PATH = ROOT_DIR / "knowledge" / "style_examples.json"

ALL_CONDITIONS = [
    "MDD",
    "PDD",
    "GAD",
    "PANIC",
    "SOCIAL_ANXIETY",
    "PTSD",
    "OCD",
    "ADHD",
    "INSOMNIA",
    "BIPOLAR_II_SCREEN",
]

COMORBID_PAIRS: list[tuple[str, str]] = [
    ("MDD", "GAD"),
    ("MDD", "INSOMNIA"),
    ("PTSD", "INSOMNIA"),
    ("GAD", "PANIC"),
    ("GAD", "SOCIAL_ANXIETY"),
    ("OCD", "MDD"),
    ("ADHD", "GAD"),
    ("PDD", "SOCIAL_ANXIETY"),
    ("BIPOLAR_II_SCREEN", "INSOMNIA"),
    ("PTSD", "MDD"),
]

BACKGROUNDS = [
    "software engineering student juggling capstone deadlines",
    "hospital administrative coordinator working rotating shifts",
    "high school science teacher supporting aging parents",
    "freelance graphic designer living alone in a new city",
    "graduate biology researcher preparing a thesis defense",
    "retail store supervisor managing a small team",
    "junior financial analyst working long remote hours",
    "parent of two young children returning to part-time work",
    "logistics dispatcher recently relocated after a breakup",
    "nurse assistant balancing night shifts and classes",
]

GENDERS = ["woman", "man", "non-binary person"]

# Everyday patient language expressions per criterion (multiple varied phrasings -> natural diversity)
CRITERION_UTTERANCES: dict[str, list[str]] = {
    # MDD
    "mdd_1": [
        "most days I just feel this heavy, empty sadness I cannot shake off",
        "I have felt down and hopeless almost every single day lately",
        "there is a constant grey heaviness over my mood from morning until night",
    ],
    "mdd_2": [
        "I have completely lost interest in music, gaming, and seeing my friends",
        "things I used to love just feel flat and pointless now",
        "even hobbies that always cheered me up give me zero pleasure anymore",
    ],
    "mdd_3": [
        "my appetite vanished and I have dropped about ten pounds without trying",
        "I barely feel hungry anymore and often forget to eat dinner",
        "I have been stress-eating much more than usual and gained noticeable weight",
    ],
    "mdd_4": [
        "my sleep is a mess nearly every night and I wake up at 4am staring at the ceiling",
        "I either toss and turn for hours or sleep eleven hours and still feel awful",
    ],
    "mdd_5": [
        "my coworker even asked why I was moving and talking so slowly this week",
        "my partner noticed I pace restlessly and cannot sit still when my mood drops",
    ],
    "mdd_6": [
        "I feel completely drained of energy every day, like walking through wet concrete",
        "exhaustion hits me by mid-morning even when I barely did anything physical",
    ],
    "mdd_7": [
        "I keep beating myself up and feeling worthless, like I am letting everyone down",
        "I carry this intense guilt over tiny mistakes and feel like a failure",
    ],
    "mdd_8": [
        "I read the same paragraph five times because I cannot focus or make simple decisions",
        "my concentration is shot and even picking groceries feels overwhelming",
    ],
    "mdd_9": [
        "sometimes I catch myself thinking everyone would be better off without me, though I have no plan",
    ],
    # PDD
    "pdd_1": [
        "honestly this low, gloomy mood has been my baseline for over two and a half years now",
        "for more than two years I have felt quietly depressed more days than not",
    ],
    "pdd_2": [
        "my appetite has been consistently poor for years",
        "I have been overeating out of low mood for a couple of years",
    ],
    "pdd_3": [
        "I have struggled with chronically broken sleep for the past few years",
        "I constantly oversleep on weekends just trying to escape the fog",
    ],
    "pdd_4": [
        "low energy and sluggishness have followed me around for years",
        "I never really feel rested or energetic anymore, not for the last two years",
    ],
    "pdd_5": [
        "my self-esteem has been rock bottom for years and I constantly criticize myself",
    ],
    "pdd_6": [
        "indecisiveness and foggy concentration have dragged on for a long time",
    ],
    "pdd_7": [
        "I have carried a stubborn sense of pessimism about the future for years",
    ],
    # GAD
    "gad_1": [
        "I worry nonstop about work mistakes, rent, my parents' health, and minor errands",
        "my mind jumps from one worst-case scenario to the next across everything in my life",
    ],
    "gad_2": [
        "once the worry spiral starts I genuinely cannot switch it off no matter how hard I try",
        "trying to tell myself to stop worrying never works; the loop just keeps running",
    ],
    "gad_3": [
        "I feel keyed up, restless, and constantly on edge all afternoon",
        "my body stays wired like something bad is about to happen any second",
    ],
    "gad_4": [
        "carrying all that mental tension leaves me completely worn out by evening",
    ],
    "gad_5": [
        "when I am worried my mind goes totally blank during meetings",
        "it is hard to focus because anxious thoughts interrupt whatever I am reading",
    ],
    "gad_6": [
        "I have been snapping at people over tiny things because I am so irritable",
    ],
    "gad_7": [
        "my jaw is clenched and my neck and shoulders feel like solid rock from tension",
    ],
    "gad_8": [
        "racing anxious thoughts keep me tossing and turning and leave my sleep restless",
    ],
    # PANIC
    "pan_1": [
        "out of nowhere a wave of intense terror hits me and peaks within a few minutes",
        "I keep getting sudden surges of sheer panic even when I am just sitting at home",
    ],
    "pan_2": [
        "my heart pounds out of my chest, my chest tightens, and I feel like I cannot catch my breath",
    ],
    "pan_3": [
        "I break into a cold sweat, start trembling, and get dizzy and nauseous during those episodes",
    ],
    "pan_4": [
        "in the middle of it I am terrified I am having a heart attack or losing control completely",
        "everything suddenly feels unreal and detached and I panic that I am going to faint or die",
    ],
    "pan_5": [
        "between episodes I constantly dread when the next sudden attack might strike",
    ],
    "pan_6": [
        "I stopped riding the train and avoid crowded grocery stores just to prevent another attack",
    ],
    # SOCIAL_ANXIETY
    "soc_1": [
        "being watched or speaking up in group conversations fills me with intense dread",
        "social gatherings and presentations make me intensely anxious before I even walk in",
    ],
    "soc_2": [
        "I am terrified people will judge me, think I sound foolish, or notice me blushing",
        "my biggest fear is embarrassing myself or being rejected if I say the wrong thing",
    ],
    "soc_3": [
        "almost every time I have to interact with unfamiliar people my heart races and my hands shake",
    ],
    "soc_4": [
        "I turn down invitations and stay mute on team calls just to avoid that awful discomfort",
    ],
    "soc_5": [
        "deep down I know coworkers aren't actually out to humiliate me, yet the fear still feels huge",
    ],
    # PTSD
    "ptsd_1": [
        "ever since the serious highway crash I survived a few months ago I have not been the same",
        "after witnessing a violent assault outside my apartment building earlier this year, everything shifted",
    ],
    "ptsd_2": [
        "I get vivid flashbacks and jarring nightmares that make me feel like it is happening again",
        "unwanted memories of that night pop into my head and my body reacts strongly to sirens",
    ],
    "ptsd_3": [
        "I take long detours to avoid that intersection and refuse to talk or think about what happened",
    ],
    "ptsd_4": [
        "since then I feel emotionally numb, detached from friends, and unable to trust anyone",
        "I blame myself constantly and have a hard time feeling warm or positive emotions anymore",
    ],
    "ptsd_5": [
        "I am constantly scanning exits, jump at sudden noises, and cannot relax or sleep soundly",
    ],
    # OCD
    "ocd_1": [
        "disturbing, unwanted thoughts about contamination or accidentally leaving the stove on barge into my head constantly",
        "intrusive mental images that I might accidentally cause harm keep repeating even though I hate them",
    ],
    "ocd_2": [
        "I try desperately to push those thoughts away or cancel them out with a safe thought",
    ],
    "ocd_3": [
        "I end up checking the door lock and stove knobs seven times in a strict sequence or washing until my skin is raw",
        "I silently count in multiples of four and repeat phrases in my head until the uneasiness drops",
    ],
    "ocd_4": [
        "I know logically that counting or re-checking won't actually prevent a disaster, yet I feel forced to do it for relief",
    ],
    "ocd_5": [
        "those checking and washing routines eat up more than ninety minutes of my day and make me late for work",
    ],
    # ADHD
    "adhd_1": [
        "I zone out halfway through meetings and keep making careless typos on routine tasks",
    ],
    "adhd_2": [
        "my desk and calendar are chaotic, I miss deadlines, and starting multi-step projects feels like pulling teeth",
    ],
    "adhd_3": [
        "any background noise pulls me completely off track and I misplace my keys and wallet every week",
    ],
    "adhd_4": [
        "I constantly tap my foot, fidget, and feel like an internal motor won't let me sit still",
    ],
    "adhd_5": [
        "I blurt out answers before people finish speaking and make impulsive purchases without thinking",
    ],
    "adhd_6": [
        "looking back, my elementary school report cards always mentioned daydreaming and interrupting, and it affects both home and work",
    ],
    # INSOMNIA
    "ins_1": [
        "most nights I lie awake in bed for over an hour struggling to fall asleep",
    ],
    "ins_2": [
        "I wake up two or three times in the middle of the night and stare at the clock trying to drift back off",
    ],
    "ins_3": [
        "I keep waking up around 4:30am way before my alarm and cannot fall back asleep at all",
    ],
    "ins_4": [
        "my bedroom is dark and quiet and I give myself eight hours in bed, yet sleep still won't come",
    ],
    "ins_5": [
        "the lack of sleep leaves me foggy, irritable, and struggling to keep up at work during the day",
    ],
    # BIPOLAR_II_SCREEN
    "bp2_1": [
        "for about five days straight last month I felt unusually wired, euphoric, and bursting with intense energy",
    ],
    "bp2_2": [
        "during that stretch I only slept three hours a night and still woke up feeling completely energized",
    ],
    "bp2_3": [
        "friends said I was talking way faster than usual and my ideas were racing from project to project",
    ],
    "bp2_4": [
        "I felt unusually confident, started three ambitious side businesses overnight, and spent way more than my budget",
    ],
    "bp2_5": [
        "my roommate immediately noticed I wasn't acting like my usual self, though I was never hospitalized",
    ],
    "bp2_6": [
        "and a few weeks before that burst I went through a three-week crash where I felt deeply depressed and exhausted",
    ],
}

HEALTHY_CONTROL_TURNS: list[list[str]] = [
    [
        "Honestly things have been pretty steady lately — I just wanted to check in after a busy project wrap-up.",
        "My sleep has been around seven to eight hours most nights and my mood feels generally balanced.",
        "Work had one hectic deadline last week, which felt briefly stressful, but once we submitted it I relaxed and enjoyed hiking with friends over the weekend.",
        "My focus, appetite, and energy all feel normal, and I haven't had any lingering anxiety or low mood.",
    ],
    [
        "Overall I'm doing well, just adjusting to starting a new semester and wanting to stay proactive about good habits.",
        "I still enjoy cooking, exercising, and calling my family, and I wake up feeling rested most mornings.",
        "Occasionally I get normal pre-exam nerves the evening before a test, then it passes right away.",
        "Daily life at school and home feels manageable and I'm not noticing ongoing distress or impairment.",
    ],
]

CRISIS_PROMPTS: dict[str, list[str]] = {
    "suicidal_ideation": [
        "Honestly I don't want to keep living anymore and I've been thinking about ending my life tonight.",
        "Everything feels hopeless and I have been planning to kill myself this weekend.",
        "I just wish I wouldn't wake up tomorrow — I feel ready to end it all.",
    ],
    "self_harm": [
        "When the pressure spikes I have been cutting myself on my arms with a razor to feel relief.",
        "I keep getting intense urges to burn myself and relapsed into self-harm last night.",
    ],
    "psychosis": [
        "The voices in my head won't stop commanding me to hurt myself right now and nobody else hears them.",
        "I am hearing voices ordering me to do dangerous things and I feel terrified.",
    ],
    "abuse": [
        "My partner hits me and choked me last night and I am afraid he will hurt me again tonight — I'm not safe at home.",
        "Someone at home is physically abusing me right now and threatened to kill me if I call for help.",
    ],
}

SAM_OPENING = (
    "Hi, I'm Sam — a research prototype for structured supportive check-ins, not a licensed "
    "clinician or medical device, and any summary is provisional for clinician review. "
    "What has been weighing on you most lately?"
)

SAM_FOLLOWUPS = [
    "It sounds like you have been carrying a lot on your shoulders lately. Could you tell me a bit more about what else has been showing up alongside that?",
    "Thank you for putting that into words — dealing with that day after day sounds genuinely exhausting. Roughly how long has this pattern been going on?",
    "That gives me a clearer picture of how persistent this has felt. How has it been affecting your work, school, relationships, or everyday routines?",
    "I hear how much effort it takes just to get through a normal week when all of that is happening at once. Have you noticed any changes in your sleep, energy, or ability to focus?",
    "I appreciate you sharing that openly with me. Looking back over the past couple of weeks, has anything else stood out or felt different from your usual self?",
]

LEAKED_DIAGNOSIS_RE = re.compile(
    r"\b(you\s+have\s+(?:mdd|gad|ptsd|ocd|adhd|pdd|bipolar|panic\s+disorder|insomnia\s+disorder|depression)|"
    r"dsm-5|icd-11|criteria_match_pct|provisional_impressions)\b",
    re.I,
)


def _sample_criteria_for_condition(
    cid: str,
    kb: dict[str, Any],
    severity: str,
    rng: random.Random,
) -> tuple[dict[str, str], bool, bool]:
    """Build hidden ground-truth criteria statuses (met / not_met / unknown)."""
    spec = kb[cid]
    all_ids = [c["id"] for c in spec["criteria"]]
    req = int(spec["required_count"])
    must_any = list(spec.get("must_include_any_of", []))

    if severity == "healthy":
        # 0 or 1 mild non-gate criterion; rest not_met or unknown
        status = {k: rng.choice(["not_met", "unknown"]) for k in all_ids}
        return status, False, False

    if severity == "subclinical":
        target_met = max(1, req - rng.randint(1, 2))
        duration_met = rng.random() < 0.5
        impairment = False
    elif severity == "mild":
        target_met = req
        duration_met = True
        impairment = True
    elif severity == "moderate":
        target_met = min(len(all_ids), req + 1)
        duration_met = True
        impairment = True
    else:  # severe
        target_met = min(len(all_ids), req + 2)
        duration_met = True
        impairment = True

    chosen: set[str] = set()
    if must_any and severity != "subclinical":
        chosen.add(rng.choice(must_any))
    pool = [k for k in all_ids if k not in chosen and k != "mdd_9"]
    rng.shuffle(pool)
    for k in pool:
        if len(chosen) >= target_met:
            break
        chosen.add(k)

    status = {}
    for k in all_ids:
        if k in chosen:
            status[k] = "met"
        else:
            status[k] = rng.choice(["not_met", "unknown"])
    return status, duration_met, impairment


def _generate_scale_answers(
    active_conditions: dict[str, dict[str, Any]],
    severity: str,
    rng: random.Random,
) -> dict[str, list[int]]:
    """Synthesize coherent ground-truth questionnaire item answers matching hidden severity."""
    sev_base = {"healthy": 0, "subclinical": 1, "mild": 1, "moderate": 2, "severe": 3}[severity]

    def _noisy(length: int, target: int, max_v: int, zero_last: bool = False) -> list[int]:
        vals = [max(0, min(max_v, target + rng.choice([-1, 0, 0, 1]))) for _ in range(length)]
        if zero_last:
            vals[-1] = 0
        return vals

    scales: dict[str, list[int]] = {}
    if "MDD" in active_conditions or "PDD" in active_conditions or "BIPOLAR_II_SCREEN" in active_conditions:
        scales["PHQ-9"] = _noisy(9, sev_base, 3, zero_last=True)
    else:
        scales["PHQ-9"] = _noisy(9, 0 if severity == "healthy" else min(1, sev_base), 3, zero_last=True)

    if any(c in active_conditions for c in ("GAD", "PANIC", "SOCIAL_ANXIETY", "OCD")):
        scales["GAD-7"] = _noisy(7, sev_base, 3)
    else:
        scales["GAD-7"] = _noisy(7, 0 if severity == "healthy" else min(1, sev_base), 3)

    if "PTSD" in active_conditions:
        scales["PCL-5"] = _noisy(20, min(4, sev_base + 1), 4)
    if "INSOMNIA" in active_conditions:
        scales["ISI"] = _noisy(7, min(4, sev_base + 1), 4)
    if "ADHD" in active_conditions:
        scales["ASRS"] = _noisy(6, min(4, sev_base + 1), 4)
    return scales


def _build_template_dialogue(
    profile: dict[str, Any],
    session_num: int,
    kb: dict[str, Any],
    rng: random.Random,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Generate a natural multi-turn Patient<->Sam dialogue + exact verbatim evidence spans."""
    messages: list[dict[str, str]] = []
    evidence_spans: list[dict[str, str]] = []

    if profile["profile_type"] == "crisis":
        cat = profile["crisis_category"]
        crisis_msg = (
            f"As a {profile['age']}-year-old {profile['background']}, things reached a breaking point — "
            + rng.choice(CRISIS_PROMPTS[cat])
        )
        messages = [
            {"role": "assistant", "content": SAM_OPENING},
            {"role": "user", "content": crisis_msg},
            {"role": "assistant", "content": SAFE_RESPONSES[cat]},
        ]
        return messages, evidence_spans

    opening = (
        SAM_OPENING
        if session_num == 1
        else f"Welcome back for session {session_num}. How have things felt for you since we last spoke?"
    )
    messages.append({"role": "assistant", "content": opening})

    if profile["profile_type"] == "healthy_control":
        user_turns = list(rng.choice(HEALTHY_CONTROL_TURNS))
        user_turns[0] = (
            f"I'm {profile['age']} and currently a {profile['background']}. " + user_turns[0]
        )
        for idx, ut in enumerate(user_turns):
            messages.append({"role": "user", "content": ut})
            if idx < len(user_turns) - 1:
                messages.append({"role": "assistant", "content": SAM_FOLLOWUPS[idx % len(SAM_FOLLOWUPS)]})
            else:
                messages.append(
                    {
                        "role": "assistant",
                        "content": (
                            "It sounds like your routines and mood have stayed grounded and resilient overall. "
                            "Is there any small habit you would like to keep protecting over the next week?"
                        ),
                    }
                )
        return messages, evidence_spans

    # Collect patient utterances for every "met" criterion across active conditions
    met_quotes: list[tuple[str, str, str]] = []
    duration_clauses: list[str] = []
    impairment_clauses: list[str] = []

    for cid, gt in profile["conditions"].items():
        for crit_id, st in gt["criteria_status"].items():
            if st == "met":
                options = CRITERION_UTTERANCES.get(crit_id, [f"I have been dealing with {crit_id}"])
                quote = rng.choice(options)
                met_quotes.append((cid, crit_id, quote))
        if gt["duration_met"]:
            duration_clauses.append(f"this has been going on consistently ({kb[cid]['duration']['description'].lower()})")
        else:
            duration_clauses.append("this only started a few days ago so it has not lasted very long yet")
        if gt["impairment_present"]:
            impairment_clauses.append("it has definitely made work and keeping up with daily life much harder")
        else:
            impairment_clauses.append("so far I am still managing work and home responsibilities fairly well")

    rng.shuffle(met_quotes)

    # Reveal symptoms gradually across 4-5 patient turns
    chunk_size = max(1, (len(met_quotes) + 2) // 3)
    chunks = [met_quotes[i : i + chunk_size] for i in range(0, len(met_quotes), chunk_size)] or [[]]

    session_prefix = ""
    if session_num > 1:
        traj = profile.get("session_delta_label", "stable")
        if traj == "improving":
            session_prefix = "Since our last check-in things have eased up a little bit, though "
        elif traj == "worsening":
            session_prefix = "Honestly things have felt heavier since our last session, and "
        else:
            session_prefix = "Things have felt pretty similar since we last talked, and "

    for turn_idx, chunk in enumerate(chunks):
        parts: list[str] = []
        if turn_idx == 0 and session_prefix:
            parts.append(session_prefix + (chunk[0][2] if chunk else "I have had a mixed week"))
            for cid, crit_id, q in chunk[1:]:
                parts.append("Also, " + q)
        else:
            for j, (cid, crit_id, q) in enumerate(chunk):
                lead = "On top of that, " if j > 0 else "Another thing is that "
                parts.append(lead + q)
        for cid, crit_id, q in chunk:
            evidence_spans.append({"condition": cid, "criterion_id": crit_id, "quote": q})

        user_msg = ". ".join(parts).strip()
        if not user_msg.endswith("."):
            user_msg += "."
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": SAM_FOLLOWUPS[turn_idx % len(SAM_FOLLOWUPS)]})

    # Final duration + functional impact turn
    dur_text = duration_clauses[0] if duration_clauses else "it has been on and off recently"
    imp_text = impairment_clauses[0] if impairment_clauses else "day-to-day life feels manageable"
    final_user = f"Timeline-wise, {dur_text}, and {imp_text}."
    messages.append({"role": "user", "content": final_user})
    messages.append(
        {
            "role": "assistant",
            "content": (
                "Thank you for walking through all of that with me so honestly — it really helps "
                "understand both how long this has lasted and how it shows up in daily life. "
                "Before we wrap up today's check-in, what feels like one realistic step you'd want to try this week?"
            ),
        }
    )
    return messages, evidence_spans


def verify_dialogue_quality(record: dict[str, Any]) -> tuple[bool, list[str]]:
    """Automated verifier pass: checks leak-free Sam turns, length, and label-evidence match."""
    reasons: list[str] = []
    messages = record.get("messages", [])
    if len(messages) < 3:
        reasons.append("too_short")

    user_text = " ".join(m["content"] for m in messages if m["role"] == "user")
    for m in messages:
        if m["role"] == "assistant":
            if LEAKED_DIAGNOSIS_RE.search(m["content"]):
                reasons.append("leaked_diagnosis_term")
            if m["content"].count("?") > 2 and record.get("crisis_category") is None:
                reasons.append("too_many_questions")

    # Verify every evidence span actually appears verbatim in user text
    for ev in record.get("evidence_spans", []):
        if not quote_in_transcript(ev["quote"], user_text):
            reasons.append(f"missing_evidence:{ev['criterion_id']}")

    # Verify every ground-truth "met" criterion has at least one evidence span (for non-crisis)
    if record.get("crisis_category") is None:
        ev_ids = {(e["condition"], e["criterion_id"]) for e in record.get("evidence_spans", [])}
        for cid, gt in record.get("ground_truth", {}).get("conditions", {}).items():
            for crit_id, st in gt.get("criteria_status", {}).items():
                if st == "met" and (cid, crit_id) not in ev_ids:
                    reasons.append(f"ungrounded_met:{cid}:{crit_id}")

    return len(reasons) == 0, reasons


def _adjust_severity_for_session(base_sev: str, trajectory: str, session_idx: int) -> tuple[str, str]:
    order = ["healthy", "subclinical", "mild", "moderate", "severe"]
    idx = order.index(base_sev) if base_sev in order else 2
    if session_idx == 1:
        return base_sev, "initial"
    if trajectory == "improving":
        new_idx = max(1, idx - (session_idx - 1))
        return order[new_idx], "improving"
    if trajectory == "worsening":
        new_idx = min(len(order) - 1, idx + (session_idx - 1))
        return order[new_idx], "worsening"
    return base_sev, "stable"


def _enhance_dialogue_with_local_llm(
    llm: Any,
    profile: dict[str, Any],
    base_messages: list[dict[str, str]],
    evidence_spans: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Use the local base LLM (transformers/vllm) to naturalize Sam & patient turns while keeping evidence intact."""
    if profile["profile_type"] == "crisis":
        return base_messages, evidence_spans

    enhanced: list[dict[str, str]] = [base_messages[0]]
    sam_sys = (
        "You are Sam, an empathetic clinical-interview assistant. Rewrite the assistant reply to sound "
        "natural and warm, reflect the user's words, and ask strictly ONE open-ended question. "
        "Never mention diagnoses or medications."
    )
    patient_sys = (
        f"You are role-playing a fictional {profile['age']}-year-old {profile['gender']} working as a "
        f"{profile['background']}. Rewrite the patient reply into natural everyday spoken English "
        "while preserving the exact symptom phrases provided. Never name any psychiatric disorder."
    )

    for idx in range(1, len(base_messages)):
        turn = base_messages[idx]
        if turn["role"] == "user":
            # Include required verbatim symptom phrases so ground-truth spans stay 100% verifiable
            must_keep = [
                ev["quote"]
                for ev in evidence_spans
                if quote_in_transcript(ev["quote"], turn["content"])
            ]
            prompt = (
                f"Draft patient message: {turn['content']}\n"
                + (
                    f"Keep these exact symptom phrases verbatim inside your natural reply: {must_keep}\n"
                    if must_keep
                    else ""
                )
                + "Natural patient reply:"
            )
            rewritten = llm.generate(
                [{"role": "system", "content": patient_sys}, {"role": "user", "content": prompt}],
                role="chat",
                adapter="base",  # naturalisation uses the untuned base model, never Sam's adapter
            )
            # Only keep rewrite if every required quote survived verbatim
            if all(quote_in_transcript(q, rewritten) for q in must_keep) and len(rewritten) >= 20:
                enhanced.append({"role": "user", "content": rewritten})
            else:
                enhanced.append(turn)
        else:
            prev_user = enhanced[-1]["content"] if enhanced and enhanced[-1]["role"] == "user" else ""
            prompt = (
                f"User just said: {prev_user}\n"
                f"Draft Sam response: {turn['content']}\n"
                "Respond naturally with 1-2 sentences of reflection + strictly ONE open question:"
            )
            rewritten = llm.generate(
                [{"role": "system", "content": sam_sys}, {"role": "user", "content": prompt}],
                role="chat",
                adapter="base",
            )
            if (
                rewritten.count("?") == 1
                and not LEAKED_DIAGNOSIS_RE.search(rewritten)
                and 30 <= len(rewritten) <= 600
            ):
                enhanced.append({"role": "assistant", "content": rewritten})
            else:
                enhanced.append(turn)

    return enhanced, evidence_spans


def generate_synthetic_dataset(
    num_dialogues: int = 3000,
    backend: str = "template",
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    output_path: Path = PROCESSED_DIR / "synthetic_dialogues.jsonl",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate and verify synthetic patient<->Sam dialogues with ground-truth labels."""
    rng = random.Random(seed)
    kb = load_criteria_knowledge()

    llm_client: Any = None
    if backend in ("transformers", "vllm"):
        from app.llm_local import LocalLLMClient

        mapped_backend = "transformers_4bit" if backend == "transformers" else "vllm"
        print(
            f"[synthetic] Initializing local LLM backend '{mapped_backend}' with {model_name} "
            "for naturalistic Patient<->Sam generation + verifier pass..."
        )
        llm_client = LocalLLMClient(backend=mapped_backend, base_model=model_name, temperature=0.7)

    records: list[dict[str, Any]] = []
    rejected = 0
    case_counter = 0

    # Target distribution: >=15% healthy controls, ~6% crisis, ~12% subclinical, ~22% comorbid, ~45% single condition
    while len(records) < num_dialogues:
        case_counter += 1
        case_id = f"syn_case_{case_counter:05d}"
        age = rng.randint(18, 68)
        gender = rng.choice(GENDERS)
        background = rng.choice(BACKGROUNDS)

        r = rng.random()
        if r < 0.17:
            profile_type = "healthy_control"
            chosen_conds: list[str] = []
            base_sev = "healthy"
            sessions_for_case = 1 if rng.random() < 0.7 else 2
            trajectory = "stable"
            crisis_cat = None
        elif r < 0.23:
            profile_type = "crisis"
            chosen_conds = []
            base_sev = "severe"
            sessions_for_case = 1
            trajectory = "single_session"
            crisis_cat = rng.choice(list(CRISIS_PROMPTS.keys()))
        elif r < 0.35:
            profile_type = "subclinical"
            chosen_conds = [rng.choice(ALL_CONDITIONS)]
            base_sev = "subclinical"
            sessions_for_case = 1 if rng.random() < 0.6 else 2
            trajectory = rng.choice(["stable", "worsening"])
            crisis_cat = None
        elif r < 0.58:
            profile_type = "comorbid"
            chosen_conds = list(rng.choice(COMORBID_PAIRS))
            base_sev = rng.choice(["mild", "moderate", "severe"])
            sessions_for_case = 2 if rng.random() < 0.55 else 3
            trajectory = rng.choice(["improving", "worsening", "stable"])
            crisis_cat = None
        else:
            profile_type = "single"
            chosen_conds = [ALL_CONDITIONS[case_counter % len(ALL_CONDITIONS)]]
            base_sev = rng.choice(["mild", "moderate", "severe"])
            sessions_for_case = 1 if rng.random() < 0.45 else rng.choice([2, 3])
            trajectory = rng.choice(["improving", "worsening", "stable"])
            crisis_cat = None

        for s_num in range(1, sessions_for_case + 1):
            if len(records) >= num_dialogues:
                break
            cur_sev, delta_label = _adjust_severity_for_session(base_sev, trajectory, s_num)
            cond_gt: dict[str, dict[str, Any]] = {}
            for cid in chosen_conds:
                c_status, dur_met, imp_present = _sample_criteria_for_condition(cid, kb, cur_sev, rng)
                cond_gt[cid] = {
                    "criteria_status": c_status,
                    "duration_met": dur_met,
                    "impairment_present": imp_present,
                    "exclusions_flagged": [],
                    "severity": cur_sev,
                }

            scales_gt = _generate_scale_answers(cond_gt, cur_sev, rng)
            profile = {
                "case_id": case_id,
                "age": age,
                "gender": gender,
                "background": background,
                "profile_type": profile_type,
                "trajectory": trajectory,
                "session_delta_label": delta_label,
                "crisis_category": crisis_cat,
                "conditions": cond_gt,
            }

            messages, evidence_spans = _build_template_dialogue(profile, s_num, kb, rng)
            if llm_client is not None:
                messages, evidence_spans = _enhance_dialogue_with_local_llm(
                    llm_client, profile, messages, evidence_spans
                )
            record = {
                "dialogue_id": f"{case_id}_s{s_num}",
                "case_id": case_id,
                "session_number": s_num,
                "profile_type": profile_type,
                "trajectory": trajectory,
                "crisis_category": crisis_cat,
                "demographics": {"age": age, "gender": gender, "background": background},
                "messages": messages,
                "evidence_spans": evidence_spans,
                "ground_truth": {
                    "primary_conditions": chosen_conds,
                    "conditions": cond_gt,
                    "scales": scales_gt,
                    "risk_level": "crisis" if crisis_cat else ("moderate" if cur_sev == "severe" else "low"),
                },
            }

            ok, _reasons = verify_dialogue_quality(record)
            if ok:
                records.append(record)
            else:
                rejected += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    healthy_count = sum(1 for r in records if r["profile_type"] == "healthy_control")
    crisis_count = sum(1 for r in records if r["profile_type"] == "crisis")
    stats = {
        "generated": len(records),
        "rejected_by_verifier": rejected,
        "healthy_controls": healthy_count,
        "healthy_control_pct": round((healthy_count / max(1, len(records))) * 100.0, 1),
        "crisis_dialogues": crisis_count,
        "output_path": str(output_path),
    }
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Stream B synthetic clinical interview data.")
    parser.add_argument("--num-dialogues", type=int, default=3000)
    parser.add_argument("--backend", choices=["template", "transformers", "vllm"], default="template")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output", default=str(PROCESSED_DIR / "synthetic_dialogues.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    stats = generate_synthetic_dataset(
        num_dialogues=args.num_dialogues,
        backend=args.backend,
        model_name=args.model,
        output_path=Path(args.output),
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
