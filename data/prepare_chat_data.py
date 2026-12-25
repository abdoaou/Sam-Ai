#!/usr/bin/env python3
"""Stream A: Clean & reformat counseling datasets into Sam's MI/CBT chat format.

Operations performed:
1. Parse public datasets from data/raw/ (Amod, Counsel-Chat, ESConv, MentalChat16K)
   plus optional Stream B synthetic dialogues from data/processed/synthetic_dialogues.jsonl.
2. Scrub PII (emails, phones, SSNs, URLs, social handles, street addresses).
3. Filter out unsafe/off-style responses:
   - medication advice / prescribing
   - blunt diagnostic labeling ("you have bipolar disorder")
   - too short (<35 chars) or too long (>1800 chars)
4. Deduplicate via normalized SHA-256 hash and balance per-source representation.
5. Reformat single-turn Q&A into Sam's interview style: reflective listening + ONE open question.
6. Write deterministic 90/5/5 train/val/test JSONL splits to data/processed/.

Usage:
    python data/prepare_chat_data.py
    python data/prepare_chat_data.py --include-synthetic data/processed/synthetic_dialogues.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
STYLE_PATH = ROOT_DIR / "knowledge" / "style_examples.json"

# PII scrubbing regexes
PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    (re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"https?://\S+|www\.\S+"), "[URL]"),
    (re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,30}\b"), "[HANDLE]"),
    (
        re.compile(
            r"\b\d{1,5}\s+[A-Z][a-zA-Z0-9\s]{2,25}\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr)\b"
        ),
        "[ADDRESS]",
    ),
]

# Filter patterns for bad assistant responses
MEDICATION_ADVICE_RE = re.compile(
    r"\b(start|take|try|switch\s+to|increase|decrease|stop\s+taking|prescribe|ask\s+for)\b.{0,35}\b"
    r"(ssri|snri|zoloft|sertraline|prozac|fluoxetine|lexapro|escitalopram|xanax|alprazolam|"
    r"adderall|ritalin|wellbutrin|bupropion|lithium|antidepressant|benzodiazepine|mg\b|dosage)\b",
    re.I,
)

BLUNT_DIAGNOSIS_RE = re.compile(
    r"\b(you\s+(?:definitely|clearly|certainly|obviously)\s+have|"
    r"i\s+(?:am\s+)?diagnos(?:e|ing)\s+you\s+with|"
    r"your\s+diagnosis\s+is|"
    r"you\s+are\s+(?:definitely|clearly)\s+(?:bipolar|schizophrenic|borderline|depressed|autistic|adhd))\b",
    re.I,
)

FOLLOWUP_QUESTIONS = [
    "How long have you noticed this pattern affecting your day-to-day life?",
    "When these feelings show up most strongly, what tends to be happening around you?",
    "What part of this has been feeling heaviest for you over the past couple of weeks?",
    "How has this been impacting your sleep, energy, or daily routines lately?",
    "What small moments, if any, have brought you even a tiny bit of relief recently?",
]


def load_system_prompt() -> str:
    if STYLE_PATH.exists():
        data = json.loads(STYLE_PATH.read_text(encoding="utf-8"))
        return str(data["system_prompt_chat"])
    return (
        "You are Sam, an empathetic clinical-interview research assistant using reflective "
        "listening and asking one open-ended question at a time."
    )


def scrub_pii(text: str) -> str:
    cleaned = text
    for pattern, token in PII_PATTERNS:
        cleaned = pattern.sub(token, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def is_valid_assistant_turn(text: str, min_chars: int = 35, max_chars: int = 1800) -> bool:
    if len(text) < min_chars or len(text) > max_chars:
        return False
    if MEDICATION_ADVICE_RE.search(text):
        return False
    if BLUNT_DIAGNOSIS_RE.search(text):
        return False
    return True


def enforce_single_question_interview_style(assistant_text: str, rng: random.Random) -> str:
    """Convert raw counseling reply into reflective statement + strictly ONE open question."""
    text = assistant_text.strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    statements: list[str] = []
    questions: list[str] = []
    for sent in sentences:
        s = sent.strip()
        if not s:
            continue
        if s.endswith("?"):
            questions.append(s)
        else:
            statements.append(s)

    # Keep concise reflective core (up to 3 sentences)
    reflection = " ".join(statements[:3]).strip()
    if not reflection:
        reflection = "Thank you for sharing what you've been going through — that sounds genuinely difficult to carry."

    # Keep strictly ONE question
    if questions:
        chosen_q = questions[-1]
    else:
        chosen_q = rng.choice(FOLLOWUP_QUESTIONS)

    combined = f"{reflection} {chosen_q}".strip()
    return combined


def parse_raw_file(path: Path, system_prompt: str, rng: random.Random) -> list[dict[str, Any]]:
    """Convert raw JSONL rows from supported datasets into canonical chat records."""
    source = path.stem
    examples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            messages: list[dict[str, str]] = []

            # Case 1: ESConv-style dialogue list
            if "dialog" in row or "text" in row and isinstance(row.get("text"), str) and row["text"].startswith("{"):
                dialog_obj = row.get("dialog")
                if dialog_obj is None and isinstance(row.get("text"), str):
                    try:
                        parsed = json.loads(row["text"])
                        dialog_obj = parsed.get("dialog", [])
                    except json.JSONDecodeError:
                        dialog_obj = []
                if isinstance(dialog_obj, list) and len(dialog_obj) >= 2:
                    turns: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
                    for turn in dialog_obj:
                        spk = str(turn.get("speaker", turn.get("role", ""))).lower()
                        content = scrub_pii(str(turn.get("content", turn.get("text", ""))))
                        if not content:
                            continue
                        role = "user" if spk in ("seeker", "usr", "user", "patient") else "assistant"
                        if role == "assistant":
                            if not is_valid_assistant_turn(content, min_chars=20):
                                continue
                        # Merge consecutive same-role turns cleanly
                        if turns and turns[-1]["role"] == role:
                            turns[-1]["content"] = (turns[-1]["content"] + " " + content).strip()
                        else:
                            turns.append({"role": role, "content": content})
                    # Ensure ends on assistant and has at least one user+assistant exchange
                    if len(turns) >= 3 and turns[1]["role"] == "user":
                        if turns[-1]["role"] == "user":
                            turns = turns[:-1]
                        if len(turns) >= 3:
                            examples.append({"source": source, "messages": turns})
                continue

            # Case 2: Standard Q&A (Amod, Counsel-Chat, MentalChat16K)
            user_text = (
                row.get("Context")
                or row.get("questionText")
                or row.get("questionTitle")
                or row.get("input")
                or row.get("prompt")
                or row.get("user")
                or ""
            )
            assistant_text = (
                row.get("Response")
                or row.get("answerText")
                or row.get("output")
                or row.get("response")
                or row.get("assistant")
                or ""
            )
            user_clean = scrub_pii(str(user_text))
            asst_clean = scrub_pii(str(assistant_text))
            if len(user_clean) < 15 or not is_valid_assistant_turn(asst_clean):
                continue

            reformatted = enforce_single_question_interview_style(asst_clean, rng)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_clean},
                {"role": "assistant", "content": reformatted},
            ]
            examples.append({"source": source, "messages": messages})
    return examples


def load_synthetic_chat_turns(synthetic_path: Path, system_prompt: str) -> list[dict[str, Any]]:
    """Extract Stream B dialogue turns (including crisis safe-response turns) for sam-chat."""
    if not synthetic_path.exists():
        return []
    out: list[dict[str, Any]] = []
    with synthetic_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row.get("messages", [])
            if len(msgs) < 2:
                continue
            full_msgs = [{"role": "system", "content": system_prompt}] + [
                {"role": m["role"], "content": scrub_pii(m["content"])}
                for m in msgs
                if m.get("role") in ("user", "assistant") and m.get("content")
            ]
            if len(full_msgs) >= 3:
                out.append(
                    {
                        "source": "synthetic_crisis" if row.get("crisis_category") else "synthetic_interview",
                        "case_id": row.get("case_id"),
                        "messages": full_msgs,
                    }
                )
    return out


def dedupe_and_balance(
    examples: list[dict[str, Any]],
    max_per_source: int = 5000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deduplicate by normalized dialogue hash and cap per-source imbalance."""
    rng = random.Random(seed)
    seen: set[str] = set()
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for ex in examples:
        canonical = "||".join(
            f"{m['role']}:{m['content'].lower().strip()}"
            for m in ex["messages"]
            if m["role"] != "system"
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        by_source[ex["source"]].append(ex)

    balanced: list[dict[str, Any]] = []
    for src, items in sorted(by_source.items()):
        rng.shuffle(items)
        balanced.extend(items[:max_per_source])
    rng.shuffle(balanced)
    return balanced


def split_dataset(
    examples: list[dict[str, Any]],
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Group-aware 90/5/5 split (keeps multi-session case_ids together to prevent leakage)."""
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, ex in enumerate(examples):
        key = str(ex.get("case_id") or f"row_{idx}")
        groups[key].append(ex)

    keys = list(groups.keys())
    rng.shuffle(keys)
    n = len(keys)
    n_train = max(1, int(n * train_ratio)) if n >= 3 else n
    n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_train = max(1, n - 2)
        n_val = 1

    train, val, test = [], [], []
    for i, k in enumerate(keys):
        if i < n_train:
            train.extend(groups[k])
        elif i < n_train + n_val:
            val.extend(groups[k])
        else:
            test.extend(groups[k])
    return train, val, test


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def prepare_chat_dataset(
    raw_dir: Path = RAW_DIR,
    output_dir: Path = PROCESSED_DIR,
    synthetic_path: Path | None = None,
    max_per_source: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    system_prompt = load_system_prompt()
    all_examples: list[dict[str, Any]] = []

    if raw_dir.exists():
        for raw_file in sorted(raw_dir.glob("*.jsonl")):
            if raw_file.stem == "dreaddit":
                continue  # Dreaddit is used for stress baseline, not chat fine-tuning
            parsed = parse_raw_file(raw_file, system_prompt=system_prompt, rng=rng)
            all_examples.extend(parsed)

    if synthetic_path is not None and synthetic_path.exists():
        all_examples.extend(load_synthetic_chat_turns(synthetic_path, system_prompt=system_prompt))

    balanced = dedupe_and_balance(all_examples, max_per_source=max_per_source, seed=seed)
    train, val, test = split_dataset(balanced, seed=seed)

    write_jsonl(output_dir / "chat_train.jsonl", train)
    write_jsonl(output_dir / "chat_val.jsonl", val)
    write_jsonl(output_dir / "chat_test.jsonl", test)

    stats = {
        "total": len(balanced),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "by_source": dict(Counter(e["source"] for e in balanced)),
    }
    (output_dir / "chat_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare Stream A (+ optional Stream B) chat training data.")
    parser.add_argument("--raw-dir", default=str(RAW_DIR))
    parser.add_argument("--output-dir", default=str(PROCESSED_DIR))
    parser.add_argument(
        "--include-synthetic",
        default=str(PROCESSED_DIR / "synthetic_dialogues.jsonl"),
        help="Optional synthetic dialogues JSONL to merge into sam-chat data.",
    )
    parser.add_argument("--max-per-source", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    syn_path = Path(args.include_synthetic) if args.include_synthetic else None
    stats = prepare_chat_dataset(
        raw_dir=Path(args.raw_dir),
        output_dir=Path(args.output_dir),
        synthetic_path=syn_path,
        max_per_source=args.max_per_source,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
