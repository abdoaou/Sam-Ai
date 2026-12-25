#!/usr/bin/env python3
"""Download public mental-health NLP datasets via HuggingFace `datasets`.

Also prints DUA / licensing instructions for gated academic datasets (DAIC-WOZ /
E-DAIC, eRisk, RSDD/SMHD, CLPsych, AnnoMI) and provides local-path loaders so
the entire project works cleanly with or without gated data.

Policy: Never scrapes websites. Uses official HuggingFace `datasets` loaders only.

Usage:
    python data/download_datasets.py
    python data/download_datasets.py --datasets amod counsel_chat esconv
    python data/download_datasets.py --list-only
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

RAW_DIR = Path(__file__).resolve().parent / "raw"

PUBLIC_DATASETS: dict[str, dict[str, Any]] = {
    "amod": {
        "hf_ids": ["Amod/mental_health_counseling_conversations"],
        "license": "Open / Public Research (see HF dataset card)",
        "role": "Stream A: counseling Q&A pairs",
    },
    "counsel_chat": {
        "hf_ids": ["nbertagnolli/counsel-chat"],
        "license": "MIT / Public Research (Bertagnolli, 2020)",
        "role": "Stream A: therapist-authored Q&A pairs",
    },
    "esconv": {
        "hf_ids": ["thu-coai/esconv"],
        "license": "MIT / CC-BY-4.0 (Liu et al., ACL 2021)",
        "role": "Stream A: multi-turn emotional support dialogues with strategy labels",
    },
    "mentalchat16k": {
        "hf_ids": ["ShenLab/MentalChat16K"],
        "license": "CC-BY-4.0 / Research (see HF dataset card)",
        "role": "Stream A: empathetic counseling conversations",
    },
    "dreaddit": {
        "hf_ids": ["andreagasparini/dreaddit", "mrm8488/dreaddit"],
        "license": "Academic Research (Turcan & McKeown, EMNLP 2019)",
        "role": "Baseline stress-detection benchmark (eval/baselines.py)",
    },
}

GATED_DATASETS: dict[str, dict[str, str]] = {
    "DAIC-WOZ / E-DAIC": {
        "custodian": "USC Institute for Creative Technologies (ICT)",
        "url": "https://dcapswoz.ict.usc.edu/",
        "instructions": (
            "Submit an academic EULA request on the USC ICT portal. Once approved, extract "
            "transcript CSVs (*_TRANSCRIPT.csv) and train/dev/test PHQ-8 label CSVs into a "
            "local folder (e.g., data/raw/daic_woz/) and pass --daic-woz-dir to eval/run_eval.py."
        ),
    },
    "eRisk (CLEF)": {
        "custodian": "University of A Coruna / CLEF Labs",
        "url": "https://erisk.irlab.org/",
        "instructions": "Register for CLEF eRisk and sign the task User Agreement; pass local folder path to loader.",
    },
    "RSDD / SMHD": {
        "custodian": "Georgetown University IR Lab",
        "url": "https://ir.cs.georgetown.edu/resources/",
        "instructions": "Sign the Georgetown Data Usage Agreement (DUA) via an academic institution; pass local JSONL path.",
    },
    "CLPsych": {
        "custodian": "CLPsych Organizing Committee",
        "url": "https://clpsych.org/",
        "instructions": "Obtain ethics/IRB approval and sign the CLPsych shared-task DUA; pass local path to loader.",
    },
    "AnnoMI": {
        "custodian": "Wu et al. (ICASSP 2022)",
        "url": "https://github.com/uccollab/AnnoMI",
        "instructions": "Verify repository license terms, download AnnoMI-full.csv locally, and pass to load_annomi().",
    },
}


def download_public_dataset(name: str, output_dir: Path = RAW_DIR, max_rows: int | None = None) -> Path | None:
    """Download a single public dataset from HuggingFace and save as JSONL."""
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("HuggingFace `datasets` package is required: pip install datasets") from exc

    spec = PUBLIC_DATASETS[name]
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{name}.jsonl"

    last_err: Exception | None = None
    for hf_id in spec["hf_ids"]:
        try:
            print(f"[download] Fetching {name} from HuggingFace: {hf_id} ...")
            ds = load_dataset(hf_id)
            count = 0
            with out_path.open("w", encoding="utf-8") as fh:
                for split_name, split_ds in ds.items():
                    for row in split_ds:
                        record = dict(row)
                        record["_source"] = name
                        record["_hf_id"] = hf_id
                        record["_split"] = split_name
                        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                        count += 1
                        if max_rows is not None and count >= max_rows:
                            break
                    if max_rows is not None and count >= max_rows:
                        break
            print(f"[download] Saved {count} records -> {out_path}")
            return out_path
        except Exception as err:
            last_err = err
            print(f"[download] Warning: could not load {hf_id}: {err}")

    print(f"[download] Failed to download '{name}'. Last error: {last_err}")
    return None


def load_daic_woz(local_dir: str | Path) -> list[dict[str, Any]]:
    """Load locally obtained DAIC-WOZ / E-DAIC transcripts + PHQ-8 labels.

    Expected layout inside `local_dir`:
      - Labels CSV containing `Participant_ID` and `PHQ8_Score` (e.g., dev_split_Depression_AVEC2017.csv)
      - Transcript files named `<Participant_ID>_TRANSCRIPT.csv` (tab- or comma-delimited)
    """
    base = Path(local_dir)
    if not base.exists():
        raise FileNotFoundError(
            f"DAIC-WOZ directory '{base}' not found. See data/LICENSES.md for USC ICT access instructions."
        )

    labels_by_pid: dict[str, float] = {}
    for csv_path in base.rglob("*.csv"):
        if "transcript" in csv_path.name.lower():
            continue
        try:
            with csv_path.open("r", encoding="utf-8", errors="ignore") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames:
                    continue
                if "Participant_ID" in reader.fieldnames and "PHQ8_Score" in reader.fieldnames:
                    for row in reader:
                        pid = str(row["Participant_ID"]).strip()
                        score = row["PHQ8_Score"]
                        if pid and score not in (None, "", "NA"):
                            labels_by_pid[pid] = float(score)
        except Exception:
            continue

    records: list[dict[str, Any]] = []
    for t_path in sorted(base.rglob("*_TRANSCRIPT.csv")):
        pid = t_path.name.split("_")[0]
        utterances: list[dict[str, str]] = []
        raw_text = t_path.read_text(encoding="utf-8", errors="ignore")
        delimiter = "\t" if "\t" in raw_text.splitlines()[0] else ","
        reader = csv.DictReader(raw_text.splitlines(), delimiter=delimiter)
        for row in reader:
            speaker = str(row.get("speaker", "")).strip()
            value = str(row.get("value", "")).strip()
            if not value:
                continue
            role = "assistant" if speaker.lower() == "ellie" else "user"
            utterances.append({"role": role, "content": value})
        records.append(
            {
                "participant_id": pid,
                "phq8_score": labels_by_pid.get(pid),
                "messages": utterances,
            }
        )
    return records


def load_annomi(local_csv_path: str | Path) -> list[dict[str, Any]]:
    """Load locally obtained AnnoMI CSV (after verifying its license terms)."""
    csv_path = Path(local_csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"AnnoMI CSV not found at {csv_path}.")
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for row in csv.DictReader(fh):
            rows.append(dict(row))
    return rows


def print_gated_instructions() -> None:
    print("\n" + "=" * 72)
    print("GATED / LICENSE-REQUIRED DATASETS (OPTIONAL — MANUAL DUA REQUIRED)")
    print("Sam works end-to-end without these datasets.")
    print("=" * 72)
    for name, info in GATED_DATASETS.items():
        print(f"- {name} ({info['custodian']})")
        print(f"  Portal : {info['url']}")
        print(f"  Usage  : {info['instructions']}")
    print("Full license details recorded in data/LICENSES.md.\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download public mental-health datasets for Sam.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(PUBLIC_DATASETS.keys()),
        default=list(PUBLIC_DATASETS.keys()),
        help="Subset of public datasets to download.",
    )
    parser.add_argument("--output-dir", default=str(RAW_DIR), help="Directory for raw JSONL files.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap per dataset for fast tests.")
    parser.add_argument("--list-only", action="store_true", help="Print dataset info and exit without downloading.")
    args = parser.parse_args(argv)

    if args.list_only:
        print("Public datasets:")
        for k, v in PUBLIC_DATASETS.items():
            print(f"  - {k}: {v['hf_ids'][0]} | {v['license']} | {v['role']}")
        print_gated_instructions()
        return 0

    out_dir = Path(args.output_dir)
    for name in args.datasets:
        download_public_dataset(name, output_dir=out_dir, max_rows=args.max_rows)
    print_gated_instructions()
    return 0


if __name__ == "__main__":
    sys.exit(main())
