"""Deterministic clinical screening scale scoring (PHQ-9, GAD-7, PCL-5, ISI, ASRS).

All arithmetic and severity band assignments happen in deterministic Python code,
never delegated to the language model.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

DEFAULT_SCALES_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "scales.json"


class ScaleScore(BaseModel):
    """Report-ready deterministic score for a single screening scale."""

    raw: int = Field(..., ge=0)
    pct_of_max: float = Field(..., ge=0.0, le=100.0)
    band: str
    max_score: int = Field(..., gt=0)
    items_answered: int = Field(..., ge=0)
    total_items: int = Field(..., gt=0)
    clinical_cutoff_exceeded: bool = False
    safety_flag: bool = False
    positive_screen: bool | None = None


@lru_cache(maxsize=4)
def load_scales_knowledge(path: str | Path = DEFAULT_SCALES_PATH) -> dict[str, Any]:
    """Load scale definitions from knowledge/scales.json."""
    resolved = Path(path)
    data = json.loads(resolved.read_text(encoding="utf-8"))
    return data["scales"]


def list_available_scales(path: str | Path = DEFAULT_SCALES_PATH) -> list[str]:
    """Return canonical names of all configured screening scales."""
    return list(load_scales_knowledge(path).keys())


def _normalize_scale_name(scale_name: str, scales_kb: dict[str, Any]) -> str:
    """Resolve case-insensitive or hyphen-less scale identifiers (e.g. 'phq9' -> 'PHQ-9')."""
    if scale_name in scales_kb:
        return scale_name
    cleaned = scale_name.strip().upper().replace("_", "-")
    if cleaned in scales_kb:
        return cleaned
    compact = cleaned.replace("-", "")
    for key in scales_kb:
        if key.upper().replace("-", "") == compact:
            return key
    raise ValueError(f"Unknown scale '{scale_name}'. Available scales: {list(scales_kb.keys())}")


def _lookup_band(raw_score: int, severity_bands: list[dict[str, Any]]) -> str:
    for entry in severity_bands:
        if int(entry["min"]) <= raw_score <= int(entry["max"]):
            return str(entry["band"])
    return str(severity_bands[-1]["band"])


def score_scale(
    scale_name: str,
    item_answers: dict[str, int] | list[int],
    scales_path: str | Path = DEFAULT_SCALES_PATH,
) -> ScaleScore:
    """Deterministically score a clinical questionnaire from item answers.

    Args:
        scale_name: Scale name (e.g., "PHQ-9", "GAD-7", "PCL-5", "ISI", "ASRS").
        item_answers: Either a dict mapping item IDs (e.g. {"phq1": 2, ...}) or an
            ordered list of integer item scores matching the scale's items.
        scales_path: Path to knowledge/scales.json.

    Returns:
        ScaleScore with raw total, percentage of max, severity band, and flags.
    """
    scales_kb = load_scales_knowledge(scales_path)
    canonical = _normalize_scale_name(scale_name, scales_kb)
    spec = scales_kb[canonical]

    items: list[dict[str, Any]] = spec["items"]
    min_val = int(spec["min_item_score"])
    max_val = int(spec["max_item_score"])
    max_score = int(spec["max_score"])

    normalized_answers: dict[str, int] = {}
    if isinstance(item_answers, list):
        if len(item_answers) > len(items):
            raise ValueError(
                f"{canonical} expects at most {len(items)} item scores, got {len(item_answers)}."
            )
        for item_spec, val in zip(items, item_answers):
            if val is None:
                continue
            ival = int(val)
            if not (min_val <= ival <= max_val):
                raise ValueError(
                    f"{canonical} item '{item_spec['id']}' score {ival} out of range [{min_val}, {max_val}]."
                )
            normalized_answers[item_spec["id"]] = ival
    elif isinstance(item_answers, dict):
        valid_ids = {item["id"] for item in items}
        for key, val in item_answers.items():
            if val is None:
                continue
            k = str(key).strip().lower()
            if k not in valid_ids:
                raise ValueError(f"Unknown item ID '{key}' for scale {canonical}.")
            ival = int(val)
            if not (min_val <= ival <= max_val):
                raise ValueError(
                    f"{canonical} item '{k}' score {ival} out of range [{min_val}, {max_val}]."
                )
            normalized_answers[k] = ival
    else:
        raise TypeError("item_answers must be a dict[str, int] or list[int].")

    raw = sum(normalized_answers.values())
    pct_of_max = round(min(100.0, (raw / max_score) * 100.0), 1)
    band = _lookup_band(raw, spec["severity_bands"])
    cutoff = int(spec.get("clinical_cutoff", max_score + 1))

    safety_flag = any(
        item.get("safety_item", False) and normalized_answers.get(item["id"], 0) > 0
        for item in items
    )

    positive_screen: bool | None = None
    if "positive_item_cutoff" in spec:
        pos_count = sum(
            1
            for item in items
            if normalized_answers.get(item["id"], 0) >= int(item.get("positive_threshold", max_val))
        )
        positive_screen = pos_count >= int(spec["positive_item_cutoff"])

    return ScaleScore(
        raw=raw,
        pct_of_max=pct_of_max,
        band=band,
        max_score=max_score,
        items_answered=len(normalized_answers),
        total_items=len(items),
        clinical_cutoff_exceeded=raw >= cutoff,
        safety_flag=safety_flag,
        positive_screen=positive_screen,
    )


def score_all_scales(
    answers_by_scale: dict[str, dict[str, int] | list[int]],
    scales_path: str | Path = DEFAULT_SCALES_PATH,
) -> dict[str, ScaleScore]:
    """Score multiple scales and return a dict keyed by canonical scale name."""
    scales_kb = load_scales_knowledge(scales_path)
    results: dict[str, ScaleScore] = {}
    for scale_name, answers in answers_by_scale.items():
        if not answers:
            continue
        canonical = _normalize_scale_name(scale_name, scales_kb)
        results[canonical] = score_scale(canonical, answers, scales_path=scales_path)
    return results


def to_report_scales_dict(scored: dict[str, ScaleScore]) -> dict[str, dict[str, Any]]:
    """Format ScaleScore objects into the compact report schema {name: {raw, pct_of_max, band}}."""
    return {
        name: {
            "raw": score.raw,
            "pct_of_max": score.pct_of_max,
            "band": score.band,
        }
        for name, score in scored.items()
    }
