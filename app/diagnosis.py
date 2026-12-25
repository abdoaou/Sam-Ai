"""Deterministic clinical criteria coverage engine & Pydantic report schemas.

Important framing:
- `criteria_match_pct` represents DSM-5-TR / ICD-11-style criteria COVERAGE
  (met criteria / required criteria, capped at 100% and adjusted by gate/duration/
  impairment/exclusion rules), NOT the clinical probability of having a disorder.
- All outputs are provisional impressions for review by a licensed clinician.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.scales import ScaleScore, score_all_scales

DEFAULT_CRITERIA_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "dsm_criteria.json"

CriterionStatus = Literal["met", "not_met", "unknown"]
RiskLevel = Literal["low", "moderate", "high", "crisis"]

MEDICATION_ADVICE_PATTERNS = [
    re.compile(
        r"\b(start|take|try|increase|decrease|stop|switch|prescribe|ask\s+for)\b.{0,35}\b"
        r"(ssri|snri|zoloft|sertraline|prozac|fluoxetine|lexapro|escitalopram|xanax|"
        r"alprazolam|adderall|ritalin|wellbutrin|bupropion|lithium|lamictal|melatonin|"
        r"antidepressant|benzodiazepine|stimulant|dosage|mg)\b",
        re.IGNORECASE,
    ),
]


class EvidenceQuote(BaseModel):
    criterion_id: str
    quote: str = Field(..., min_length=1)


class ConditionAssessorInput(BaseModel):
    """Raw structured extraction produced by the sam-assessor LLM for one condition."""

    condition: str
    criteria_status: dict[str, CriterionStatus] = Field(default_factory=dict)
    evidence: list[EvidenceQuote] = Field(default_factory=list)
    duration_met: bool | None = None
    impairment_present: bool | None = None
    exclusions_flagged: list[str] = Field(default_factory=list)


class AssessorRawOutput(BaseModel):
    """Structured JSON produced by the assessor LLM before deterministic code scoring."""

    conditions: list[ConditionAssessorInput] = Field(default_factory=list)
    scale_answers: dict[str, dict[str, int] | list[int]] = Field(default_factory=dict)
    themes: list[str] = Field(default_factory=list)
    homework: list[str] = Field(default_factory=list)
    next_session_focus: list[str] = Field(default_factory=list)
    risk_level: RiskLevel = "low"
    summary: str = ""


class ScaleSummary(BaseModel):
    raw: int = Field(..., ge=0)
    pct_of_max: float = Field(..., ge=0.0, le=100.0)
    band: str


class ProvisionalImpression(BaseModel):
    """Single-condition entry matching the exact report schema."""

    condition: str
    criteria_met: int = Field(..., ge=0)
    criteria_required: int = Field(..., gt=0)
    criteria_match_pct: float = Field(..., ge=0.0, le=100.0)
    change_since_last: float | None = None
    evidence: list[str] = Field(default_factory=list)
    missing_info: list[str] = Field(default_factory=list)
    duration_met: bool = False
    impairment_present: bool = False
    exclusions_flagged: list[str] = Field(default_factory=list)
    criteria_status: dict[str, CriterionStatus] = Field(default_factory=dict)
    unverified_evidence_count: int = Field(default=0, ge=0)

    @field_validator("criteria_match_pct")
    @classmethod
    def _clamp_pct(cls, v: float) -> float:
        return round(max(0.0, min(100.0, float(v))), 1)


class SessionReport(BaseModel):
    """Canonical session report schema validated by Pydantic."""

    session: int = Field(..., ge=1)
    provisional_impressions: list[ProvisionalImpression] = Field(default_factory=list)
    scales: dict[str, ScaleSummary] = Field(default_factory=dict)
    themes: list[str] = Field(default_factory=list)
    homework: list[str] = Field(default_factory=list)
    next_session_focus: list[str] = Field(default_factory=list)
    risk_level: RiskLevel = "low"
    summary: str = ""
    disclaimer: str = (
        "Provisional research summary only (criteria coverage, not diagnostic probability). "
        "Confirm all impressions with a licensed clinician."
    )

    def to_compact_dict(self) -> dict[str, Any]:
        """Serialize strictly to the core report keys for UI/storage/export."""
        return {
            "session": self.session,
            "provisional_impressions": [
                {
                    "condition": imp.condition,
                    "criteria_met": imp.criteria_met,
                    "criteria_required": imp.criteria_required,
                    "criteria_match_pct": imp.criteria_match_pct,
                    "change_since_last": imp.change_since_last,
                    "evidence": imp.evidence,
                    "missing_info": imp.missing_info,
                    "duration_met": imp.duration_met,
                    "impairment_present": imp.impairment_present,
                    "exclusions_flagged": imp.exclusions_flagged,
                }
                for imp in self.provisional_impressions
            ],
            "scales": {k: v.model_dump() for k, v in self.scales.items()},
            "themes": self.themes,
            "homework": self.homework,
            "next_session_focus": self.next_session_focus,
            "risk_level": self.risk_level,
            "summary": self.summary,
        }


@lru_cache(maxsize=4)
def load_criteria_knowledge(path: str | Path = DEFAULT_CRITERIA_PATH) -> dict[str, Any]:
    """Load DSM/ICD-style criteria knowledge base from JSON."""
    resolved = Path(path)
    data = json.loads(resolved.read_text(encoding="utf-8"))
    return data["conditions"]


def list_condition_ids(path: str | Path = DEFAULT_CRITERIA_PATH) -> list[str]:
    return list(load_criteria_knowledge(path).keys())


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", text.lower())).strip()


def quote_in_transcript(quote: str, transcript_text: str) -> bool:
    """Check whether a quoted evidence span actually appears in the transcript."""
    norm_quote = _normalize_text(quote)
    if len(norm_quote) < 3:
        return False
    norm_transcript = _normalize_text(transcript_text)
    return norm_quote in norm_transcript


def sanitize_no_medication_advice(items: list[str]) -> list[str]:
    """Remove any homework/summary suggestions that give medication advice."""
    safe_items: list[str] = []
    for text in items:
        if any(p.search(text) for p in MEDICATION_ADVICE_PATTERNS):
            safe_items.append(
                "Discuss any questions about treatment or medication options directly with a licensed clinician or physician."
            )
        else:
            safe_items.append(text)
    return safe_items


def _resolve_condition_key(raw_key: str, kb: dict[str, Any]) -> str | None:
    if raw_key in kb:
        return raw_key
    upper = raw_key.strip().upper().replace(" ", "_").replace("-", "_")
    if upper in kb:
        return upper
    for cid, spec in kb.items():
        if spec["name"].lower() == raw_key.strip().lower():
            return cid
        if spec.get("short_name", "").lower() == raw_key.strip().lower():
            return cid
    return None


def compute_condition_impression(
    condition_id: str,
    assessment: ConditionAssessorInput | None,
    previous_pct: float | None = None,
    transcript_text: str | None = None,
    criteria_path: str | Path = DEFAULT_CRITERIA_PATH,
) -> ProvisionalImpression:
    """Deterministically compute criteria coverage percentage, rules, and session delta.

    Formula:
        base_pct = min(100.0, (criteria_met / required_count) * 100.0)
    Rules:
        - "unknown" and "not_met" are strictly treated as NOT met.
        - If `must_include_any_of` is specified and none of those criteria are met,
          coverage is capped at 50% and noted in `missing_info`.
        - If `duration_met` is False (not yet met or unknown) when criteria_met > 0,
          noted in `missing_info`; explicitly unmet duration caps coverage at 75%.
        - If `impairment_required` and `impairment_present` is False when criteria_met > 0,
          noted in `missing_info`; explicitly absent impairment caps coverage at 75%.
        - If `exclusions_flagged` is non-empty, coverage is capped at 50% and flagged.
        - `change_since_last` = round(current_pct - previous_pct, 1) if previous_pct is not None.
    """
    kb = load_criteria_knowledge(criteria_path)
    if condition_id not in kb:
        raise ValueError(f"Unknown condition '{condition_id}'.")
    spec = kb[condition_id]

    valid_criteria_ids = [c["id"] for c in spec["criteria"]]
    required_count = int(spec["required_count"])
    must_include_any: list[str] = list(spec.get("must_include_any_of", []))
    impairment_required = bool(spec.get("impairment_required", True))

    raw_status: dict[str, CriterionStatus] = {}
    if assessment is not None:
        raw_status = assessment.criteria_status

    # Normalize all criteria to met / not_met / unknown (default unknown)
    normalized_status: dict[str, CriterionStatus] = {}
    for cid in valid_criteria_ids:
        val = raw_status.get(cid, "unknown")
        normalized_status[cid] = val if val in ("met", "not_met", "unknown") else "unknown"

    met_ids = [cid for cid, st in normalized_status.items() if st == "met"]
    unknown_ids = [cid for cid, st in normalized_status.items() if st == "unknown"]
    criteria_met = len(met_ids)

    # Core coverage percentage formula (capped at 100.0)
    pct = min(100.0, (criteria_met / required_count) * 100.0)

    missing_info: list[str] = []
    if unknown_ids:
        missing_info.append(
            f"Unassessed criteria ({len(unknown_ids)}/{len(valid_criteria_ids)}): "
            + ", ".join(unknown_ids[:4])
            + ("..." if len(unknown_ids) > 4 else "")
        )

    # Gate rule: must_include_any_of
    if must_include_any and criteria_met > 0:
        if not any(cid in met_ids for cid in must_include_any):
            pct = min(pct, 50.0)
            missing_info.append(
                f"Core gate criterion not endorsed (requires at least one of: {', '.join(must_include_any)})"
            )

    # Duration rule
    duration_raw = assessment.duration_met if assessment is not None else None
    duration_met = bool(duration_raw) if duration_raw is not None else False
    if criteria_met > 0:
        if duration_raw is None:
            missing_info.append(f"Duration not yet clarified ({spec['duration']['description']})")
        elif duration_raw is False:
            pct = min(pct, 75.0)
            missing_info.append(f"Minimum duration threshold not met ({spec['duration']['description']})")

    # Impairment rule
    impairment_raw = assessment.impairment_present if assessment is not None else None
    impairment_present = bool(impairment_raw) if impairment_raw is not None else False
    if impairment_required and criteria_met > 0:
        if impairment_raw is None:
            missing_info.append("Functional impact / distress not yet clarified")
        elif impairment_raw is False:
            pct = min(pct, 75.0)
            missing_info.append("Clinically significant functional impairment not reported")

    # Exclusions rule
    exclusions_flagged = list(assessment.exclusions_flagged) if assessment is not None else []
    if exclusions_flagged and criteria_met > 0:
        pct = min(pct, 50.0)
        missing_info.append(
            "Potential exclusion(s) flagged for clinician review: " + "; ".join(exclusions_flagged)
        )

    pct = round(pct, 1)
    change_since_last = round(pct - float(previous_pct), 1) if previous_pct is not None else None

    # Evidence verification against transcript
    verified_evidence: list[str] = []
    unverified_count = 0
    if assessment is not None:
        for ev in assessment.evidence:
            if ev.criterion_id not in normalized_status or normalized_status[ev.criterion_id] != "met":
                continue
            if transcript_text is not None and not quote_in_transcript(ev.quote, transcript_text):
                unverified_count += 1
                continue
            verified_evidence.append(f"[{ev.criterion_id}] \"{ev.quote}\"")

    return ProvisionalImpression(
        condition=condition_id,
        criteria_met=criteria_met,
        criteria_required=required_count,
        criteria_match_pct=pct,
        change_since_last=change_since_last,
        evidence=verified_evidence,
        missing_info=missing_info,
        duration_met=duration_met,
        impairment_present=impairment_present,
        exclusions_flagged=exclusions_flagged,
        criteria_status=normalized_status,
        unverified_evidence_count=unverified_count,
    )


def compute_session_report(
    session_number: int,
    assessor_output: AssessorRawOutput,
    previous_report: SessionReport | dict[str, Any] | None = None,
    explicit_scale_answers: dict[str, dict[str, int] | list[int]] | None = None,
    transcript_text: str | None = None,
    override_risk_level: RiskLevel | None = None,
    criteria_path: str | Path = DEFAULT_CRITERIA_PATH,
) -> SessionReport:
    """Build a fully validated SessionReport using deterministic code calculations."""
    kb = load_criteria_knowledge(criteria_path)

    # Index previous percentages by condition
    prev_pct_map: dict[str, float] = {}
    if previous_report is not None:
        prev_impressions = (
            previous_report.provisional_impressions
            if isinstance(previous_report, SessionReport)
            else previous_report.get("provisional_impressions", [])
        )
        for item in prev_impressions:
            cond = item.condition if isinstance(item, ProvisionalImpression) else item["condition"]
            pct = (
                item.criteria_match_pct
                if isinstance(item, ProvisionalImpression)
                else float(item["criteria_match_pct"])
            )
            resolved = _resolve_condition_key(cond, kb) or cond
            prev_pct_map[resolved] = pct

    # Index assessor input by canonical condition ID
    input_map: dict[str, ConditionAssessorInput] = {}
    for cond_in in assessor_output.conditions:
        resolved = _resolve_condition_key(cond_in.condition, kb)
        if resolved is not None:
            input_map[resolved] = cond_in

    impressions: list[ProvisionalImpression] = []
    for cid in kb:
        imp = compute_condition_impression(
            condition_id=cid,
            assessment=input_map.get(cid),
            previous_pct=prev_pct_map.get(cid),
            transcript_text=transcript_text,
            criteria_path=criteria_path,
        )
        impressions.append(imp)

    # Sort impressions by criteria_match_pct descending (tie-break by criteria_met)
    impressions.sort(key=lambda x: (x.criteria_match_pct, x.criteria_met), reverse=True)

    # Merge explicit UI scale answers (preferred) with any model-extracted item answers
    merged_scale_answers: dict[str, dict[str, int] | list[int]] = {}
    for k, v in assessor_output.scale_answers.items():
        if v:
            merged_scale_answers[k] = v
    if explicit_scale_answers:
        for k, v in explicit_scale_answers.items():
            if v:
                merged_scale_answers[k] = v

    scored_scales: dict[str, ScaleScore] = score_all_scales(merged_scale_answers)
    report_scales = {
        name: ScaleSummary(raw=s.raw, pct_of_max=s.pct_of_max, band=s.band)
        for name, s in scored_scales.items()
    }

    # Risk escalation if safety_flag on PHQ-9 item 9 or mdd_9 met
    risk_order = {"low": 0, "moderate": 1, "high": 2, "crisis": 3}
    risk: RiskLevel = assessor_output.risk_level
    if any(s.safety_flag for s in scored_scales.values()):
        if risk_order[risk] < risk_order["high"]:
            risk = "high"
    mdd_imp = next((i for i in impressions if i.condition == "MDD"), None)
    if mdd_imp and mdd_imp.criteria_status.get("mdd_9") == "met":
        if risk_order[risk] < risk_order["high"]:
            risk = "high"
    if override_risk_level is not None and risk_order[override_risk_level] > risk_order[risk]:
        risk = override_risk_level

    safe_homework = sanitize_no_medication_advice(assessor_output.homework)
    safe_summary = sanitize_no_medication_advice([assessor_output.summary])[0] if assessor_output.summary else ""

    return SessionReport(
        session=session_number,
        provisional_impressions=impressions,
        scales=report_scales,
        themes=assessor_output.themes,
        homework=safe_homework,
        next_session_focus=assessor_output.next_session_focus,
        risk_level=risk,
        summary=safe_summary,
    )


def extract_json_object(raw_text: str) -> str:
    """Extract the first balanced JSON object from raw LLM output (strips markdown fences)."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        raise ValueError("No JSON object found in model output.")
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return cleaned[start : idx + 1]
    raise ValueError("Unbalanced JSON braces in model output.")


def parse_and_validate_assessor_json(raw_text: str) -> AssessorRawOutput:
    """Parse and Pydantic-validate raw assessor LLM output."""
    json_str = extract_json_object(raw_text)
    payload = json.loads(json_str)
    return AssessorRawOutput.model_validate(payload)
