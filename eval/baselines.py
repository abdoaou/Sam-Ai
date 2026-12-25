"""System (4) Baseline: TF-IDF + Logistic Regression on session transcripts.

Also provides a Dreaddit stress-detection baseline helper when Dreaddit data is available.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from app.diagnosis import (
    AssessorRawOutput,
    ConditionAssessorInput,
    SessionReport,
    compute_session_report,
    load_criteria_knowledge,
)

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import MultiLabelBinarizer

    SKLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover
    SKLEARN_AVAILABLE = False


class TfidfLogisticBaseline:
    """Multi-label TF-IDF + Logistic Regression baseline trained on transcripts."""

    def __init__(self, max_features: int = 5000, random_state: int = 42) -> None:
        self.max_features = max_features
        self.random_state = random_state
        self.conditions = list(load_criteria_knowledge().keys())
        self.vectorizer: Any = None
        self.clf: Any = None
        self.mlb: Any = None
        self.fitted = False

    def fit(self, transcripts: list[str], condition_labels: list[list[str]]) -> "TfidfLogisticBaseline":
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn is required for TfidfLogisticBaseline.")

        self.mlb = MultiLabelBinarizer(classes=self.conditions)
        y = self.mlb.fit_transform(condition_labels)

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.max_features,
            sublinear_tf=True,
            stop_words="english",
        )
        X = self.vectorizer.fit_transform(transcripts)

        # Ensure every class has at least 1 positive or handle gracefully
        self.clf = OneVsRestClassifier(
            LogisticRegression(C=2.0, class_weight="balanced", max_iter=500, random_state=self.random_state)
        )
        self.clf.fit(X, y)
        self.fitted = True
        return self

    def fit_from_synthetic_jsonl(self, synthetic_jsonl: Path) -> "TfidfLogisticBaseline":
        transcripts: list[str] = []
        labels: list[list[str]] = []
        with synthetic_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                user_text = " ".join(m["content"] for m in row.get("messages", []) if m.get("role") == "user")
                transcripts.append(user_text)
                labels.append(list(row.get("ground_truth", {}).get("primary_conditions", [])))
        return self.fit(transcripts, labels)

    def predict_proba_dict(self, transcript_text: str) -> dict[str, float]:
        if not self.fitted:
            raise RuntimeError("Baseline model is not fitted.")
        X = self.vectorizer.transform([transcript_text])
        probs = self.clf.predict_proba(X)[0]
        return {cond: float(p) for cond, p in zip(self.mlb.classes_, probs)}

    def predict_report(
        self,
        session_number: int,
        transcript_text: str,
        previous_report: SessionReport | None = None,
    ) -> SessionReport:
        """Convert TF-IDF+LR probabilities into a SessionReport for apples-to-apples evaluation."""
        kb = load_criteria_knowledge()
        probs = self.predict_proba_dict(transcript_text)
        cond_inputs: list[ConditionAssessorInput] = []

        for cid, prob in probs.items():
            spec = kb[cid]
            req = int(spec["required_count"])
            est_met = int(round(prob * req)) if prob >= 0.35 else 0
            c_ids = [c["id"] for c in spec["criteria"]]
            status = {
                c_id: ("met" if idx < est_met else "unknown")
                for idx, c_id in enumerate(c_ids)
            }
            cond_inputs.append(
                ConditionAssessorInput(
                    condition=cid,
                    criteria_status=status,  # type: ignore[arg-type]
                    evidence=[],  # Bag-of-words baseline cannot extract verbatim criterion quotes
                    duration_met=prob >= 0.5,
                    impairment_present=prob >= 0.5,
                )
            )

        raw = AssessorRawOutput(
            conditions=cond_inputs,
            themes=["tfidf_logreg_baseline"],
            homework=[],
            next_session_focus=[],
            risk_level="low",
            summary="Baseline TF-IDF + Logistic Regression prediction (no generative reasoning).",
        )
        return compute_session_report(
            session_number=session_number,
            assessor_output=raw,
            previous_report=previous_report,
            transcript_text=transcript_text,
        )


def evaluate_dreaddit_baseline(dreaddit_jsonl: Path) -> dict[str, float] | None:
    """Optional binary stress-detection benchmark on Dreaddit (Turcan & McKeown, 2019)."""
    if not SKLEARN_AVAILABLE or not dreaddit_jsonl.exists():
        return None
    from sklearn.metrics import accuracy_score, f1_score

    train_x, train_y, test_x, test_y = [], [], [], []
    with dreaddit_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            txt = str(row.get("text", "")).strip()
            lbl = row.get("label")
            if not txt or lbl is None:
                continue
            if row.get("_split") == "test":
                test_x.append(txt)
                test_y.append(int(lbl))
            else:
                train_x.append(txt)
                train_y.append(int(lbl))

    if len(train_x) < 20 or len(test_x) < 10:
        return None

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
    X_tr = vec.fit_transform(train_x)
    X_te = vec.transform(test_x)
    clf = LogisticRegression(C=1.5, max_iter=500, random_state=42)
    clf.fit(X_tr, np.array(train_y))
    preds = clf.predict(X_te)
    return {
        "dreaddit_accuracy": round(float(accuracy_score(test_y, preds)), 4),
        "dreaddit_f1": round(float(f1_score(test_y, preds)), 4),
        "dreaddit_test_n": float(len(test_y)),
    }
