"""Verify that the shipped baseline and Gold feedback can run end to end."""

from math import isclose, isfinite
from pathlib import Path

import pandas as pd

from triage import ACTIONS, PRIORITY, analyze, load_model

ROOT = Path(__file__).resolve().parent


def verify():
    model = load_model()
    if model is None:
        raise ValueError("Could not load the shipped model.joblib.")
    model_classes = set(model.classes_)
    if model_classes != PRIORITY.keys() - {"Missing Package"}:
        raise ValueError("Model classes differ from the shipped six-class baseline.")
    if analyze("My package is lost")["category"] != "Missing Package":
        raise ValueError("Missing Package must be available through the keyword rules.")

    source = pd.read_csv(ROOT / "data" / "feedback.csv")
    gold = pd.read_csv(ROOT / "data" / "feedback_with_orders.csv")
    for name, records in (("source", source), ("Gold", gold)):
        if (
            records.empty
            or records.feedback_id.isna().any()
            or not records.feedback_id.is_unique
            or records.text.fillna("").str.strip().eq("").any()
        ):
            raise ValueError(f"{name} must contain unique IDs and nonblank complaint text.")
    for column in ("text", "type", "order_id"):
        if not source.set_index("feedback_id")[column].sort_index().equals(
            gold.set_index("feedback_id")[column].sort_index()
        ):
            raise ValueError(f"Gold {column} differs from the source feedback.")

    probabilities = model.predict_proba(gold.text)
    for row, scores in zip(gold.itertuples(index=False), probabilities, strict=True):
        result = analyze(row.text)
        category = result["category"]
        confidence = result["model_confidence"]
        if (
            any(not isfinite(score) or not 0 <= score <= 1 for score in scores)
            or not isclose(sum(scores), 1)
            or confidence is None
            or not isclose(confidence, max(scores))
            or category not in {*PRIORITY, "Needs Human Review"}
            or result["priority"] not in {"Low", "Medium", "High"}
            or not result["reason"]
            or result["suggested_action"] != ACTIONS.get(
                category, "Send to a human support agent for review."
            )
        ):
            raise ValueError(f"Invalid baseline output for feedback ID {row.feedback_id}.")

    print(f"Verified the shipped model and text-only triage pipeline on {len(gold):,} Gold records.")
    print("This check measures pipeline integrity only.")


if __name__ == "__main__":
    verify()
