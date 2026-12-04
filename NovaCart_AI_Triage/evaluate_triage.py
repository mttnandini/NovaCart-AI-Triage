"""Prepare blind human review samples and score completed annotations."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report

from triage import PRIORITY, analyze, load_model

ROOT = Path(__file__).resolve().parent
REVIEW_COLUMNS = ["feedback_id", "text", "reviewer_category", "reviewer_priority"]


def export_sample(path, size, seed):
    gold = pd.read_csv(ROOT / "data" / "feedback_with_orders.csv", dtype=str, keep_default_na=False)
    if not 1 <= size <= len(gold):
        raise ValueError(f"Sample size must be between 1 and {len(gold)}.")
    sample = gold[["feedback_id", "text"]].sample(n=size, random_state=seed)
    sample = sample.assign(reviewer_category="", reviewer_priority="")
    with path.open("x", encoding="utf-8", newline="") as output:
        sample.to_csv(output, index=False)
    print(f"Wrote {len(sample)} unlabeled records to {path}.")


def normalize_text(text):
    return " ".join(text.casefold().split())


def evaluate(path):
    reviewed = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_columns = set(REVIEW_COLUMNS) - set(reviewed.columns)
    if missing_columns:
        raise ValueError(f"Missing review columns: {', '.join(sorted(missing_columns))}.")
    if reviewed.empty or any(reviewed[column].str.strip().eq("").any() for column in REVIEW_COLUMNS):
        raise ValueError("Provide at least one reviewed record and complete every review field.")
    if not reviewed.feedback_id.is_unique:
        raise ValueError("Feedback IDs must be unique.")
    if not reviewed.reviewer_category.isin(PRIORITY).all():
        raise ValueError(f"Reviewer categories must be one of: {', '.join(PRIORITY)}.")
    if not reviewed.reviewer_priority.isin({"Low", "Medium", "High"}).all():
        raise ValueError("Reviewer priorities must be Low, Medium, or High.")
    model = load_model()
    if model is None:
        raise ValueError("Could not load the shipped model.joblib.")

    source = pd.read_csv(ROOT / "data" / "feedback.csv", dtype=str, keep_default_na=False)
    source_by_id = source.set_index("feedback_id").text
    source_text = set(source.text.map(normalize_text))
    matching_ids = reviewed.feedback_id.isin(source_by_id.index)
    expected_text = reviewed.loc[matching_ids, "feedback_id"].map(source_by_id)
    if not reviewed.loc[matching_ids, "text"].eq(expected_text).all():
        raise ValueError("Reviewed text differs from the source for a known feedback ID.")
    overlap = matching_ids | reviewed.text.map(normalize_text).isin(source_text)
    reviewed["model_category"] = model.predict(reviewed.text)
    reviewed["prediction"] = reviewed.text.map(analyze)

    for mask, name in (
        (overlap, "Source overlap (includes Gold records)"),
        (~overlap, "No exact ID or normalized text match in the source"),
    ):
        rows = reviewed.loc[mask]
        if rows.empty:
            continue
        print(f"\n{name}: {len(rows)} reviewed records")
        print("\nBaseline model category\n")
        print(classification_report(rows.reviewer_category, rows.model_category, zero_division=0))
        for field in ("category", "priority"):
            predicted = rows.prediction.map(lambda result: result[field])
            print(f"\nTriage {field}\n")
            print(classification_report(rows[f"reviewer_{field}"], predicted, zero_division=0))
        print(f"Needs Human Review: {sum(r['category'] == 'Needs Human Review' for r in rows.prediction)}")
    print("Confirm the review labels and dataset provenance before reporting these metrics.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Export an unlabeled Gold review sample.")
    export.add_argument("output", type=Path)
    export.add_argument("--size", type=int, default=100)
    export.add_argument("--seed", type=int, default=42)
    score = commands.add_parser("evaluate", help="Score a completed human review CSV.")
    score.add_argument("input", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "export":
            export_sample(args.output, args.size, args.seed)
        else:
            evaluate(args.input)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
