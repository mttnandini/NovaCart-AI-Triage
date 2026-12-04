"""Load, validate, and summarize NovaCart operations snapshots."""

from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd

from triage import analyze

PRIORITIES = ("High", "Medium", "Low")
REVIEW_THRESHOLD = 0.48
ORDER_CONTEXT = (
    "customer_id", "customer_name", "order_status", "carrier", "service_level",
    "shipping_region", "order_date", "dispatch_date", "promised_date", "delivered_date",
    "was_late", "outcome_known", "days_late",
)
FEEDBACK_COLUMNS = ("feedback_id", "order_id", "text", "type", "feedback_date", "rating", *ORDER_CONTEXT)
ORDER_COLUMNS = ("order_id", *ORDER_CONTEXT)
RESULT_COLUMNS = ("category", "priority", "reason", "suggested_action", "model_confidence", "review_required")
FILTER_COLUMNS = ("category", "priority", "shipping_region", "carrier")
QUESTION_EXAMPLES = {
    "Which complaint categories are most common?": "category",
    "Which regions have the most complaints?": "shipping_region",
    "Which carriers have the most complaints?": "carrier",
    "What is the priority distribution?": "priority",
    "What is the average customer rating?": "rating",
    "How many orders were delayed?": "delay",
    "How have complaints changed over time?": "trend",
}


@dataclass
class Snapshot:
    feedback: pd.DataFrame
    orders: pd.DataFrame
    source: str
    warnings: tuple[str, ...]
    has_order_feed: bool
    uploaded_at: str | None = None


def read_csv(file):
    return pd.read_csv(file, dtype="string", encoding="utf-8-sig", keep_default_na=False)


def combine_files(files, columns, required, id_column, warnings):
    pieces = []
    for name, frame in files:
        frame = frame.rename(columns=lambda column: str(column).strip().lower())
        missing = set(required).difference(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing required columns: {', '.join(sorted(missing))}.")
        if frame.columns.duplicated().any():
            raise ValueError(f"{name} contains duplicate column names.")
        if "region" in frame and "shipping_region" not in frame:
            frame = frame.rename(columns={"region": "shipping_region"})
        frame = frame.reindex(columns=columns).astype("string")
        for column in columns:
            if column != "text":
                frame[column] = frame[column].str.strip()
            frame[column] = frame[column].mask(frame[column].str.strip().eq(""))
        missing_id = frame[id_column].isna()
        if missing_id.any():
            warnings.append(f"{name}: skipped {missing_id.sum():,} rows without {id_column}.")
        pieces.append(frame.loc[~missing_id])
    if not pieces:
        return pd.DataFrame(columns=columns, dtype="string")

    combined = pd.concat(pieces, ignore_index=True)
    if repeated := combined[id_column].duplicated().sum():
        warnings.append(f"Collapsed {repeated:,} duplicate {id_column} rows. Latest nonblank values take precedence.")
    # GroupBy.last takes the last non-null value per field, preserving useful
    # context when a later file contains a partial update for the same ID.
    return combined.groupby(id_column, sort=False, as_index=False).last().reindex(columns=columns)


def needs_review(result):
    confidence = result["model_confidence"]
    return result["category"] == "Needs Human Review" or pd.isna(confidence) or confidence < REVIEW_THRESHOLD


def predict_feedback(frame):
    # Deliberately pass only the original feedback text to the existing pipeline.
    predictions = {}
    for text in frame.text.dropna().unique():
        result = analyze(text)
        predictions[text] = {**result, "review_required": needs_review(result)}
    unavailable = {
        "category": "Unclassified", "priority": "Unassigned", "reason": "Feedback text is missing.",
        "suggested_action": "Request the original feedback for human review.",
        "model_confidence": None, "review_required": True,
    }
    results = [predictions.get(text, unavailable) for text in frame.text]
    return frame.assign(**pd.DataFrame(results, columns=RESULT_COLUMNS, index=frame.index))


def parse_dates(values):
    return pd.to_datetime(values, format="mixed", errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()


def make_snapshot(feedback_files, order_files, source, uploaded_at=None):
    warnings = []
    feedback = combine_files(feedback_files, FEEDBACK_COLUMNS, ("feedback_id", "text"), "feedback_id", warnings)
    if feedback_files and feedback.empty:
        raise ValueError("Provide at least one feedback row with a feedback ID.")
    explicit_orders = combine_files(order_files, ORDER_COLUMNS, ("order_id",), "order_id", warnings)
    if order_files and explicit_orders.empty:
        raise ValueError("Provide at least one order row with an order ID.")

    # Count each order once, including references from feedback that are absent
    # from the order file. Dedicated order rows override joined order context.
    referenced = feedback[list(ORDER_COLUMNS)].dropna(subset=["order_id"]).groupby(
        "order_id", sort=False, as_index=False
    ).last()
    explicit = explicit_orders.set_index("order_id")
    referenced = referenced.set_index("order_id")
    orders = explicit.combine_first(referenced).reset_index()[list(ORDER_COLUMNS)]
    for column in ORDER_CONTEXT:
        context = feedback.order_id.map(explicit[column]).astype("string")
        if column in {"customer_id", "customer_name"}:
            feedback[column] = feedback[column].fillna(context)
        else:
            feedback[column] = context.fillna(feedback[column])
    for column in ("feedback_date", "order_date", "dispatch_date", "promised_date", "delivered_date"):
        feedback[column] = parse_dates(feedback[column])
        if column in orders:
            orders[column] = parse_dates(orders[column])
    ratings = pd.to_numeric(feedback.rating, errors="coerce")
    feedback["rating"] = ratings.where(ratings.between(1, 5))
    if missing_text := feedback.text.isna().sum():
        warnings.append(f"{missing_text:,} feedback records have no complaint text and are unclassified.")
    return Snapshot(predict_feedback(feedback), orders, source, tuple(warnings), bool(order_files), uploaded_at)


def default_paths(data_dir):
    file = next((path for path in (
        data_dir / "feedback_with_orders.csv",
        data_dir / "feedback.csv",
        data_dir / "demo" / "feedback_with_orders.csv",
    ) if path.is_file()), None)
    orders = data_dir / "orders_analysis.csv"
    return file, orders if file and file.parent == data_dir and orders.is_file() else None


def load_defaults(data_dir):
    feedback, orders = default_paths(Path(data_dir))
    if feedback is None:
        return make_snapshot([], [], "No default dataset")
    source = "Synthetic demo" if feedback.parent.name == "demo" else (
        "Local Gold datasets" if feedback.name == "feedback_with_orders.csv" else "Local feedback"
    )
    return make_snapshot(
        [(feedback.name, read_csv(feedback))],
        [(orders.name, read_csv(orders))] if orders else [],
        source,
    )


def filter_feedback(frame, selections=None, start=None, end=None, query=""):
    mask = pd.Series(True, index=frame.index)
    for column, values in (selections or {}).items():
        if values:
            mask &= frame[column].fillna("Unknown").isin(values)
    if start is not None:
        mask &= frame.feedback_date.ge(pd.Timestamp(start))
    if end is not None:
        mask &= frame.feedback_date.le(pd.Timestamp(end))
    if query := query.strip():
        matches = pd.Series(False, index=frame.index)
        for column in ("feedback_id", "customer_id", "customer_name", "order_id", "text"):
            matches |= frame[column].str.contains(query, case=False, regex=False, na=False)
        mask &= matches
    return frame.loc[mask]


def scope_orders(orders, feedback, filtered):
    if not filtered:
        return orders
    return orders.loc[orders.order_id.isin(feedback.order_id.dropna())]


def urgent_first(frame):
    rank = frame.priority.map({value: index for index, value in enumerate(PRIORITIES)}).fillna(len(PRIORITIES))
    return frame.assign(_rank=rank).sort_values(
        ["_rank", "feedback_date", "feedback_id"], ascending=[True, False, True]
    ).drop(columns="_rank")


def frequency(frame, column):
    return frame[column].fillna("Unknown").value_counts().rename("Feedback records")


def delivery_summary(orders):
    known = orders.outcome_known.str.lower().isin(["1", "1.0", "true", "yes"])
    unknown = orders.outcome_known.notna() & ~known
    late = orders.was_late.str.lower().map({
        "1": 1, "1.0": 1, "true": 1, "yes": 1,
        "0": 0, "0.0": 0, "false": 0, "no": 0,
    })
    measured = (orders.delivered_date - orders.promised_date).dt.days
    late = late.astype("Float64").fillna(measured.gt(0).astype("Float64").where(measured.notna())).where(~unknown)
    return pd.Series({
        "Late": int(late.eq(1).sum()), "On time": int(late.eq(0).sum()),
        "Unknown": int(late.isna().sum()),
    }, name="Orders")


QUESTION_PATTERNS = {
    "category": r"(?:which|what) (?:complaint )?categor(?:y|ies) (?:are most common|has the most complaints|have the most complaints)|(?:show )?(?:complaints by category|category distribution|top (?:complaint )?categories)",
    "shipping_region": r"(?:which|what) regions? (?:has|have) the most complaints|(?:show )?complaints by (?:shipping )?region",
    "carrier": r"(?:which|what) carriers? (?:has|have) the most complaints|(?:show )?complaints by carrier",
    "priority": r"(?:what is the |show )?(?:priority|urgency) distribution|(?:show )?complaints by (?:priority|urgency)",
    "rating": r"(?:what is the |show )?(?:average (?:customer )?rating|(?:customer )?ratings|rating distribution)",
    "delay": r"how many orders (?:were delayed|were late|arrived late)|(?:show )?(?:delivery delays|late orders|delivery outcomes)",
    "trend": r"how have complaints changed over time|(?:show )?(?:complaint trends|complaints over time|complaints by date)",
}


def question_intent(question):
    normalized = " ".join(question.casefold().split()).rstrip("?.! ")
    return next((intent for intent, pattern in QUESTION_PATTERNS.items() if re.fullmatch(pattern, normalized)), None)


def analytic_series(feedback, orders, intent):
    if intent in FILTER_COLUMNS:
        return frequency(feedback, intent)
    if intent == "trend":
        return feedback.feedback_date.dropna().value_counts().sort_index().rename("Feedback records")
    if intent == "rating":
        return feedback.rating.dropna().value_counts().sort_index().rename("Rated feedback")
    if intent == "delay":
        return delivery_summary(orders)
    raise ValueError("Unsupported analytics intent.")

def analyze_batch(files):
    pieces = []
    for name, frame in files:
        if "text" not in frame:
            raise ValueError(f"{name} is missing required column: text.")
        if frame.columns.duplicated().any():
            raise ValueError(f"{name} contains duplicate column names.")
        pieces.append(frame.reindex(columns=["feedback_id", "text"]).assign(source_file=name))
    if not pieces or all(frame.empty for frame in pieces):
        raise ValueError("Upload at least one feedback row.")
    inputs = pd.concat(pieces, ignore_index=True).astype("string")
    if len(inputs) > 10000:
        raise ValueError("Batch analysis supports up to 10,000 rows at a time.")
    inputs["text"] = inputs.text.mask(inputs.text.str.strip().eq(""))
    replacement = pd.Series(range(1, len(inputs) + 1), dtype="string")
    ids = inputs.feedback_id.str.strip()
    inputs["feedback_id"] = ids.mask(ids.eq("")).fillna(replacement)
    return predict_feedback(inputs)
