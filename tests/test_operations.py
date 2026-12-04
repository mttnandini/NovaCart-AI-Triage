"""Regression coverage for operations data and all six Streamlit modules."""

from datetime import date
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from operations import (
    QUESTION_EXAMPLES, analytic_series, analyze_batch, delivery_summary, filter_feedback,
    load_defaults, make_snapshot, question_intent, read_csv, scope_orders, urgent_first,
)
from triage import analyze

ROOT = Path(__file__).resolve().parents[1]


def sample_feedback():
    return pd.DataFrame({
        "feedback_id": ["001", "002", "003", "004"],
        "order_id": ["010", "010", "020", None],
        "customer_id": ["005", "005", "006", None],
        "customer_name": ["Demo Person", None, None, None],
        "text": ["My package is lost.", "Where is my order?", "Thanks for the help.", "  "],
        "feedback_date": ["2026-01-01", "2026-01-03", "2026-01-03", "invalid"],
        "shipping_region": ["West", "West", "East", None],
        "carrier": ["Parcel", "Parcel", "Freight", None],
        "rating": ["1", None, "5", "bad"],
    })


@pytest.fixture(scope="module")
def snapshot():
    orders = pd.DataFrame({
        "order_id": ["010", "020", "030"],
        "outcome_known": [1, 0, 1], "was_late": [1, 1, 0],
    })
    return make_snapshot([("feedback.csv", sample_feedback())], [("orders.csv", orders)], "Test")


def test_default_loader_and_synthetic_fallback(tmp_path):
    assert load_defaults(tmp_path).feedback.empty
    demo_dir = tmp_path / "demo"
    demo_dir.mkdir()
    copyfile(ROOT / "data" / "demo" / "feedback_with_orders.csv", demo_dir / "feedback_with_orders.csv")
    synthetic = load_defaults(tmp_path)
    assert synthetic.source == "Synthetic demo"
    assert len(synthetic.feedback) == 7
    assert len(synthetic.orders) == 7
    defaults = load_defaults(ROOT / "data")
    assert defaults.orders.order_id.is_unique
    if (ROOT / "data" / "orders_analysis.csv").is_file():
        assert defaults.has_order_feed
        assert defaults.orders.order_id.nunique() == 13618
    if (ROOT / "data" / "feedback_with_orders.csv").is_file():
        assert len(defaults.feedback) == 5263
    else:
        assert defaults.source == "Synthetic demo"
        assert len(defaults.feedback) == 7


def test_multifile_validation_and_deduplication():
    original = read_csv(BytesIO(b"feedback_id,order_id,text\n001,010,My package is lost.\n"))
    updated = pd.DataFrame({
        "feedback_id": ["001", ""], "order_id": ["010", "999"],
        "text": ["", "skip"], "rating": ["5", "1"],
    })
    orders = pd.DataFrame({"order_id": ["010", "020"], "shipping_region": ["North", "South"]})
    update_orders = pd.DataFrame({"order_id": ["010"], "carrier": ["Parcel"]})
    snapshot = make_snapshot(
        [("old.csv", original), ("new.csv", updated)],
        [("orders.csv", orders), ("delta.csv", update_orders)], "Test",
    )
    assert len(snapshot.orders) == 2
    assert len(snapshot.feedback) == 1
    feedback = snapshot.feedback.iloc[0]
    assert (feedback.feedback_id, feedback.shipping_region, feedback.carrier, feedback.rating) == ("001", "North", "Parcel", 5)
    assert feedback.text == "My package is lost."
    assert any("skipped 1" in warning for warning in snapshot.warnings)
    assert any("duplicate order_id" in warning for warning in snapshot.warnings)
    with pytest.raises(ValueError, match="missing required columns: text"):
        make_snapshot([("bad.csv", pd.DataFrame({"feedback_id": ["1"]}))], [], "Test")
    with pytest.raises(ValueError, match="missing required columns: order_id"):
        make_snapshot([("feedback.csv", original)], [("bad.csv", pd.DataFrame({"id": ["1"]}))], "Test")


def test_filter_search_date_and_order_scope(snapshot):
    feedback = snapshot.feedback
    assert filter_feedback(feedback, query="demo person").feedback_id.tolist() == ["001"]
    assert filter_feedback(feedback, query="005").feedback_id.tolist() == ["001", "002"]
    assert filter_feedback(feedback, query="010").feedback_id.tolist() == ["001", "002"]
    assert filter_feedback(feedback, query="package is LOST.").feedback_id.tolist() == ["001"]
    assert filter_feedback(feedback, query=".*").empty
    assert filter_feedback(feedback, query="004").feedback_id.tolist() == ["004"]
    filters = {"shipping_region": ["West"], "carrier": ["Parcel"], "priority": ["High"]}
    assert filter_feedback(feedback, filters, start=date(2026, 1, 3)).empty
    assert filter_feedback(feedback, filters, end=date(2026, 1, 1)).feedback_id.tolist() == ["001"]
    west = filter_feedback(feedback, {"shipping_region": ["West"]})
    assert scope_orders(snapshot.orders, west, True).order_id.tolist() == ["010"]
    assert len(scope_orders(snapshot.orders, west, False)) == 3


def test_aggregation_and_supported_questions(snapshot):
    feedback, orders = snapshot.feedback, snapshot.orders
    assert analytic_series(feedback, orders, "shipping_region").to_dict() == {"West": 2, "East": 1, "Unknown": 1}
    assert analytic_series(feedback, orders, "trend").sum() == 3
    assert analytic_series(feedback, orders, "rating").to_dict() == {1: 1, 5: 1}
    assert delivery_summary(orders).to_dict() == {"Late": 1, "On time": 1, "Unknown": 1}
    assert all(question_intent(question) == intent for question, intent in QUESTION_EXAMPLES.items())
    assert question_intent("Which carriers have the most complaints in West?") is None
    assert question_intent("Predict tomorrow's order delays") is None


def test_urgency_sorting_and_prediction_parity(snapshot):
    feedback = snapshot.feedback
    assert urgent_first(feedback).priority.iloc[0] == "High"
    assert urgent_first(feedback).priority.iloc[-1] == "Unassigned"
    for row in feedback.dropna(subset=["text"]).to_dict("records"):
        expected = analyze(row["text"])
        assert all(row[key] == expected[key] for key in (
            "category", "priority", "model_confidence", "reason", "suggested_action",
        ))
    revised = sample_feedback().assign(outcome_known=1, was_late=1, carrier="Other")
    changed = make_snapshot([("new.csv", revised)], [], "Test").feedback
    columns = ["category", "priority", "model_confidence", "suggested_action"]
    pd.testing.assert_frame_equal(feedback[columns], changed[columns])


def test_batch_prediction_and_missing_text():
    rows = pd.DataFrame({"text": ["Tracking has not updated", "  "], "feedback_id": ["005", ""]})
    results = analyze_batch([("batch.csv", rows)])
    assert results.feedback_id.tolist() == ["005", "2"]
    assert results.iloc[0].priority == analyze(rows.iloc[0].text)["priority"]
    assert results.iloc[0].model_confidence == analyze(rows.iloc[0].text)["model_confidence"]
    assert results.iloc[1].priority == "Unassigned"
    assert results.iloc[1].review_required
    with pytest.raises(ValueError, match="required column: text"):
        analyze_batch([("bad.csv", pd.DataFrame({"feedback_id": ["1"]}))])


def uploaded_csv(name, content):
    file = BytesIO(content)
    file.name, file.size = name, len(content)
    return file


def test_modules_filters_and_replacement_upload():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception
    assert app.title[0].value == "Executive Dashboard"
    assert len(app.get("plotly_chart")) >= 5

    app.sidebar.radio[0].set_value("Data Management").run()
    assert app.title[0].value == "Data Management"
    assert any("None this session" in item.value for item in app.markdown)
    feedback = uploaded_csv(
        "updated.csv",
        b"feedback_id,order_id,text,customer_id,shipping_region,feedback_date,rating\n"
        b"001,010,My package is lost.,005,West,2026-01-03,1\n"
        b"002,020,Tracking has not updated.,006,East,2026-01-04,5\n",
    )
    order = uploaded_csv("orders.csv", b"order_id,was_late,outcome_known\n010,1,1\n020,0,1\n030,0,1\n")

    def provide_upload(label, **kwargs):
        return [feedback] if label == "Feedback CSVs" else [order]

    with patch("streamlit.file_uploader", side_effect=provide_upload):
        app.button[0].click().run()
    assert not app.exception
    assert app.session_state["active_snapshot"].source == "Uploaded snapshot"
    assert any("Active upload applied at" in item.value for item in app.caption)

    app.sidebar.radio[0].set_value("Executive Dashboard").run()
    assert {m.label: m.value for m in app.metric}["Total orders"] == "3"
    app.sidebar.multiselect[2].set_value(["West"]).run()
    assert {m.label: m.value for m in app.metric}["Related orders"] == "1"
    assert {m.label: m.value for m in app.metric}["Feedback records"] == "1"

    app.sidebar.radio[0].set_value("Complaint Explorer").run()
    app.text_input[0].set_value("005").run()
    assert app.dataframe[0].value["Feedback ID"].tolist() == ["001"]
    app.selectbox[0].select("001").run()
    assert {m.label: m.value for m in app.metric}["Complaint category"] == "Missing Package"
    assert not app.exception

    app.sidebar.radio[0].set_value("Urgent Response Center").run()
    assert app.dataframe[0].value["Priority"].tolist() == ["High"]
    assert app.error and not app.exception

    app.sidebar.radio[0].set_value("Ask NovaCart Analytics").run()
    app.text_input[0].set_value("Which regions have the most complaints?").run()
    app.button[0].click().run()
    assert app.dataframe[0].value["Result"].tolist() == ["West"]
    app.text_input[0].set_value("Predict tomorrow").run()
    app.button[0].click().run()
    assert app.info and not app.exception

    app.sidebar.radio[0].set_value("AI Triage").run()
    batch = uploaded_csv("batch.csv", b"text\nMy package is lost.\nTracking has not updated.\n")
    with patch("streamlit.file_uploader", return_value=[batch]):
        app.run()
        next(button for button in app.button if button.label == "Analyze batch").click().run()
    assert app.dataframe[0].value["Category"].iloc[0] == "Missing Package"
    assert not app.exception

    app.sidebar.radio[0].set_value("Data Management").run()
    next(button for button in app.button if button.label == "Restore default dataset").click().run()
    assert "active_snapshot" not in app.session_state
    assert "last_upload_at" in app.session_state
    assert not app.exception


def test_dashboard_with_only_required_upload_columns():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
    app.session_state["active_snapshot"] = make_snapshot(
        [("minimal.csv", pd.DataFrame({"feedback_id": ["x"], "text": ["The package is lost."]}))],
        [], "Uploaded snapshot",
    )
    app.run()
    assert not app.exception
    assert {m.label: m.value for m in app.metric}["Average rating"] == "Unavailable"
    assert {m.label: m.value for m in app.metric}["Total orders"] == "0"
    assert len(app.get("plotly_chart")) == 4
