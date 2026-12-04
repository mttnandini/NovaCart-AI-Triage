from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from triage import analyze, urgency


ROOT = Path(__file__).resolve().parents[1]


def test_existing_priority_rules():
    assert urgency("My package is lost", "Missing Package")[0] == "High"
    assert urgency("Tracking has not updated", "Tracking / Updates")[0] == "Medium"
    assert urgency("Thanks for the help", "General Feedback")[0] == "Low"
    assert urgency("Following up again", "Refund / Return")[0] == "High"
    assert urgency("Please reply ASAP", "Billing / Promotion")[0] == "High"


def test_streamlit_manual_and_gold_analysis():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("AI Triage").run()
    app.button[0].click().run()
    assert app.error[0].value == "Please enter a customer message."
    app.text_area[0].set_value("My package is three days late.").run()
    app.button[0].click().run()
    assert not app.exception
    assert any(metric.label == "Priority level" and metric.value == "High" for metric in app.metric)
    app.text_area[0].set_value("").run()

    gold_file = ROOT / "data" / "feedback_with_orders.csv"
    if not gold_file.is_file():
        gold_file = ROOT / "data" / "demo" / "feedback_with_orders.csv"
        assert any("synthetic" in caption.value.lower() for caption in app.caption)
    gold = pd.read_csv(gold_file)
    for known in (1, 0):
        record = gold[gold.outcome_known == known].iloc[0]
        app.selectbox[2].select(record.feedback_id).run()
        assert not app.exception
        assert app.text_area[1].value == record.text
        assert app.text_area[1].disabled
        assert any(item.value == f"**Order ID** {record.order_id}" for item in app.markdown)
        if not known:
            assert any(item.value == "**Delivery outcome** Unknown" for item in app.markdown)
            assert all(metric.label != "Complaint category" for metric in app.metric)

        app.button(key="analyze_gold_feedback").click().run()
        assert not app.exception
        expected = analyze(record.text)
        metrics = {metric.label: metric.value for metric in app.metric}
        assert metrics["Complaint category"] == expected["category"]
        assert metrics["Priority level"] == expected["priority"]
        assert metrics["Model confidence"] == f'{expected["model_confidence"]:.0%}'
        assert any(item.value == expected["suggested_action"] for item in app.markdown)
