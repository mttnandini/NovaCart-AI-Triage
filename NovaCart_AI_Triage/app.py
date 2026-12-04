from pathlib import Path

import pandas as pd
import streamlit as st

from triage import analyze, weak_label


ROOT = Path(__file__).parent
EXAMPLES = [
    "My package is three days late and I have contacted support twice without an update.",
    "Tracking has not updated since yesterday. Where is my order?",
    "The item arrived broken and I want to return it.",
]
FEEDBACK_COLUMNS = ["feedback_id", "order_id", "type", "text", "draft_category"]

def show_analysis_result(result):
    confidence = result["model_confidence"]

    with st.container(border=True):
        st.subheader("Analysis Results", anchor=False)
        category, priority, score = st.columns([1.5, 1, 1])
        category.metric("Complaint category", result["category"])
        priority.metric("Priority level", result["priority"])
        score.metric("Model confidence", "Unavailable" if confidence is None else f"{confidence:.0%}")
        if confidence is not None:
            st.caption("Uncalibrated probability for the model's top class. Keyword rules can select a different category.")
        st.markdown("**Explanation for priority**")
        st.text(result["reason"])
        st.markdown("**Recommended support action**")
        st.write(result["suggested_action"])


st.set_page_config(page_title="NovaCart | AI Complaint Triage", layout="wide")
st.markdown(
    """
    <style>
        [data-testid="stMainBlockContainer"] {
            max-width: 76rem;
            padding-top: 3.5rem;
            padding-bottom: 3rem;
        }
        .novacart-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: .85rem 1.25rem;
            padding-bottom: 1.25rem;
            border-bottom: 1px solid #dedede;
            margin-bottom: .75rem;
        }
        .novacart-identity {
            display: flex;
            align-items: center;
            gap: .8rem;
        }
        .novacart-mark {
            display: grid;
            place-items: center;
            flex: 0 0 2.5rem;
            height: 2.5rem;
            background: #171717;
            color: #fff;
            font-size: 1.1rem;
            font-weight: 700;
        }
        .novacart-name {
            font-size: 1.125rem;
            font-weight: 700;
            line-height: 1.35;
        }
        .novacart-context, .novacart-environment {
            color: #525252;
            font-size: .8125rem;
        }
        .novacart-environment {
            padding: .35rem .65rem;
            border: 1px solid #dedede;
            border-radius: .25rem;
            background: #fafafa;
        }
        h1 { font-size: 2.125rem; letter-spacing: -.035em; }
        h2 { font-size: 1.25rem; letter-spacing: -.015em; }
        [data-testid="stTextArea"] textarea { background: #fff; }
        [data-testid="stTextArea"] [data-baseweb="textarea"] {
            border: 1px solid #bdbdbd;
        }
        [data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within {
            border-color: #171717;
        }
        [data-testid="stBaseButton-primary"] {
            background: #171717;
            border-color: #171717;
            color: #fff;
        }
        [data-testid="stBaseButton-primary"]:hover {
            background: #383838;
            border-color: #383838;
            color: #fff;
        }
        [data-testid="stMetric"] {
            background: #fafafa;
            border: 1px solid #e5e5e5;
            border-radius: .35rem;
            padding: .8rem .95rem;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.25rem;
            line-height: 1.35;
        }
        [data-testid="stMetricValue"] > div {
            white-space: normal;
            overflow-wrap: anywhere;
        }
        [data-testid="stAlert"] [role="alert"] {
            background: #f5f5f5;
            color: #171717;
            border: 1px solid #dedede;
        }
        @media (max-width: 640px) {
            [data-testid="stMainBlockContainer"] {
                padding: 3rem 1rem 2rem;
            }
            h1 { font-size: 1.75rem; }
            [data-testid="stHorizontalBlock"] {
                flex-direction: column;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                width: 100% !important;
                flex: 1 1 auto !important;
            }
        }
    </style>
    <header class="novacart-header">
        <div class="novacart-identity">
            <span class="novacart-mark" aria-hidden="true">N</span>
            <div>
                <div class="novacart-name">NovaCart</div>
                <div class="novacart-context">Customer Operations / Complaint Triage</div>
            </div>
        </div>
        <span class="novacart-environment">Prototype Environment</span>
    </header>
    """,
    unsafe_allow_html=True,
)

st.title("Complaint Analysis", anchor=False)

with st.container(border=True):
    selection = st.selectbox("Example complaints", ["Custom message", *EXAMPLES])
    message = st.text_area(
        "Customer complaint",
        value="" if selection == "Custom message" else selection,
        height=160,
        placeholder="Paste or type a customer complaint...",
    )
    if st.button("Analyze Complaint", type="primary"):
        st.session_state.pop("complaint_result", None)
        try:
            st.session_state.complaint_result = (message, analyze(message))
        except ValueError as error:
            st.error(str(error))

saved_result = st.session_state.get("complaint_result")
if saved_result is not None and saved_result[0] == message:
    show_analysis_result(saved_result[1])


st.divider()
st.subheader("Dataset and Model Information", anchor=False)
dataset, model = st.columns([1, 1])

gold_file = ROOT / "data" / "feedback_with_orders.csv"
feedback_file = ROOT / "data" / "feedback.csv"
demo_file = ROOT / "data" / "demo" / "feedback_with_orders.csv"
file = next((candidate for candidate in (gold_file, feedback_file, demo_file) if candidate.is_file()), demo_file)
is_demo = file == demo_file and file.is_file()
df = pd.read_csv(file) if file.exists() else pd.DataFrame()

with dataset:
    with st.container(border=True):
        st.markdown("**Dataset**")
        if is_demo:
            st.caption("Synthetic demo data. Feedback and order details are fictional.")
        elif file.is_file():
            st.caption(f"Customer support tickets and reviews from {file.name}.")
        if file.exists():
            records, tickets, reviews = st.columns(3)
            records.metric("Feedback records", f"{len(df):,}")
            tickets.metric("Support tickets", f"{(df.type == 'ticket').sum():,}")
            reviews.metric("Reviews", f"{(df.type == 'review').sum():,}")
        else:
            st.warning("Feedback data is unavailable. You can still analyze a complaint.")

with model:
    with st.container(border=True):
        st.markdown("**Model**")
        st.write("TF-IDF and logistic regression with keyword-assisted classification. Priority and support actions use prototype rules.")
        st.warning(
            "Complaint training labels and draft categories are automatically generated "
            "and have not been human-validated. The model has not been independently validated."
        )

if not df.empty:
    with st.expander("Explore customer feedback"):
        if is_demo:
            st.caption("Records in this explorer are synthetic.")
        st.caption("The chart and export use keyword-generated draft categories.")
        df["draft_category"] = df.text.fillna("").map(weak_label)
        chart, preview = st.columns([1, 1.5])

        with chart:
            draft_counts = df.draft_category.value_counts().rename_axis("Draft category")
            st.bar_chart(draft_counts.rename("Feedback records"), color="#525252")
        with preview:
            feedback_type = st.selectbox("Filter by type", ["All", "ticket", "review"])
            filtered = df if feedback_type == "All" else df[df.type == feedback_type]
            st.dataframe(filtered[FEEDBACK_COLUMNS].head(35), hide_index=True)

        if (file == gold_file or is_demo) and not filtered.empty:
            st.subheader("Analyze customer feedback", anchor=False)
            feedback_rows = filtered.set_index("feedback_id")
            feedback_id = st.selectbox(
                "Feedback record",
                feedback_rows.index,
                index=None,
                placeholder="Search or select a feedback ID",
            )
            if feedback_id is not None:
                record = feedback_rows.loc[feedback_id]
                complaint = record["text"]
                details, feedback = st.columns([1, 1.5])
                with details:
                    st.markdown("**Order and delivery details**")
                    if pd.notna(record["delivered_date"]):
                        delivery_status = "Delivered"
                    elif pd.notna(record["dispatch_date"]):
                        delivery_status = "Dispatched"
                    else:
                        delivery_status = "Awaiting dispatch"
                    outcome = "Unknown"
                    if record["outcome_known"] == 1 and pd.notna(record["was_late"]):
                        outcome = "Late" if record["was_late"] == 1 else "On time"
                    order_details = {
                        "Order ID": record["order_id"],
                        "Order status": record["order_status"].capitalize(),
                        "Carrier": record["carrier"],
                        "Service level": record["service_level"],
                        "Delivery status": delivery_status,
                        "Delivery outcome": outcome,
                        "Dispatched": record["dispatch_date"],
                        "Promised delivery": record["promised_date"],
                        "Delivered": record["delivered_date"],
                    }
                    for label, value in order_details.items():
                        display_value = value if pd.notna(value) else "Unavailable"
                        st.write(f"**{label}** {display_value}")
                with feedback:
                    st.text_area(
                        "Customer feedback",
                        value=complaint if pd.notna(complaint) else "",
                        height=180,
                        disabled=True,
                    )
                    st.caption("Analysis uses only the customer feedback text. Order and delivery details are shown for context.")
                    if st.button("Analyze", key="analyze_gold_feedback", type="primary"):
                        st.session_state.pop("gold_feedback_result", None)
                        try:
                            result = analyze(complaint if pd.notna(complaint) else "")
                            st.session_state.gold_feedback_result = (feedback_id, result)
                        except ValueError as error:
                            st.error(str(error))

                gold_result = st.session_state.get("gold_feedback_result")
                if gold_result is not None and gold_result[0] == feedback_id:
                    show_analysis_result(gold_result[1])

        st.download_button(
            "Export draft categories for manual review",
            data=df[FEEDBACK_COLUMNS].to_csv(index=False),
            file_name="feedback_draft_labels.csv",
            mime="text/csv",
        )

