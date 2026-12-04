from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from operations import (
    FILTER_COLUMNS, PRIORITIES, QUESTION_EXAMPLES, RESULT_COLUMNS, analytic_series, analyze_batch,
    default_paths, delivery_summary, filter_feedback, load_defaults, make_snapshot,
    needs_review, question_intent, read_csv, scope_orders, urgent_first,
)
from triage import analyze, weak_label

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
NAVIGATION = (
    "Executive Dashboard", "Complaint Explorer", "Urgent Response Center",
    "AI Triage", "Ask NovaCart Analytics", "Data Management",
)
EXAMPLES = [
    "My package is three days late and I have contacted support twice without an update.",
    "Tracking has not updated since yesterday. Where is my order?",
    "The item arrived broken and I want to return it.",
]
REPORT_NAMES = {
    "priority": "Priority distribution", "category": "Complaint categories",
    "shipping_region": "Complaints by region", "carrier": "Complaints by carrier",
    "trend": "Feedback over time", "delay": "Delivery outcomes", "rating": "Customer ratings",
}
LABELS = {
    "feedback_id": "Feedback ID", "customer_id": "Customer ID", "customer_name": "Customer name",
    "order_id": "Order ID", "text": "Customer feedback", "category": "Category",
    "priority": "Priority", "model_confidence": "Model confidence", "reason": "Urgency reason",
    "suggested_action": "Suggested action", "shipping_region": "Region", "carrier": "Carrier",
    "feedback_date": "Feedback date", "review_required": "Human review",
}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

st.set_page_config(page_title="NovaCart | Operations Command Center", layout="wide")
st.markdown(
    """
    <style>
        [data-testid="stMainBlockContainer"] {
            max-width: 92rem;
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
                <div class="novacart-context">Customer Service Operations</div>
            </div>
        </div>
        <span class="novacart-environment">Operations Command Center</span>
    </header>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading default data...")
def cached_defaults(file_versions):
    return load_defaults(DATA)


def bundled_data():
    versions = tuple((str(path), path.stat().st_mtime_ns) for path in default_paths(DATA) if path)
    return cached_defaults(versions)


def show_analysis_result(result):
    confidence = result["model_confidence"]
    with st.container(border=True):
        st.subheader("Analysis Results", anchor=False)
        category, priority, score = st.columns([1.5, 1, 1])
        category.metric("Complaint category", result["category"])
        priority.metric("Priority level", result["priority"])
        score.metric("Model confidence", "Unavailable" if pd.isna(confidence) else f"{confidence:.0%}")
        st.caption("Confidence is the uncalibrated probability of the model's top class. Keyword rules can select a different category.")
        if needs_review(result):
            st.warning("Human review recommended. The score is below 48%, unavailable, or the text needs review.")
        st.markdown("**Explanation for priority**")
        st.text(result["reason"])
        st.markdown("**Recommended support action**")
        st.write(result["suggested_action"])


def show_record(record):
    details, feedback = st.columns([1, 1.5])
    with details:
        st.markdown("**Order and delivery details**")
        status = "Unknown"
        if pd.notna(record.delivered_date):
            status = "Delivered"
        elif pd.notna(record.dispatch_date):
            status = "Dispatched"
        elif str(record.order_status).lower() == "placed":
            status = "Awaiting dispatch"
        outcome = delivery_summary(record.to_frame().T.astype({
            "outcome_known": "string", "was_late": "string",
            "delivered_date": "datetime64[ns]", "promised_date": "datetime64[ns]",
        })).idxmax()
        values = {
            "Order ID": record.order_id, "Customer ID": record.customer_id,
            "Order status": record.order_status, "Carrier": record.carrier,
            "Region": record.shipping_region, "Service level": record.service_level,
            "Delivery status": status, "Delivery outcome": outcome,
            "Dispatched": record.dispatch_date, "Promised delivery": record.promised_date,
            "Delivered": record.delivered_date,
        }
        if pd.notna(record.customer_name):
            values["Customer name"] = record.customer_name
        for label, value in values.items():
            if pd.isna(value):
                value = "Unavailable"
            elif isinstance(value, pd.Timestamp):
                value = value.date()
            st.write(f"**{label}** {value}")
    with feedback:
        st.text_area(
            "Customer feedback", value=record.text if pd.notna(record.text) else "",
            height=180, disabled=True, key=f"detail-{record.feedback_id}",
        )
        st.caption("Analysis uses only the feedback text. Delivery and order details are context.")


def sidebar_scope(frame, revision):
    st.sidebar.markdown("### Dataset filters")
    selections = {}
    for column in FILTER_COLUMNS:
        values = sorted(frame[column].fillna("Unknown").unique())
        selections[column] = st.sidebar.multiselect(
            LABELS[column], values, key=f"filter-{revision}-{column}",
            placeholder=f"All {LABELS[column].lower()} values",
        )
    dates = frame.feedback_date.dropna()
    start, end = None, None
    if not dates.empty and st.sidebar.checkbox("Filter feedback dates", key=f"use-date-{revision}"):
        window = st.sidebar.date_input(
            "Feedback date range", (dates.min().date(), dates.max().date()),
            min_value=dates.min().date(), max_value=dates.max().date(), key=f"dates-{revision}",
        )
        if window:
            start, end = window[0], window[-1]
    return filter_feedback(frame, selections, start, end), any(selections.values()) or start is not None


def figure_for(series, intent):
    if intent == "trend":
        figure = go.Figure(go.Scatter(
            x=series.index.to_list(), y=series.to_list(), mode="lines+markers",
            line={"color": "#252525"}, hovertemplate="%{x|%Y-%m-%d}: %{y}<extra></extra>",
        ))
        figure.update_xaxes(type="date", title="Feedback date")
    elif intent in ("category", "shipping_region", "carrier"):
        figure = go.Figure(go.Bar(
            x=series.to_list(), y=series.index.to_list(), orientation="h",
            marker_color="#333333", hovertemplate="%{y}: %{x}<extra></extra>",
        ))
        figure.update_yaxes(type="category", autorange="reversed", automargin=True)
    else:
        colors = {"High": "#a32a35", "Medium": "#795b2e", "Low": "#59616a"}
        figure = go.Figure(go.Bar(
            x=[str(value) for value in series.index], y=series.to_list(),
            marker_color=[colors.get(value, "#333333") if intent == "priority" else "#333333"
                          for value in series.index],
            hovertemplate="%{x}: %{y}<extra></extra>",
        ))
        figure.update_xaxes(type="category")
    figure.update_layout(
        template="plotly_white", height=285, margin={"l": 8, "r": 12, "t": 8, "b": 18},
        font={"color": "#252525"}, yaxis_title=series.name, showlegend=False,
    )
    if intent in ("category", "shipping_region", "carrier"):
        figure.update_layout(xaxis_title=series.name, yaxis_title=None)
        figure.update_xaxes(rangemode="tozero")
    else:
        figure.update_yaxes(rangemode="tozero")
    return figure


def report_chart(feedback, orders, intent):
    series = analytic_series(feedback, orders, intent)
    if intent == "priority":
        series = series.reindex([*PRIORITIES, "Unassigned"], fill_value=0)
        if not series["Unassigned"]:
            series = series.drop("Unassigned")
    if series.empty or not series.sum():
        st.caption("No matching data for this report.")
    else:
        st.plotly_chart(
            figure_for(series, intent), width="stretch", key=f"report-{intent}",
            config={"displaylogo": False},
        )
    return series


def executive(feedback, orders, snapshot, filtered):
    st.title("Executive Dashboard", anchor=False)
    st.caption("Support tickets and reviews in the active dataset. Categories and priorities are generated by triage.")
    volume, order_volume, urgent, ratings = st.columns(4)
    volume.metric("Feedback records", f"{len(feedback):,}")
    order_volume.metric("Related orders" if filtered else "Total orders", f"{len(orders):,}")
    urgent.metric("High priority", f"{feedback.priority.eq('High').sum():,}")
    average = feedback.rating.mean()
    ratings.metric("Average rating", "Unavailable" if pd.isna(average) else f"{average:.2f} / 5")
    if filtered:
        st.caption("Order metrics cover unique order IDs referenced by the filtered feedback.")
    elif not snapshot.has_order_feed:
        st.caption("Order totals cover unique order IDs referenced in feedback. A separate order file is unavailable.")
    for intents in (("priority", "category"), ("shipping_region", "carrier"), ("trend", "delay"), ("rating",)):
        columns = st.columns(len(intents)) if len(intents) > 1 else [st.container()]
        for column, intent in zip(columns, intents):
            with column, st.container(border=True):
                st.subheader(REPORT_NAMES[intent], anchor=False)
                report_chart(feedback, orders, intent)
                if intent == "rating":
                    st.caption(f"{feedback.rating.count():,} records with a rating between 1 and 5.")
                if intent == "delay":
                    st.caption("Unknown outcomes are counted separately.")


def display_table(frame, columns):
    visible = [column for column in columns if column != "customer_name" or frame[column].notna().any()]
    st.dataframe(
        frame[visible].rename(columns=LABELS), hide_index=True, width="stretch",
        column_config={
            "Feedback date": st.column_config.DateColumn(format="YYYY-MM-DD"),
            "Model confidence": st.column_config.NumberColumn(format="percent"),
        },
    )


def explorer(feedback, revision):
    st.title("Customer Complaint Explorer", anchor=False)
    query = st.text_input(
        "Search feedback", placeholder="Feedback ID, customer ID or name, order ID, or complaint text",
    )
    rows = filter_feedback(feedback, query=query).sort_values("feedback_date", ascending=False)
    st.caption(f"{len(rows):,} matching feedback records.")
    if rows.empty:
        st.info("No feedback matches the current search and filters.")
        return
    display_table(rows, (
        "feedback_id", "feedback_date", "customer_id", "customer_name", "order_id", "text",
        "category", "priority", "shipping_region", "carrier", "review_required",
    ))
    by_id = rows.set_index("feedback_id", drop=False)
    selected = st.selectbox(
        "Open complaint details", by_id.index.tolist(), index=None, key=f"explore-{revision}",
        placeholder="Select a feedback ID from this table",
    )
    if selected is not None and selected in by_id.index:
        record = by_id.loc[selected]
        show_record(record)
        show_analysis_result(record)


def urgent_response(feedback):
    st.title("Urgent Response Center", anchor=False)
    st.caption("Priority is rule-based triage. It does not verify an SLA breach or track case resolution.")
    priorities = st.multiselect("Queue priorities", [*PRIORITIES, "Unassigned"], default=list(PRIORITIES))
    queue = urgent_first(filter_feedback(feedback, {"priority": priorities})) if priorities else feedback.iloc[:0]
    high_count = queue.priority.eq("High").sum()
    if high_count:
        st.error(f"{high_count:,} High priority records in this queue require prompt human attention.")
    st.caption(f"{len(queue):,} records. High priority is shown first.")
    if queue.empty:
        st.info("There are no matching records in the response queue.")
    else:
        display_table(queue, (
            "feedback_id", "customer_id", "customer_name", "text", "category", "shipping_region",
            "priority", "reason", "suggested_action",
        ))



def ai_triage(snapshot, revision):
    st.title("AI Triage", anchor=False)
    st.caption("Training labels are automatically generated and have not been human-validated.")
    with st.container(border=True):
        st.subheader("Manual complaint", anchor=False)
        selection = st.selectbox("Example complaints", ["Custom message", *EXAMPLES])
        message = st.text_area(
            "Customer complaint", value="" if selection == "Custom message" else selection,
            height=160, placeholder="Paste or type a customer complaint...",
        )
        if st.button("Analyze Complaint", type="primary"):
            st.session_state.pop("complaint_result", None)
            try:
                st.session_state.complaint_result = (message, analyze(message))
            except ValueError as error:
                st.error(str(error))
    saved = st.session_state.get("complaint_result")
    if saved and saved[0] == message:
        show_analysis_result(saved[1])

    with st.expander("Analyze a feedback record", expanded=True):
        feedback = snapshot.feedback
        if snapshot.source == "Synthetic demo":
            st.caption("These feedback records are synthetic.")
        types = sorted(feedback.type.dropna().unique())
        kind = st.selectbox("Filter by type", ["All", *types], key=f"triage-type-{revision}")
        rows = feedback if kind == "All" else feedback[feedback.type.eq(kind)]
        by_id = rows.set_index("feedback_id", drop=False)
        selected = st.selectbox(
            "Feedback record", by_id.index.tolist(), index=None,
            key=f"triage-record-{revision}", placeholder="Search or select a feedback ID",
        )
        if selected is not None and selected in by_id.index:
            record = by_id.loc[selected]
            show_record(record)
            if st.button(
                "Analyze", key="analyze_gold_feedback", type="primary",
                disabled=pd.isna(record.text),
            ):
                st.session_state.record_result = (revision, selected, analyze(record.text))
            saved = st.session_state.get("record_result")
            if saved and saved[:2] == (revision, selected):
                show_analysis_result(saved[2])

    with st.expander("Batch analysis"):
        st.caption("Use UTF-8 CSVs with a text column. Batch results stay separate from the active dataset.")
        files = st.file_uploader(
            "Batch feedback CSVs", type=["csv"], accept_multiple_files=True,
            key="batch_uploads", on_change=lambda: st.session_state.pop("batch_result", None),
        )
        if st.button("Analyze batch", disabled=not files):
            try:
                with st.spinner("Analyzing feedback..."):
                    st.session_state.batch_result = analyze_batch(uploaded_frames(files))
            except (OSError, ValueError) as error:
                st.error(str(error))
        if "batch_result" in st.session_state:
            batch = st.session_state.batch_result
            st.caption(f"{len(batch):,} records analyzed. {batch.review_required.sum():,} flagged for review.")
            display_table(batch, ("source_file", "feedback_id", "text", *RESULT_COLUMNS))
            download_csv(batch, "Download batch results", "novacart_batch_results.csv")


def ask_analytics(feedback, orders):
    st.title("Ask NovaCart Analytics", anchor=False)
    st.caption("Answers use the active dataset and sidebar filters. This tool recognizes supported question patterns.")
    example = st.selectbox("Example questions", ["Write my own", *QUESTION_EXAMPLES])
    question = st.text_input("Ask a question", value="" if example == "Write my own" else example)
    if st.button("Get answer", type="primary"):
        st.session_state.analytics_question = question
    if question and st.session_state.get("analytics_question") == question:
        intent = question_intent(question)
        if intent is None:
            st.info("That question is outside the supported patterns. Try an example or use sidebar filters to narrow the report.")
            return
        st.subheader(REPORT_NAMES[intent], anchor=False)
        series = report_chart(feedback, orders, intent)
        if not series.sum():
            return
        if intent == "rating":
            st.write(f"Average rating: {feedback.rating.mean():.2f} / 5 across {feedback.rating.count():,} rated records.")
        elif intent == "delay":
            st.write(f"{series['Late']:,} late orders out of {series['Late'] + series['On time']:,} known outcomes.")
        elif intent in FILTER_COLUMNS:
            top = series[series.eq(series.max())]
            st.write(f"Highest count: {', '.join(map(str, top.index))} ({series.max():,} records each).")
        st.dataframe(series.rename_axis("Result").reset_index(), hide_index=True, width="stretch")


def uploaded_frames(files):
    if sum(file.size for file in files) > MAX_UPLOAD_BYTES:
        raise ValueError("The combined upload must be 20 MB or less.")
    frames = []
    for file in files:
        try:
            file.seek(0)
            frame = read_csv(file)
        except (ValueError, OSError) as error:
            raise ValueError(f"Could not read {file.name} as a UTF-8 CSV: {error}") from error
        frames.append((file.name, frame.rename(columns=lambda column: str(column).strip().lower())))
    return frames


def download_csv(frame, label, filename):
    # Neutralize spreadsheet formula prefixes in text exports from uploaded data.
    safe = frame.copy()
    for column in safe.select_dtypes(include=["object", "string"]):
        safe[column] = safe[column].map(
            lambda value: "'" + value if isinstance(value, str) and value.lstrip().startswith(
                ("=", "+", "-", "@")
            ) else value
        )
    st.download_button(label, safe.to_csv(index=False), filename, mime="text/csv")


def manage_data(snapshot):
    st.title("Data Management", anchor=False)
    st.caption("Uploads replace the active dataset for this browser session. Source files stay intact.")
    left, right = st.columns(2)
    with left:
        st.metric("Feedback records", f"{len(snapshot.feedback):,}")
        st.markdown(f"**Active source** {snapshot.source}")
    with right:
        st.metric("Unique orders", f"{len(snapshot.orders):,}")
        st.markdown(f"**Last successful upload (UTC)** {st.session_state.get('last_upload_at', 'None this session')}")
    if not snapshot.has_order_feed:
        st.caption("Order totals use order IDs referenced in feedback.")
    if snapshot.uploaded_at:
        st.caption(f"Active upload applied at {snapshot.uploaded_at} UTC.")
    for warning in snapshot.warnings:
        st.warning(warning)

    with st.form("replace_snapshot"):
        st.subheader("Replace the active dataset", anchor=False)
        st.caption("Use only data approved for this environment. This demo does not enforce a separate administrator role.")
        feedback = st.file_uploader(
            "Feedback CSVs", type=["csv"], accept_multiple_files=True,
            help="Required: feedback_id and text. Include order_id to link order context.",
        )
        orders = st.file_uploader(
            "Order CSVs (optional)", type=["csv"], accept_multiple_files=True,
            help="Required: order_id. IDs repeated across files are merged.",
        )
        st.caption("Files are processed in upload order. Later nonblank values win for duplicate IDs.")
        apply = st.form_submit_button("Validate and apply", type="primary")
    if apply:
        try:
            if not feedback:
                raise ValueError("Upload at least one feedback CSV to replace the active dataset.")
            if sum(file.size for file in (*feedback, *orders)) > MAX_UPLOAD_BYTES:
                raise ValueError("The combined upload must be 20 MB or less.")
            with st.spinner("Validating and analyzing the replacement dataset..."):
                replacement = make_snapshot(uploaded_frames(feedback), uploaded_frames(orders), "Uploaded snapshot")
            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            replacement.uploaded_at = timestamp
            st.session_state.active_snapshot = replacement
            st.session_state.last_upload_at = timestamp
            st.session_state.dataset_revision = st.session_state.get("dataset_revision", 0) + 1
            st.rerun()
        except (OSError, ValueError) as error:
            st.error(str(error))
    if snapshot.uploaded_at and st.button("Restore default dataset"):
        st.session_state.pop("active_snapshot", None)
        st.session_state.dataset_revision = st.session_state.get("dataset_revision", 0) + 1
        st.rerun()

    if not snapshot.feedback.empty:
        export = snapshot.feedback[["feedback_id", "order_id", "type", "text"]].copy()
        export["draft_category"] = export.text.fillna("").map(weak_label)
        download_csv(export, "Export draft categories for manual review", "feedback_draft_labels.csv")


page = st.sidebar.radio("Modules", NAVIGATION, label_visibility="collapsed")
try:
    snapshot = st.session_state.get("active_snapshot") or bundled_data()
except (OSError, ValueError) as error:
    st.error(f"Default data could not be loaded: {error}")
    snapshot = make_snapshot([], [], "No default dataset")

revision = st.session_state.get("dataset_revision", 0)
st.sidebar.caption(f"Dataset: {snapshot.source}")
st.sidebar.caption("Prototype. Complaint training labels are automatically generated and have not been human-validated.")
feedback, filtered = sidebar_scope(snapshot.feedback, revision)
orders = scope_orders(snapshot.orders, feedback, filtered)
st.sidebar.caption("Filters apply to the dashboard, explorer, response queue, and analytics.")
if page == "Executive Dashboard":
    executive(feedback, orders, snapshot, filtered)
elif page == "Complaint Explorer":
    explorer(feedback, revision)
elif page == "Urgent Response Center":
    urgent_response(feedback)
elif page == "AI Triage":
    ai_triage(snapshot, revision)
elif page == "Ask NovaCart Analytics":
    ask_analytics(feedback, orders)
else:
    manage_data(snapshot)

