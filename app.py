
import hashlib
from io import BytesIO

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import requests

from api_client import (
    check_health,
    fetch_model_info,
    predict_single,
    predict_multiple,
    BASE_URL
)

from dashboard import (
    show_history,
    show_dashboard
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SpamGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS DESIGN
# ==========================================

st.html("""
<style>

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Hero Section */

.hero {
    background: linear-gradient(
        120deg,
        #142747,
        #111c30,
        #172554
    );
    border: 1px solid #334155;
    border-radius: 20px;
    padding: 32px;
    margin-bottom: 24px;
}

.hero-label {
    color: #60a5fa;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.hero h1 {
    color: #f1f5f9;
    font-size: clamp(28px, 4vw, 44px);
    font-weight: 800;
    margin: 0;
    padding: 0;
    line-height: 1.2;
}

.hero-description {
    color: #b5c5dc;
    font-size: 16px;
    line-height: 1.7;
    margin-top: 12px;
}

.hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 20px;
}

.hero-tag {
    padding: 7px 14px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
}

.tag-blue {
    background: #2563eb20;
    color: #60a5fa;
    border: 1px solid #2563eb50;
}

.tag-green {
    background: #22c55e20;
    color: #4ade80;
    border: 1px solid #22c55e50;
}

.tag-purple {
    background: #8b5cf620;
    color: #c4b5fd;
    border: 1px solid #8b5cf650;
}

/* Metric Cards */

[data-testid="stMetric"] {
    background: #111c30;
    border: 1px solid #263449;
    border-radius: 14px;
    padding: 16px;
}

/* Buttons */

.stButton button {
    border-radius: 10px;
    min-height: 44px;
    font-weight: 500;
    transition: all 0.2s ease;
}

.stButton button:hover {
    border-color: #60a5fa;
}

/* Download Buttons */

.stDownloadButton button {
    border-radius: 10px;
    min-height: 44px;
}

/* Text Area */

.stTextArea textarea {
    border-radius: 12px;
    font-size: 15px;
    line-height: 1.6;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #111c30;
}

[data-testid="stSidebar"] h1 {
    font-size: 25px;
}

/* Navigation */

[data-testid="stSidebar"] .stRadio label {
    padding: 5px 0;
}

/* Containers */

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
}

/* Footer */

.custom-footer {
    text-align: center;
    color: #94a3b8;
    padding: 15px;
    font-size: 13px;
    line-height: 1.8;
}

</style>
""")


# ==========================================
# 3. SAMPLE MESSAGES
# ==========================================

SPAM_EXAMPLE = (
    "Congratulations! You have won a free "
    "cash prize. Claim your reward now!"
)

HAM_EXAMPLE = (
    "Hey, are you coming to college tomorrow?"
)

SAMPLE_CSV = pd.DataFrame({
    "message": [
        SPAM_EXAMPLE,
        HAM_EXAMPLE,
        "Please send me the Python notes.",
        "Claim your exclusive free holiday.",
        "Your meeting is scheduled for tomorrow.",
        "Congratulations! You won a free gift.",
        "Can you call me after class?",
        "You have been selected for a cash reward."
    ]
}).to_csv(index=False).encode("utf-8")


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def set_message(message):

    st.session_state["sms_input"] = message

    st.session_state.pop(
        "single_result",
        None
    )


# ==========================================
# 5. SPAM PROBABILITY GAUGE
# ==========================================

def gauge(value):

    value = max(0, min(100, float(value)))

    fig = go.Figure(

        go.Indicator(

            mode="gauge+number",

            value=value,

            number={
                "suffix": "%",
                "valueformat": ".2f",
                "font": {
                    "size": 36,
                    "color": "#f1f5f9"
                }
            },

            title={
                "text": "Estimated spam probability",
                "font": {
                    "size": 16,
                    "color": "#94a3b8"
                }
            },

            gauge={

                "axis": {
                    "range": [0, 100],
                    "tickcolor": "#94a3b8"
                },

                "bar": {
                    "color": "#f87171",
                    "thickness": 0.65
                },

                "bgcolor": "#263449",

                "borderwidth": 0

            }

        )

    )

    fig.update_layout(

        height=280,

        margin=dict(
            l=30,
            r=30,
            t=65,
            b=15
        ),

        paper_bgcolor="rgba(0,0,0,0)",

        plot_bgcolor="rgba(0,0,0,0)",

        font_color="#f1f5f9"

    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False
        }
    )


# ==========================================
# 6. SAFE CSV EXPORT
# ==========================================

def safe_csv(df):

    out = df.copy()

    def protect_cell(value):

        if isinstance(value, str):

            if value.lstrip().startswith(
                ("=", "+", "-", "@")
            ):

                return "'" + value

            if value.startswith(
                ("\t", "\r", "\n")
            ):

                return "'" + value

        return value

    for col in out.columns:

        out[col] = out[col].map(
            protect_cell
        )

    out.columns = [
        protect_cell(col)
        for col in out.columns
    ]

    return out.to_csv(
        index=False
    ).encode("utf-8-sig")


# ==========================================
# 7. BACKEND CONNECTION
# ==========================================

st.sidebar.title("🛡️ SpamGuard AI")

st.sidebar.caption(
    "Intelligent Message Analysis"
)

try:

    health = check_health()

    model = fetch_model_info()

except requests.RequestException:

    st.sidebar.error(
        "● Service offline"
    )

    st.title("🛡️ SpamGuard AI")

    st.error(
        "The analysis service is currently "
        "unavailable."
    )

    st.write(
        "Please check the backend connection "
        "and try again."
    )

    if st.button(
        "Retry connection",
        type="primary"
    ):

        st.rerun()

    with st.expander(
        "Local developer instructions"
    ):

        st.write(
            "Start FastAPI in a separate terminal."
        )

        st.code(
            "python -m uvicorn api:app --reload",
            language="bash"
        )

    st.stop()


st.sidebar.success(
    "● Analysis service online"
)


# ==========================================
# 8. SIDEBAR NAVIGATION
# ==========================================

history_enabled = health.get(
    "history_enabled",
    False
)

st.sidebar.divider()

st.sidebar.caption("WORKSPACE")

page = st.sidebar.radio(

    "Navigation",

    [
        "Message scanner",
        "Bulk analysis",
        "Prediction history",
        "Analytics dashboard",
        "About"
    ],

    format_func=lambda name: {

        "Message scanner":
            "🔍 Message Scanner",

        "Bulk analysis":
            "📁 Bulk Analysis",

        "Prediction history":
            "🕒 Prediction History",

        "Analytics dashboard":
            "📊 Analytics Dashboard",

        "About":
            "ℹ️ About SpamGuard"

    }[name],

    label_visibility="collapsed"

)

st.sidebar.divider()


# ==========================================
# 9. PRIVACY SETTINGS
# ==========================================

st.sidebar.caption("PRIVACY SETTINGS")

store_history = st.sidebar.toggle(

    "Save predictions to history",

    value=False,

    disabled=not history_enabled

)

store_history = bool(
    store_history and history_enabled
)

if history_enabled:

    st.sidebar.caption(
        "Saved messages are stored in "
        "the shared local database."
    )

else:

    st.sidebar.caption(
        "Permanent history is disabled "
        "in this deployment."
    )

st.sidebar.info(
    "Avoid entering private information, "
    "passwords or verification codes."
)

st.sidebar.divider()

st.sidebar.caption("MODEL INFORMATION")

st.sidebar.metric(

    "Test Accuracy",

    f"{model['accuracy']:.2f}%"

)

st.sidebar.caption(
    "Powered by an optimized SVM model."
)


# ==========================================
# 10. HERO SECTION
# ==========================================
# FIXED: st.html renders HTML directly.
# It does not interpret indentation as Markdown.
# ==========================================

st.html("""
<div class="hero">

    <div class="hero-label">
        AI-POWERED SMS CLASSIFICATION
    </div>

    <h1>Think before you trust.</h1>

    <div class="hero-description">
        Scan messages, explore predictions and
        understand suspicious patterns with
        intelligent machine learning.
    </div>

    <div class="hero-tags">

        <span class="hero-tag tag-blue">
            AI Powered
        </span>

        <span class="hero-tag tag-green">
            Real-time Analysis
        </span>

        <span class="hero-tag tag-purple">
            NLP + Machine Learning
        </span>

    </div>

</div>
""")


# ==========================================
# 11. SINGLE MESSAGE SCANNER
# ==========================================

if page == "Message scanner":

    st.subheader("🔍 Message Scanner")

    st.caption(
        "Analyze an individual SMS message "
        "using our machine learning model."
    )

    left, right = st.columns(
        [1.1, 1],
        gap="medium"
    )


    # --------------------------------------
    # LEFT SIDE - MESSAGE INPUT
    # --------------------------------------

    with left:

        with st.container(border=True):

            st.subheader("Enter your message")

            st.caption(
                "Paste a message or try one "
                "of our ready-made examples."
            )

            a, b, c = st.columns(3)

            a.button(

                "Spam example",

                on_click=set_message,

                args=(SPAM_EXAMPLE,),

                use_container_width=True

            )

            b.button(

                "Normal example",

                on_click=set_message,

                args=(HAM_EXAMPLE,),

                use_container_width=True

            )

            c.button(

                "Clear",

                on_click=set_message,

                args=("",),

                use_container_width=True

            )

            message = st.text_area(

                "Message",

                key="sms_input",

                height=180,

                max_chars=10000,

                placeholder=(
                    "Type or paste your SMS here..."
                )

            )

            st.caption(
                f"{len(message):,} / "
                "10,000 characters"
            )


            # ----------------------------------
            # ANALYZE BUTTON
            # ----------------------------------

            if st.button(

                "🔍 Analyze Message",

                type="primary",

                use_container_width=True

            ):

                st.session_state.pop(
                    "single_result",
                    None
                )

                if not message.strip():

                    st.warning(
                        "Please enter a message "
                        "before starting analysis."
                    )

                else:

                    try:

                        with st.spinner(
                            "Analyzing your message..."
                        ):

                            result = predict_single(

                                message,

                                save_history=store_history

                            )

                            st.session_state[
                                "single_result"
                            ] = result

                    except requests.RequestException:

                        st.error(
                            "Analysis failed. "
                            "Check the backend connection "
                            "and try again."
                        )


    # --------------------------------------
    # RIGHT SIDE - PREDICTION RESULT
    # --------------------------------------

    with right:

        with st.container(border=True):

            st.subheader("Analysis Result")

            result = st.session_state.get(
                "single_result"
            )

            if (

                not result

                or result["message"] != message

            ):

                st.html("""
                <div style="
                    text-align: center;
                    padding: 35px 15px;
                ">

                    <div style="font-size: 55px;">
                        🛡️
                    </div>

                    <h3 style="color: #f1f5f9;">
                        Ready to analyze
                    </h3>

                    <p style="
                        color: #94a3b8;
                        line-height: 1.6;
                    ">
                        Enter a message and click
                        Analyze Message to view
                        your prediction.
                    </p>

                </div>
                """)

            else:

                if result["prediction"] == "Spam":

                    st.error("🚨 Likely Spam")

                    st.write(
                        "This message was classified "
                        "as spam. Avoid suspicious links "
                        "and verify requests through "
                        "a trusted source."
                    )

                else:

                    st.success("✅ Likely Not Spam")

                    st.write(
                        "The model classified this "
                        "message as not spam. "
                        "This does not guarantee safety."
                    )


                # ------------------------------
                # PROBABILITY GAUGE
                # ------------------------------

                gauge(
                    result["spam_probability"]
                )


                # ------------------------------
                # PROBABILITY METRICS
                # ------------------------------

                a, b = st.columns(2)

                a.metric(

                    "Spam Probability",

                    f"{result['spam_probability']:.2f}%"

                )

                b.metric(

                    "Not Spam Probability",

                    f"{result['ham_probability']:.2f}%"

                )

                st.progress(
                    max(
                        0.0,
                        min(
                            1.0,
                            result["spam_probability"] / 100
                        )
                    )
                )

                if result["saved_to_history"]:

                    st.caption(
                        "✓ Prediction saved to history."
                    )

                else:

                    st.caption(
                        "Prediction not saved to history."
                    )


                # ------------------------------
                # TECHNICAL DETAILS
                # ------------------------------

                with st.expander(
                    "⚙️ View Technical Details"
                ):

                    st.write("Preprocessed Text")

                    st.code(
                        result["processed_text"]
                    )

                    st.write("Feature Vector Shape")

                    st.write(
                        result["feature_shape"]
                    )

                    st.write("Prediction Label")

                    st.write(
                        result["label"]
                    )

                    st.write("API Response")

                    st.json(result)


    # --------------------------------------
    # HOW IT WORKS
    # --------------------------------------

    st.divider()

    st.subheader("How it works")

    a, b, c = st.columns(3)

    with a:

        with st.container(border=True):

            st.markdown("### 📝 01. Enter Message")

            st.caption(
                "Paste an SMS message into "
                "the scanner."
            )

    with b:

        with st.container(border=True):

            st.markdown("### 🧠 02. AI Analysis")

            st.caption(
                "NLP processes the text and "
                "the SVM model classifies it."
            )

    with c:

        with st.container(border=True):

            st.markdown("### 📊 03. View Results")

            st.caption(
                "Explore the prediction and "
                "estimated probabilities."
            )


# ==========================================
# 12. BULK CSV ANALYSIS
# ==========================================

elif page == "Bulk analysis":

    st.subheader("📁 Bulk CSV Analysis")

    st.caption(
        "Analyze multiple SMS messages at once "
        "and explore classification statistics."
    )

    with st.container(border=True):

        st.markdown("### Upload your dataset")

        st.write(
            "Upload a CSV file containing "
            "a column of SMS messages."
        )

        st.download_button(

            "⬇ Download Sample CSV",

            data=SAMPLE_CSV,

            file_name="sample_messages.csv",

            mime="text/csv"

        )

        uploaded = st.file_uploader(

            "Drag and drop your CSV file",

            type=["csv"],

            help=(
                "Maximum 5,000 messages "
                "per analysis request."
            )

        )


    if uploaded is None:

        st.info(
            "Upload a CSV file to begin "
            "bulk message analysis."
        )

    else:

        raw = uploaded.getvalue()

        try:

            try:

                df = pd.read_csv(
                    BytesIO(raw),
                    dtype=str,
                    keep_default_na=False
                )

            except UnicodeDecodeError:

                df = pd.read_csv(

                    BytesIO(raw),

                    encoding="latin-1",

                    dtype=str,

                    keep_default_na=False

                )

        except (
            ValueError,
            pd.errors.ParserError
        ):

            st.error(
                "Unable to read this CSV file. "
                "Please check the file format."
            )

            st.stop()

        if df.empty:

            st.warning(
                "The uploaded CSV contains no rows."
            )

            st.stop()

        st.success(
            "CSV uploaded successfully!"
        )


        # ----------------------------------
        # FILE INFORMATION
        # ----------------------------------

        a, b, c = st.columns(3)

        a.metric(
            "Total Rows",
            len(df)
        )

        b.metric(
            "Total Columns",
            len(df.columns)
        )

        c.metric(
            "File Size",
            f"{len(raw) / 1024:.1f} KB"
        )


        # ----------------------------------
        # SELECT MESSAGE COLUMN
        # ----------------------------------

        columns = df.columns.tolist()

        column = st.selectbox(

            "Select the message column",

            columns,

            index=(

                columns.index("message")

                if "message" in columns

                else 0

            )

        )

        source = (

            hashlib.sha256(raw).hexdigest(),

            column

        )


        # ----------------------------------
        # DATA PREVIEW
        # ----------------------------------

        with st.expander(

            "📋 Preview Uploaded Dataset",

            expanded=True

        ):

            st.dataframe(

                df.head(10),

                hide_index=True,

                use_container_width=True

            )


        # ----------------------------------
        # BULK PREDICTION BUTTON
        # ----------------------------------

        if st.button(

            "🚀 Analyze All Messages",

            type="primary",

            use_container_width=True

        ):

            st.session_state.pop(
                "bulk_result",
                None
            )

            messages = (
                df[column]
                .fillna("")
                .astype(str)
            )

            valid = messages.str.strip() != ""

            items = messages[valid].tolist()

            if not items:

                st.warning(
                    "No valid messages were found."
                )

            elif len(items) > 5000:

                st.warning(
                    "A maximum of 5,000 messages "
                    "can be analyzed per request."
                )

            elif any(
                len(m) > 10000
                for m in items
            ):

                st.warning(
                    "Each message must contain "
                    "at most 10,000 characters."
                )

            else:

                try:

                    with st.spinner(
                        "Analyzing your messages..."
                    ):

                        response = predict_multiple(

                            items,

                            save_history=store_history

                        )

                    output = df.loc[valid].copy()

                    for name, key in [

                        (
                            "Processed_Text",
                            "processed_text"
                        ),

                        (
                            "Prediction",
                            "prediction"
                        ),

                        (
                            "Spam_Probability",
                            "spam_probability"
                        ),

                        (
                            "Not_Spam_Probability",
                            "ham_probability"
                        )

                    ]:

                        output[name] = [

                            r[key]

                            for r in response["results"]

                        ]

                    st.session_state["bulk_result"] = (

                        source,

                        output,

                        {

                            k: v

                            for k, v in response.items()

                            if k != "results"

                        }

                    )

                except requests.RequestException:

                    st.error(
                        "Bulk analysis failed. "
                        "Try a smaller file or "
                        "check the backend connection."
                    )


        # ----------------------------------
        # DISPLAY BULK RESULTS
        # ----------------------------------

        saved = st.session_state.get(
            "bulk_result"
        )

        if saved and saved[0] == source:

            _, output, summary = saved

            st.divider()

            st.success(
                "✓ Bulk analysis completed successfully!"
            )

            st.caption(

                f"Skipped blank rows: "
                f"{len(df) - len(output)}"

                f" · History saved: "

                f"{'Yes' if summary['saved_to_history'] else 'No'}"

            )

            st.subheader("📊 Analysis Overview")


            # ------------------------------
            # SUMMARY METRIC CARDS
            # ------------------------------

            a, b, c, d = st.columns(4)

            a.metric(
                "Total Analyzed",
                summary["total"]
            )

            b.metric(
                "Spam Messages",
                summary["spam"]
            )

            c.metric(
                "Not Spam",
                summary["ham"]
            )

            d.metric(
                "Spam Rate",
                f"{summary['spam_rate']:.2f}%"
            )


            # ------------------------------
            # INTERACTIVE CHARTS
            # ------------------------------

            chart1, chart2 = st.columns(2)


            # ------------------------------
            # DONUT CHART
            # ------------------------------

            with chart1:

                with st.container(border=True):

                    st.markdown(
                        "#### Message Distribution"
                    )

                    fig = go.Figure(

                        go.Pie(

                            labels=[
                                "Spam",
                                "Not Spam"
                            ],

                            values=[
                                summary["spam"],
                                summary["ham"]
                            ],

                            hole=0.68,

                            marker_colors=[
                                "#f87171",
                                "#34d399"
                            ],

                            textinfo="percent"

                        )

                    )

                    fig.add_annotation(

                        text=(
                            f"<b>{summary['total']}</b>"
                            "<br>Messages"
                        ),

                        x=0.5,

                        y=0.5,

                        showarrow=False,

                        font=dict(
                            size=18,
                            color="#f1f5f9"
                        )

                    )

                    fig.update_layout(

                        height=320,

                        paper_bgcolor="rgba(0,0,0,0)",

                        font_color="#f1f5f9",

                        margin=dict(
                            l=15,
                            r=15,
                            t=20,
                            b=20
                        ),

                        legend=dict(
                            orientation="h",
                            x=0.5,
                            xanchor="center",
                            y=-0.1
                        )

                    )

                    st.plotly_chart(

                        fig,

                        use_container_width=True,

                        config={
                            "displayModeBar": False
                        }

                    )


            # ------------------------------
            # BAR CHART
            # ------------------------------

            with chart2:

                with st.container(border=True):

                    st.markdown(
                        "#### Classification Results"
                    )

                    fig = go.Figure(

                        go.Bar(

                            x=[
                                "Spam",
                                "Not Spam"
                            ],

                            y=[
                                summary["spam"],
                                summary["ham"]
                            ],

                            marker_color=[
                                "#f87171",
                                "#34d399"
                            ],

                            text=[
                                summary["spam"],
                                summary["ham"]
                            ],

                            textposition="auto"

                        )

                    )

                    fig.update_layout(

                        height=320,

                        paper_bgcolor="rgba(0,0,0,0)",

                        plot_bgcolor="rgba(0,0,0,0)",

                        font_color="#f1f5f9",

                        margin=dict(
                            l=20,
                            r=20,
                            t=20,
                            b=20
                        ),

                        yaxis=dict(
                            title="Messages",
                            gridcolor="#263449"
                        ),

                        xaxis=dict(
                            title=""
                        )

                    )

                    st.plotly_chart(

                        fig,

                        use_container_width=True,

                        config={
                            "displayModeBar": False
                        }

                    )


            # ------------------------------
            # SEARCH AND FILTER
            # ------------------------------

            st.divider()

            st.subheader("📋 Prediction Results")

            a, b = st.columns(2)

            label = a.selectbox(

                "Filter predictions",

                [
                    "All",
                    "Spam",
                    "Not Spam"
                ],

                key="bulk_filter"

            )

            query = b.text_input(

                "Search messages",

                placeholder="Search by keyword..."

            )

            filtered = (

                output

                if label == "All"

                else output[
                    output["Prediction"] == label
                ]

            )

            if query:

                filtered = filtered[

                    filtered[column]

                    .astype(str)

                    .str.contains(

                        query,

                        case=False,

                        regex=False,

                        na=False

                    )

                ]

            st.caption(
                f"Showing {len(filtered):,} "
                f"of {len(output):,} results"
            )


            # ------------------------------
            # RESULTS TABLE
            # ------------------------------

            st.dataframe(

                filtered,

                hide_index=True,

                use_container_width=True,

                column_config={

                    "Prediction":

                    st.column_config.TextColumn(
                        "Classification"
                    ),

                    "Spam_Probability":

                    st.column_config.ProgressColumn(

                        "Spam Probability (%)",

                        min_value=0,

                        max_value=100,

                        format="%.2f"

                    ),

                    "Not_Spam_Probability":

                    st.column_config.ProgressColumn(

                        "Not Spam Probability (%)",

                        min_value=0,

                        max_value=100,

                        format="%.2f"

                    )

                }

            )


            # ------------------------------
            # DOWNLOAD RESULTS
            # ------------------------------

            a, b = st.columns(2)

            a.download_button(

                "⬇ Download All Results",

                data=safe_csv(output),

                file_name="spam_predictions.csv",

                mime="text/csv",

                type="primary",

                use_container_width=True

            )

            b.download_button(

                "⬇ Download Filtered Results",

                data=safe_csv(filtered),

                file_name="filtered_predictions.csv",

                mime="text/csv",

                use_container_width=True

            )

            with st.expander(
                "⚙️ View API Summary"
            ):

                st.json(summary)


# ==========================================
# 13. PREDICTION HISTORY PAGE
# ==========================================

elif page == "Prediction history":

    st.subheader("🕒 Prediction History")

    st.caption(
        "View, search and manage "
        "previously saved predictions."
    )

    if history_enabled:

        show_history()

    else:

        with st.container(border=True):

            st.html("""
            <div style="
                text-align: center;
                padding: 30px;
            ">

                <div style="font-size: 50px;">
                    🔒
                </div>

                <h3 style="color: #f1f5f9;">
                    History Disabled
                </h3>

                <p style="color: #94a3b8;">
                    Permanent prediction history
                    is disabled in this deployment.
                </p>

            </div>
            """)


# ==========================================
# 14. ANALYTICS DASHBOARD PAGE
# ==========================================

elif page == "Analytics dashboard":

    st.subheader("📊 Analytics Dashboard")

    st.caption(
        "Explore historical classification "
        "statistics and prediction trends."
    )

    if history_enabled:

        show_dashboard()

    else:

        with st.container(border=True):

            st.html("""
            <div style="
                text-align: center;
                padding: 30px;
            ">

                <div style="font-size: 50px;">
                    📊
                </div>

                <h3 style="color: #f1f5f9;">
                    Historical Analytics Unavailable
                </h3>

                <p style="color: #94a3b8;">
                    Use Bulk Analysis to explore
                    charts without permanently
                    storing messages.
                </p>

            </div>
            """)


# ==========================================
# 15. ABOUT PAGE
# ==========================================

elif page == "About":

    st.subheader("ℹ️ About SpamGuard AI")

    st.write(
        "SpamGuard AI is an end-to-end machine "
        "learning application designed to classify "
        "SMS messages using Natural Language "
        "Processing and an optimized Support "
        "Vector Machine."
    )

    st.divider()

    st.subheader("Model Performance")

    st.caption(
        "Results from the evaluated SMS test dataset. "
        "Real-world performance may differ."
    )


    # --------------------------------------
    # MODEL PERFORMANCE CARDS
    # --------------------------------------

    for col, (label, key) in zip(

        st.columns(4),

        [

            ("Accuracy", "accuracy"),

            ("Precision", "precision"),

            ("Recall", "recall"),

            ("F1 Score", "f1_score")

        ]

    ):

        col.metric(

            label,

            f"{model[key]:.2f}%"

        )


    # --------------------------------------
    # PERFORMANCE CHART
    # --------------------------------------

    fig = go.Figure(

        go.Bar(

            x=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],

            y=[
                model["accuracy"],
                model["precision"],
                model["recall"],
                model["f1_score"]
            ],

            marker_color=[
                "#3b82f6",
                "#34d399",
                "#a78bfa",
                "#38bdf8"
            ],

            text=[

                f"{model['accuracy']:.2f}%",

                f"{model['precision']:.2f}%",

                f"{model['recall']:.2f}%",

                f"{model['f1_score']:.2f}%"

            ],

            textposition="auto"

        )

    )

    fig.update_layout(

        height=350,

        paper_bgcolor="rgba(0,0,0,0)",

        plot_bgcolor="rgba(0,0,0,0)",

        font_color="#f1f5f9",

        yaxis=dict(
            range=[0, 100],
            title="Performance (%)",
            gridcolor="#263449"
        ),

        margin=dict(
            l=30,
            r=30,
            t=20,
            b=20
        )

    )

    st.plotly_chart(

        fig,

        use_container_width=True,

        config={
            "displayModeBar": False
        }

    )

    st.divider()


    # --------------------------------------
    # MODEL CONFIGURATION
    # --------------------------------------

    st.subheader("Model Configuration")

    a, b, c, d = st.columns(4)

    a.metric(
        "Algorithm",
        model["algorithm"]
    )

    b.metric(
        "Kernel",
        model["kernel"]
    )

    c.metric(
        "C Value",
        model["C"]
    )

    d.metric(
        "TF-IDF Features",
        model["features"]
    )

    with st.expander(
        "View Complete Model Configuration"
    ):

        st.json(model)


    # --------------------------------------
    # TECHNOLOGY STACK
    # --------------------------------------

    st.divider()

    st.subheader("Technology Stack")

    a, b, c = st.columns(3)

    with a:

        with st.container(border=True):

            st.markdown("### 🧠 Machine Learning")

            st.markdown("""
- Scikit-learn
- Support Vector Machine
- TF-IDF
- NLTK
- GridSearchCV
            """)

    with b:

        with st.container(border=True):

            st.markdown("### ⚙️ Backend")

            st.markdown("""
- Python
- FastAPI
- Uvicorn
- Pydantic
- SQLite
            """)

    with c:

        with st.container(border=True):

            st.markdown("### 🎨 Frontend")

            st.markdown("""
- Streamlit
- Plotly
- Pandas
- HTML
- CSS
            """)


    # --------------------------------------
    # API DOCUMENTATION
    # --------------------------------------

    st.divider()

    st.subheader("Developer Information")

    st.write(
        "The frontend communicates with "
        "the FastAPI backend using REST APIs "
        "and JSON responses."
    )

    st.code(
        BASE_URL + "/docs",
        language="text"
    )

    st.caption(
        "Internal Docker addresses may not "
        "be accessible directly from your browser."
    )

    st.info(
        "SpamGuard AI is an educational "
        "machine learning project. "
        "Predictions should not be treated "
        "as guarantees of message safety."
    )


# ==========================================
# 16. FOOTER
# ==========================================

st.divider()

st.html("""
<div class="custom-footer">

    <strong style="color: #60a5fa;">
        🛡️ SpamGuard AI
    </strong>

    <div>
        Intelligent SMS Spam Detection System
    </div>

    <div>
        Python · NLP · SVM · FastAPI ·
        Streamlit · SQLite
    </div>

    <div style="
        font-size: 11px;
        margin-top: 10px;
    ">
        Model predictions are statistical estimates,
        not guarantees of message safety.
    </div>

</div>
""")
