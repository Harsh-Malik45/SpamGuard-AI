
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import requests

from frontend.api_client import (
    fetch_history,
    fetch_analytics,
    remove_record,
    remove_all_records
)

# ==========================================
# 1. PREDICTION HISTORY
# ==========================================

def show_history():

    st.header("Prediction History")

    try:

        data = fetch_history()

    except requests.RequestException as e:

        st.error(f"Unable to load history: {e}")

        return

    df = pd.DataFrame(data["records"])

    if df.empty:

        st.info("No prediction history available.")

        return

    col1, col2, col3 = st.columns(3)

    search = col1.text_input(
        "Search messages"
    )

    prediction_filter = col2.selectbox(

        "Prediction",

        ["All", "Spam", "Not Spam"]

    )

    source_filter = col3.selectbox(

        "Source",

        ["All", "Single", "Bulk"]

    )

    filtered_df = df.copy()

    if search:

        filtered_df = filtered_df[

            filtered_df["message"].str.contains(

                search,

                case=False,

                na=False,

                regex=False

            )

        ]

    if prediction_filter != "All":

        filtered_df = filtered_df[

            filtered_df["prediction"]
            == prediction_filter

        ]

    if source_filter != "All":

        filtered_df = filtered_df[

            filtered_df["source"]
            == source_filter

        ]

    st.caption(

        f"Showing {len(filtered_df)} "
        f"of {len(df)} records"

    )

    st.dataframe(

        filtered_df,

        hide_index=True

    )

    st.download_button(

        "Download History",

        data=filtered_df.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="prediction_history.csv",

        mime="text/csv"

    )

    st.divider()

    st.subheader("Manage History")

    if not filtered_df.empty:

        record_id = st.selectbox(

            "Select record ID to delete",

            filtered_df["id"].tolist()

        )

        if st.button("Delete Selected Record"):

            try:

                remove_record(int(record_id))

                st.rerun()

            except requests.RequestException as e:

                st.error(f"Deletion failed: {e}")

    with st.expander("Clear All History"):

        st.warning(
            "This permanently deletes all records."
        )

        confirm = st.checkbox(
            "Confirm deletion of all history"
        )

        if st.button(

            "Clear All Records",

            disabled=not confirm

        ):

            try:

                remove_all_records()

                st.rerun()

            except requests.RequestException as e:

                st.error(f"Deletion failed: {e}")

# ==========================================
# 2. ANALYTICS DASHBOARD
# ==========================================

def show_dashboard():

    st.header("Analytics Dashboard")

    try:

        stats = fetch_analytics()

        history = fetch_history()

    except requests.RequestException as e:

        st.error(f"Unable to load analytics: {e}")

        return

    total = stats["total"]

    spam = stats["spam"]

    ham = stats["ham"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Predictions", total)

    col2.metric("Spam Detected", spam)

    col3.metric("Not Spam", ham)

    col4.metric(

        "Spam Rate",

        f"{stats['spam_rate']:.2f}%"

    )

    if total == 0:

        st.info(
            "Make predictions to generate analytics."
        )

        return

    df = pd.DataFrame(history["records"])

    if df.empty:

        return

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Prediction Distribution")

        fig, ax = plt.subplots(
            figsize=(5, 4)
        )

        ax.pie(

            [spam, ham],

            labels=["Spam", "Not Spam"],

            colors=["#ef4444", "#22c55e"],

            autopct="%1.1f%%",

            startangle=90

        )

        st.pyplot(fig)

        plt.close(fig)

    with col2:

        st.subheader("Prediction Sources")

        st.bar_chart(
            df["source"].value_counts()
        )

    st.subheader("Daily Prediction Trends")

    df["date"] = pd.to_datetime(
        df["created_at"]
    ).dt.date

    daily = (

        df.groupby(["date", "prediction"])

        .size()

        .unstack(fill_value=0)

        .sort_index()

    )

    st.line_chart(daily)

    st.subheader("Spam Probability Distribution")

    fig, ax = plt.subplots(
        figsize=(9, 4)
    )

    ax.hist(

        df["spam_probability"],

        bins=20,

        range=(0, 100),

        color="#6366f1",

        edgecolor="white"

    )

    ax.set_xlabel("Spam Probability (%)")

    ax.set_ylabel("Number of Messages")

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Recent Predictions")

    st.dataframe(

        df.head(10)[[

            "message",

            "prediction",

            "spam_probability",

            "source",

            "created_at"

        ]],

        hide_index=True

    )