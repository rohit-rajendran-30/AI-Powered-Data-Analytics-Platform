
import sys
import hashlib
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.title("🤖 AI Assistant")
st.write(
    "Explore your dataset, ask questions, continue conversations "
    "and generate AI-powered business insights using Gemini."
)

df = get_dataset()

if df is None or df.empty:
    st.warning("Please upload a dataset on the Home page first.")
    st.stop()

dataset_name = get_dataset_name()
data = df.copy()

st.success(f"Connected Dataset: {dataset_name}")


# --------------------------------------------------
# DATASET CHANGE DETECTION
# --------------------------------------------------

dataset_hash = hashlib.sha256(
    pd.util.hash_pandas_object(
        data, index=True
    ).values.tobytes()
).hexdigest()

defaults = {
    "unified_ai_hash": None,
    "unified_ai_history": [],
    "unified_chat_history": [],
    "unified_ai_insights": None,
    "unified_ai_model": None,
    "unified_ai_analysis_type": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

if st.session_state.unified_ai_hash != dataset_hash:
    st.session_state.unified_ai_hash = dataset_hash
    st.session_state.unified_ai_history = []
    st.session_state.unified_chat_history = []
    st.session_state.unified_ai_insights = None
    st.session_state.unified_ai_model = None
    st.session_state.unified_ai_analysis_type = None


# --------------------------------------------------
# GEMINI CONNECTION
# --------------------------------------------------

try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
    gemini_connected = True
except Exception:
    client = None
    gemini_connected = False

if gemini_connected:
    st.success("Gemini AI connection is ready.")
else:
    st.warning(
        "Gemini is unavailable. Check your API key in "
        ".streamlit/secrets.toml."
    )


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

numeric_columns = data.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = [
    column for column in data.columns
    if (
        pd.api.types.is_object_dtype(data[column])
        or pd.api.types.is_string_dtype(data[column])
        or isinstance(data[column].dtype, pd.CategoricalDtype)
    )
]

date_columns = [
    column for column in data.columns
    if pd.api.types.is_datetime64_any_dtype(data[column])
]

missing_values = int(data.isna().sum().sum())
duplicate_rows = int(data.duplicated().sum())


# --------------------------------------------------
# DATASET SUMMARY FOR GEMINI
# --------------------------------------------------

def create_dataset_summary(dataset):

    summary = [
        "DATASET OVERVIEW",
        f"Rows: {len(dataset):,}",
        f"Columns: {len(dataset.columns)}",
        f"Column names: {list(dataset.columns)}",
        "\nDATA TYPES",
        dataset.dtypes.astype(str).to_string(),
        "\nMISSING VALUES",
        dataset.isna().sum().to_string(),
        "\nDUPLICATE ROWS",
        str(dataset.duplicated().sum()),
        "\nNUMERICAL STATISTICS"
    ]

    numerical = dataset.select_dtypes(include="number")

    if not numerical.empty:
        summary.append(
            numerical.describe().round(2).to_string()
        )
    else:
        summary.append("No numerical columns available.")

    summary.append("\nTOP CATEGORICAL VALUES")

    for column in categorical_columns[:10]:
        values = (
            dataset[column]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(8)
        )
        summary.append(f"\n{column}:\n{values.to_string()}")

    if date_columns:
        summary.append("\nDATE INFORMATION")
        for column in date_columns:
            dates = pd.to_datetime(
                dataset[column], errors="coerce"
            ).dropna()
            if not dates.empty:
                summary.append(
                    f"{column}: {dates.min()} to {dates.max()}"
                )

    return "\n".join(summary)[:25000]


dataset_context = create_dataset_summary(data)


# --------------------------------------------------
# GEMINI RESPONSE FUNCTION
# --------------------------------------------------

def generate_ai_response(prompt):

    models = [
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash"
    ]

    last_error = None

    for model_name in models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt
            )

            if response.text:
                return response.text, model_name

            last_error = "Gemini returned an empty response."

        except Exception as error:
            last_error = str(error)

    raise Exception(f"Gemini request failed: {last_error}")


# --------------------------------------------------
# WORKSPACE TABS
# --------------------------------------------------

ask_tab, chat_tab, insights_tab = st.tabs([
    "💬 Ask AI",
    "🗨️ Dataset Chat",
    "🧠 AI Insights"
])


# ==================================================
# TAB 1: ASK AI
# ==================================================

with ask_tab:

    st.subheader("Ask Questions About Your Dataset")

    st.write(
        "Ask a specific question and receive a clear answer "
        "based on your dataset statistics."
    )

    examples = [
        "Explain this dataset in simple terms.",
        "Which category performs best?",
        "What is the average value of each numerical column?",
        "What business problems can you identify?",
        "Suggest ways to improve business performance."
    ]

    with st.expander("💡 Example Questions"):
        for example in examples:
            st.markdown(f"- {example}")

    with st.form("unified_ask_form"):

        question = st.text_area(
            "Your Question",
            placeholder="Example: Which category generates the highest sales?",
            height=110
        )

        submitted = st.form_submit_button(
            "🤖 Generate AI Answer",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if not question.strip():
            st.warning("Please enter a question.")

        elif not gemini_connected:
            st.error("Gemini is not connected.")

        else:

            prompt = f"""
You are an expert business data analyst.

Answer the user's question using ONLY the dataset summary.

DATASET SUMMARY:
{dataset_context}

USER QUESTION:
{question}

RULES:
1. Use actual statistics supplied in the summary.
2. Never invent numbers or facts.
3. Explain findings in simple language.
4. Distinguish facts from recommendations.
5. Explain when information is insufficient.
6. Do not claim to have inspected every individual row.
7. Format the answer using Markdown.
"""

            with st.spinner("Gemini is analyzing your question..."):
                try:
                    answer, model = generate_ai_response(prompt)

                    st.session_state.unified_ai_history.append({
                        "question": question,
                        "answer": answer,
                        "model": model
                    })

                    st.success("AI answer generated successfully.")

                except Exception as error:
                    st.error(str(error))

    st.divider()
    st.subheader("AI Answer History")

    if st.session_state.unified_ai_history:

        for index, item in enumerate(
            reversed(st.session_state.unified_ai_history),
            start=1
        ):

            with st.container(border=True):
                st.markdown(f"**Question {index}:** {item['question']}")
                st.markdown(item["answer"])
                st.caption(f"Model: {item['model']}")

        history_text = "\n\n".join(
            f"QUESTION: {item['question']}\n\n"
            f"ANSWER:\n{item['answer']}"
            for item in st.session_state.unified_ai_history
        )

        st.download_button(
            "📥 Download AI Answer History",
            history_text,
            file_name="AI_Answer_History.txt",
            mime="text/plain"
        )

        if st.button("🗑️ Clear Answer History"):
            st.session_state.unified_ai_history = []
            st.rerun()

    else:
        st.info("Your AI answers will appear here.")


# ==================================================
# TAB 2: DATASET CHAT
# ==================================================

with chat_tab:

    st.subheader("Chat With Your Dataset")

    st.write(
        "Have a continuous conversation with Gemini. "
        "Ask follow-up questions using previous messages."
    )

    with st.expander("📋 Dataset Preview"):
        st.dataframe(
            data.head(15),
            use_container_width=True,
            hide_index=True
        )

    with st.expander("🧾 Dataset Context"):
        st.text(dataset_context)

    suggestions = [
        "What are the most important findings?",
        "Which region generates the highest profit?",
        "What are the main data quality issues?",
        "Which categories need improvement?",
        "What recommendations can you suggest?"
    ]

    st.markdown("**Suggested questions**")

    suggestion_columns = st.columns(2)
    selected_question = None

    for index, example in enumerate(suggestions):
        with suggestion_columns[index % 2]:
            if st.button(
                example,
                key=f"unified_chat_suggestion_{index}",
                use_container_width=True
            ):
                selected_question = example

    for message in st.session_state.unified_chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("model"):
                st.caption(f"Model: {message['model']}")

    typed_question = st.chat_input(
        "Ask a follow-up question about your dataset..."
    )

    user_question = selected_question or typed_question

    if user_question:

        if not gemini_connected:
            st.error("Gemini is unavailable. Check your API key.")

        else:

            previous_history = (
                st.session_state.unified_chat_history[-10:]
            )

            conversation = "\n\n".join(
                f"{message['role'].upper()}: {message['content']}"
                for message in previous_history
            )

            prompt = f"""
You are a professional data analyst and business intelligence assistant.

DATASET CONTEXT:
{dataset_context}

PREVIOUS CONVERSATION:
{conversation}

CURRENT QUESTION:
{user_question}

INSTRUCTIONS:
1. Answer using the supplied dataset summary.
2. Use actual values where available.
3. Understand follow-up questions using conversation history.
4. Never invent statistics.
5. Explain limitations clearly.
6. Distinguish observations from possible explanations.
7. Use clear headings and Markdown.
8. Do not claim to have inspected every individual row.
"""

            with st.spinner("Gemini is preparing your response..."):

                try:
                    answer, model = generate_ai_response(prompt)

                    st.session_state.unified_chat_history.append({
                        "role": "user",
                        "content": user_question
                    })

                    st.session_state.unified_chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "model": model
                    })

                    st.rerun()

                except Exception as error:
                    st.error(f"Chat error: {error}")

    if st.session_state.unified_chat_history:

        chat_export = "\n\n".join(
            f"{message['role'].upper()}:\n{message['content']}"
            for message in st.session_state.unified_chat_history
        )

        st.download_button(
            "📥 Download Conversation",
            chat_export,
            file_name="AI_Dataset_Conversation.txt",
            mime="text/plain"
        )

        if st.button("🗑️ Clear Chat History"):
            st.session_state.unified_chat_history = []
            st.rerun()


# ==================================================
# TAB 3: AI INSIGHTS
# ==================================================

with insights_tab:

    st.subheader("Automated Dataset Insights")

    st.write(
        "Discover statistical patterns, category performance, "
        "date trends and AI-generated business recommendations."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Records", f"{len(data):,}")
    col2.metric("Columns", len(data.columns))
    col3.metric("Missing Values", f"{missing_values:,}")
    col4.metric("Duplicate Rows", f"{duplicate_rows:,}")

    completeness = (
        100 * (1 - missing_values / data.size)
        if data.size else 0
    )

    st.progress(
        completeness / 100,
        text=f"Data Completeness: {completeness:.2f}%"
    )

    st.divider()

    st.subheader("📈 Statistical Insights")

    if numeric_columns:

        selected_metrics = st.multiselect(
            "Select numerical columns",
            numeric_columns,
            default=numeric_columns[:min(4, len(numeric_columns))],
            key="unified_insight_metrics"
        )

        if selected_metrics:

            st.dataframe(
                data[selected_metrics].describe().round(2),
                use_container_width=True
            )

            metric_cards = st.columns(
                min(4, len(selected_metrics))
            )

            for index, column in enumerate(selected_metrics[:4]):

                values = pd.to_numeric(
                    data[column], errors="coerce"
                ).dropna()

                if not values.empty:
                    metric_cards[index].metric(
                        f"Average {column}",
                        f"{values.mean():,.2f}"
                    )

    else:
        st.info("No numerical columns available.")

    st.divider()

    st.subheader("💡 Automatic Business Findings")

    findings = []

    for column in numeric_columns[:10]:

        values = pd.to_numeric(
            data[column], errors="coerce"
        ).dropna()

        if not values.empty:
            findings.append(
                f"**{column}:** Average {values.mean():,.2f}, "
                f"minimum {values.min():,.2f}, "
                f"maximum {values.max():,.2f}."
            )

    for column in categorical_columns[:8]:

        counts = (
            data[column]
            .fillna("Missing")
            .astype(str)
            .value_counts()
        )

        if not counts.empty:
            findings.append(
                f"**{column}:** Most frequent value is "
                f"'{counts.index[0]}' with {counts.iloc[0]:,} records."
            )

    findings.append(
        f"**Data quality:** {missing_values:,} missing values "
        f"and {duplicate_rows:,} duplicate rows."
    )

    for finding in findings[:15]:
        st.markdown(f"- {finding}")

    st.divider()

    st.subheader("🏆 Category Performance")

    if categorical_columns and numeric_columns:

        category_col = st.selectbox(
            "Category Column",
            categorical_columns,
            key="unified_insight_category"
        )

        metric_col = st.selectbox(
            "Numerical Metric",
            numeric_columns,
            key="unified_insight_metric"
        )

        category_data = data[[category_col, metric_col]].copy()

        category_data[category_col] = (
            category_data[category_col]
            .fillna("Missing")
            .astype(str)
        )

        category_summary = (
            category_data.groupby(category_col)[metric_col]
            .agg(["sum", "mean", "count"])
            .reset_index()
            .sort_values("sum", ascending=False)
        )

        category_summary.columns = [
            category_col, "Total", "Average", "Records"
        ]

        chart = px.bar(
            category_summary.head(15).sort_values("Total"),
            x="Total",
            y=category_col,
            orientation="h",
            title=f"{metric_col} by {category_col}",
            template="plotly_dark",
            color="Total",
            color_continuous_scale="Purples"
        )

        st.plotly_chart(chart, use_container_width=True)

        st.dataframe(
            category_summary,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "Category analysis requires categorical and numerical columns."
        )

    st.divider()

    st.subheader("📅 Date-Based Trend Analysis")

    if date_columns and numeric_columns:

        date_col = st.selectbox(
            "Date Column",
            date_columns,
            key="unified_insight_date"
        )

        trend_metric = st.selectbox(
            "Trend Metric",
            numeric_columns,
            key="unified_insight_trend"
        )

        trend_data = data[[date_col, trend_metric]].copy()

        trend_data[date_col] = pd.to_datetime(
            trend_data[date_col], errors="coerce"
        )

        trend_data = trend_data.dropna()

        if not trend_data.empty:

            trend_data["Month"] = (
                trend_data[date_col]
                .dt.to_period("M")
                .dt.to_timestamp()
            )

            monthly = (
                trend_data.groupby("Month")[trend_metric]
                .sum()
                .reset_index()
            )

            chart = px.line(
                monthly,
                x="Month",
                y=trend_metric,
                markers=True,
                title=f"Monthly {trend_metric} Trend",
                template="plotly_dark"
            )

            st.plotly_chart(chart, use_container_width=True)

            best = monthly.loc[monthly[trend_metric].idxmax()]
            worst = monthly.loc[monthly[trend_metric].idxmin()]

            col1, col2 = st.columns(2)

            col1.metric(
                "Best Month",
                best["Month"].strftime("%b %Y"),
                f"{best[trend_metric]:,.2f}"
            )

            col2.metric(
                "Lowest Month",
                worst["Month"].strftime("%b %Y"),
                f"{worst[trend_metric]:,.2f}"
            )

            st.dataframe(
                monthly,
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info(
            "Date trend analysis requires a recognized date column "
            "and at least one numerical column."
        )

    st.divider()

    st.subheader("🤖 Gemini Business Analysis")

    analysis_type = st.selectbox(
        "Choose Analysis Type",
        [
            "Complete Business Analysis",
            "Sales and Profit Analysis",
            "Customer Analysis",
            "Data Quality Analysis",
            "Risk and Opportunity Analysis"
        ],
        key="unified_analysis_type"
    )

    custom_question = st.text_input(
        "Additional Question (Optional)",
        placeholder="Example: Which category needs improvement?"
    )

    if st.button(
        "✨ Generate AI Business Insights",
        type="primary",
        use_container_width=True
    ):

        if not gemini_connected:
            st.error("Gemini is not connected.")

        else:

            prompt = f"""
You are a senior data analyst and business intelligence consultant.

ANALYSIS TYPE:
{analysis_type}

DATASET SUMMARY:
{dataset_context}

USER QUESTION:
{custom_question or "Provide a complete business analysis."}

Provide:
1. Executive Summary
2. Key Data Insights
3. Performance Analysis
4. Trends and Patterns
5. Risks and Data Quality
6. Business Opportunities
7. Five Practical Recommendations
8. Suggested Action Plan

RULES:
- Use only supplied dataset evidence.
- Never invent facts or statistics.
- Distinguish observations from suggestions.
- Do not claim to inspect every individual row.
- Explain limitations clearly.
- Use professional, simple language.
- Format with Markdown headings and bullet points.
"""

            with st.spinner("Gemini is preparing your business analysis..."):

                try:
                    answer, model = generate_ai_response(prompt)

                    st.session_state.unified_ai_insights = answer
                    st.session_state.unified_ai_model = model
                    st.session_state.unified_ai_analysis_type = analysis_type

                    st.success("Business analysis completed.")

                except Exception as error:
                    st.error(f"AI analysis failed: {error}")

    if st.session_state.unified_ai_insights:

        st.divider()

        st.subheader("💡 AI-Generated Business Report")

        st.caption(
            f"Model: {st.session_state.unified_ai_model} | "
            f"Analysis: {st.session_state.unified_ai_analysis_type}"
        )

        st.markdown(st.session_state.unified_ai_insights)

        st.download_button(
            "📥 Download Report (TXT)",
            st.session_state.unified_ai_insights,
            file_name="AI_Business_Insights.txt",
            mime="text/plain"
        )

        st.download_button(
            "📥 Download Report (Markdown)",
            st.session_state.unified_ai_insights,
            file_name="AI_Business_Insights.md",
            mime="text/markdown"
        )


# --------------------------------------------------
# PRIVACY NOTICE
# --------------------------------------------------

st.divider()

st.info(
    "Privacy notice: Dataset summaries, column names, statistics "
    "and selected categorical values are sent to Google Gemini "
    "when you use AI features. Avoid uploading confidential "
    "or sensitive information."
)

st.caption("AI-Powered Data Analytics Platform | AI Assistant")
