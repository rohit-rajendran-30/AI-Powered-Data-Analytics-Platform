
import streamlit as st
import pandas as pd
import sys
from pathlib import Path
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name

st.title("🤖 AI Data Assistant")
st.caption(
    "Your intelligent data analysis companion powered by Google Gemini."
)

# --------------------------------------------------
# GEMINI CONNECTION
# --------------------------------------------------

try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
except Exception:
    client = None

# --------------------------------------------------
# SHARED DATASET
# --------------------------------------------------

df = get_dataset()

if df is None:
    st.warning(
        "No dataset available. Please upload your CSV or Excel "
        "file on the Home page first."
    )
    st.stop()

st.success(f"Connected Dataset: {get_dataset_name()}")

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "assistant_history" not in st.session_state:
    st.session_state.assistant_history = []

# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Columns", f"{len(df.columns):,}")
col3.metric(
    "Missing Values",
    f"{int(df.isnull().sum().sum()):,}"
)
col4.metric(
    "Duplicate Rows",
    f"{int(df.duplicated().sum()):,}"
)

with st.expander("📋 Preview Dataset", expanded=False):
    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True
    )

st.divider()

# --------------------------------------------------
# DATASET CONTEXT FOR GEMINI
# --------------------------------------------------

numeric_columns = df.select_dtypes(
    include="number"
).columns

numeric_summary = (
    df[numeric_columns].describe().round(2).to_string()
    if len(numeric_columns) > 0
    else "No numerical columns available."
)

column_information = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Missing Values": df.isnull().sum().values
}).to_string(index=False)

categorical_summary = ""

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns

for column in categorical_columns[:10]:

    top_values = (
        df[column]
        .value_counts()
        .head(5)
        .to_string()
    )

    categorical_summary += (
        f"\n{column}:\n{top_values}\n"
    )

dataset_context = f"""
DATASET INFORMATION

Total rows: {len(df)}
Total columns: {len(df.columns)}

COLUMN INFORMATION:
{column_information}

NUMERICAL SUMMARY:
{numeric_summary}

TOP CATEGORICAL VALUES:
{categorical_summary}

MISSING VALUES:
{df.isnull().sum().to_string()}
"""

# --------------------------------------------------
# AI ASSISTANT INTRODUCTION
# --------------------------------------------------

st.subheader("💬 Ask Your Dataset")

st.markdown(
    """
    Use natural language to explore your data. Ask questions about
    sales, profit, performance, trends, categories and business insights.
    """
)

if client is None:
    st.error(
        "Gemini API connection is unavailable. "
        "Check your .streamlit/secrets.toml configuration."
    )

# --------------------------------------------------
# EXAMPLE QUESTIONS
# --------------------------------------------------

examples = [
    "What are the main insights in this dataset?",
    "What is the average sales?",
    "Which category performs best?",
    "What are the possible business problems?",
    "Explain this dataset in simple terms.",
    "What business recommendations can you suggest?",
    "Are there any unusual patterns?"
]

with st.expander("💡 Explore Example Questions"):
    for example in examples:
        st.markdown(f"- {example}")

# --------------------------------------------------
# QUESTION INPUT
# --------------------------------------------------

with st.form("ai_assistant_form"):

    question = st.text_area(
        "Your Question",
        placeholder=(
            "Example: Which product category generates "
            "the highest profit?"
        ),
        height=110
    )

    submitted = st.form_submit_button(
        "🤖 Generate AI Answer",
        type="primary",
        use_container_width=True
    )

if submitted:

    if not question.strip():
        st.warning("Please enter a question before submitting.")

    elif client is None:
        st.error("Gemini API is not connected.")

    else:

        prompt = f"""
You are an expert business data analyst and AI assistant.

Answer the user's question using ONLY the dataset information
provided below.

Rules:
1. Explain findings in simple, beginner-friendly language.
2. Use numerical information when available.
3. Never invent statistics or values.
4. If information is insufficient, clearly explain why.
5. Provide useful business insights where relevant.
6. Format your answer using Markdown.
7. Clearly distinguish actual dataset facts from suggestions.

DATASET SUMMARY:
{dataset_context}

USER QUESTION:
{question}
"""

        with st.spinner("🧠 Gemini is analyzing your dataset..."):

            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt
                )

                if response.text:

                    st.session_state.assistant_history.append({
                        "question": question,
                        "answer": response.text
                    })

                else:
                    st.warning(
                        "Gemini returned an empty response. "
                        "Please try another question."
                    )

            except Exception as e:
                st.error(f"Gemini API Error: {e}")

# --------------------------------------------------
# AI CONVERSATION HISTORY
# --------------------------------------------------

st.divider()
st.subheader("🧠 AI Analysis Results")

if st.session_state.assistant_history:

    for index, item in enumerate(
        reversed(st.session_state.assistant_history),
        start=1
    ):

        with st.container(border=True):

            st.markdown(
                f"**❓ Question {index}:** {item['question']}"
            )

            st.markdown("**🤖 Gemini AI Answer**")

            st.markdown(item["answer"])

    if st.button("🗑️ Clear Conversation History"):
        st.session_state.assistant_history = []
        st.rerun()

else:
    st.info(
        "Your AI answers will appear here after you submit a question."
    )

# --------------------------------------------------
# PRIVACY INFORMATION
# --------------------------------------------------

st.divider()

st.caption(
    "Powered by Google Gemini AI · Python · Pandas · Streamlit"
)

st.info(
    "🔒 Privacy notice: Dataset summaries, column names, "
    "and missing-value information are sent to Google Gemini "
    "when you submit a question. Avoid uploading confidential "
    "or sensitive datasets."
)
