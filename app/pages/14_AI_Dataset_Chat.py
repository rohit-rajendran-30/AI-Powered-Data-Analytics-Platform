
import streamlit as st
import pandas as pd
import hashlib
import sys
from pathlib import Path
from google import genai

# --------------------------------------------------
# PROJECT SETUP
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "dataset_chat_history": [],
    "chat_dataset_hash": None,
    "dataset_chat_context": None,
    "chat_model_used": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("💬 AI Chat with Your Dataset")

st.write(
    "Interact with your uploaded dataset using natural language. "
    "Ask business questions, explore patterns and receive "
    "AI-powered explanations."
)

st.divider()


# --------------------------------------------------
# LOAD CENTRAL DATASET
# --------------------------------------------------

df = get_dataset()

if df is None or df.empty:
    st.warning(
        "No dataset available. Please upload your CSV or Excel "
        "file on the Home page first."
    )
    st.stop()

dataset_name = get_dataset_name()

st.success(f"Connected Dataset: {dataset_name}")


# --------------------------------------------------
# DATASET CHANGE DETECTION
# --------------------------------------------------

dataset_hash = hashlib.sha256(
    pd.util.hash_pandas_object(
        df,
        index=True
    ).values.tobytes()
).hexdigest()


# --------------------------------------------------
# CREATE DATASET CONTEXT
# --------------------------------------------------

def create_dataset_context(data):

    context = []

    context.append("DATASET OVERVIEW")
    context.append(f"Total rows: {len(data):,}")
    context.append(f"Total columns: {len(data.columns)}")
    context.append(f"Column names: {list(data.columns)}")

    context.append("\nDATA TYPES")

    context.append(
        data.dtypes.astype(str).to_string()
    )

    context.append("\nMISSING VALUES")

    context.append(
        data.isna().sum().to_string()
    )

    context.append("\nDUPLICATE ROWS")

    context.append(
        str(data.duplicated().sum())
    )

    # Numerical summary
    numeric_data = data.select_dtypes(
        include="number"
    )

    context.append("\nNUMERICAL SUMMARY")

    if not numeric_data.empty:

        context.append(
            numeric_data.describe()
            .round(2)
            .to_string()
        )

    else:

        context.append("No numerical columns available.")

    # Categorical summary
    categorical_columns = [
        column
        for column in data.columns
        if (
            pd.api.types.is_object_dtype(data[column])
            or pd.api.types.is_string_dtype(data[column])
            or isinstance(data[column].dtype, pd.CategoricalDtype)
        )
    ]

    context.append("\nCATEGORICAL SUMMARIES")

    for column in categorical_columns[:15]:

        values = (
            data[column]
            .fillna("Missing")
            .astype(str)
            .value_counts()
            .head(10)
        )

        context.append(
            f"\n{column}:\n{values.to_string()}"
        )

    # Grouped numerical summaries
    numeric_columns = numeric_data.columns.tolist()

    if numeric_columns and categorical_columns:

        context.append("\nGROUPED NUMERICAL SUMMARIES")

        for category in categorical_columns[:5]:

            for numeric in numeric_columns[:5]:

                try:

                    grouped = (
                        data.groupby(
                            category,
                            dropna=False,
                            observed=True
                        )[numeric]
                        .sum()
                        .sort_values(ascending=False)
                        .head(10)
                    )

                    context.append(
                        f"\n{numeric} grouped by {category}:\n"
                        f"{grouped.to_string()}"
                    )

                except Exception:
                    continue

    # Limit prompt size
    return "\n".join(context)[:25000]


# Reset chat if dataset changes
if st.session_state.chat_dataset_hash != dataset_hash:

    st.session_state.chat_dataset_hash = dataset_hash
    st.session_state.dataset_chat_history = []
    st.session_state.dataset_chat_context = (
        create_dataset_context(df)
    )
    st.session_state.chat_model_used = None

    st.info(
        "Dataset changed. A new conversation has been started."
    )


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


# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Records",
    f"{len(df):,}"
)

col2.metric(
    "Total Columns",
    f"{df.shape[1]:,}"
)

col3.metric(
    "Missing Values",
    f"{df.isna().sum().sum():,}"
)

col4.metric(
    "Duplicate Rows",
    f"{df.duplicated().sum():,}"
)

if gemini_connected:
    st.success("Gemini AI is connected and ready.")
else:
    st.error(
        "Gemini connection failed. Check your API key "
        "in .streamlit/secrets.toml."
    )

with st.expander("📋 Preview Dataset"):

    st.dataframe(
        df.head(15),
        use_container_width=True,
        hide_index=True
    )

with st.expander("🧾 View Dataset Context"):

    st.text(st.session_state.dataset_chat_context)


# --------------------------------------------------
# SUGGESTED QUESTIONS
# --------------------------------------------------

st.divider()

st.subheader("💡 Suggested Questions")

examples = [
    "What are the most important insights in this dataset?",
    "Which category has the highest sales?",
    "Which region generates the highest profit?",
    "What are the main data quality issues?",
    "Which products have the lowest profitability?",
    "What recommendations can improve business performance?"
]

selected_question = None

question_columns = st.columns(3)

for index, example in enumerate(examples):

    with question_columns[index % 3]:

        if st.button(
            example,
            key=f"dataset_example_{index}",
            use_container_width=True
        ):

            selected_question = example


# --------------------------------------------------
# GEMINI QUESTION FUNCTION
# --------------------------------------------------

def ask_gemini(question, history, dataset_context):

    conversation = []

    # Include previous messages for follow-up questions
    for message in history[-10:]:

        conversation.append(
            f"{message['role'].upper()}: {message['content']}"
        )

    conversation_text = "\n\n".join(conversation)

    prompt = f"""
You are a professional data analyst and business
intelligence assistant.

Your job is to answer questions about the user's dataset.

DATASET CONTEXT:
{dataset_context}

PREVIOUS CONVERSATION:
{conversation_text}

CURRENT USER QUESTION:
{question}

INSTRUCTIONS:

1. Answer using the supplied dataset context.
2. Use actual values and statistics where available.
3. Explain calculations in simple language.
4. Use previous conversation context for follow-up questions.
5. Do not invent figures, facts or relationships.
6. If information is insufficient, explain the limitation.
7. The dataset context is a summary, not every individual record.
8. Never claim that you inspected every individual row.
9. Distinguish observed facts from possible explanations.
10. Format answers with headings, bullet points and tables when useful.
11. Keep answers clear, professional and beginner-friendly.
"""

    models_to_try = [
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash"
    ]

    last_error = None

    for model_name in models_to_try:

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

    raise Exception(
        f"Both Gemini models failed. Details: {last_error}"
    )


# --------------------------------------------------
# CONVERSATION DISPLAY
# --------------------------------------------------

st.divider()

st.subheader("🤖 Dataset Conversation")

st.caption(
    f"Messages in this conversation: "
    f"{len(st.session_state.dataset_chat_history)}"
)

for message in st.session_state.dataset_chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("model"):

            st.caption(
                f"Generated using: {message['model']}"
            )


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

typed_question = st.chat_input(
    "Ask something about your dataset..."
)

user_question = selected_question or typed_question

if user_question:

    if not gemini_connected:

        st.error(
            "Gemini is unavailable. Please check your API key."
        )

    else:

        previous_history = (
            st.session_state.dataset_chat_history.copy()
        )

        st.session_state.dataset_chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):

            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Gemini is analyzing your question..."
            ):

                try:

                    answer, model_used = ask_gemini(
                        user_question,
                        previous_history,
                        st.session_state.dataset_chat_context
                    )

                    st.markdown(answer)

                    st.caption(
                        f"Generated using: {model_used}"
                    )

                    st.session_state.dataset_chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "model": model_used
                    })

                    st.session_state.chat_model_used = model_used

                except Exception as error:

                    st.error(
                        f"Gemini request failed: {error}"
                    )

                    # Remove unanswered user message
                    st.session_state.dataset_chat_history.pop()


# --------------------------------------------------
# CHAT MANAGEMENT
# --------------------------------------------------

st.divider()

st.subheader("⚙️ Chat Management")

col1, col2 = st.columns(2)

with col1:

    if st.session_state.dataset_chat_history:

        chat_export = []

        for message in st.session_state.dataset_chat_history:

            role = message["role"].upper()

            chat_export.append(
                f"{role}:\n{message['content']}\n"
            )

        st.download_button(
            "📥 Download Conversation",
            data="\n".join(chat_export),
            file_name="AI_Dataset_Chat.txt",
            mime="text/plain",
            use_container_width=True
        )

    else:

        st.button(
            "📥 Download Conversation",
            disabled=True,
            use_container_width=True
        )

with col2:

    if st.button(
        "🗑️ Clear Chat History",
        use_container_width=True
    ):

        st.session_state.dataset_chat_history = []
        st.session_state.chat_model_used = None

        st.rerun()


# --------------------------------------------------
# PRIVACY NOTICE
# --------------------------------------------------

st.divider()

st.info(
    "Privacy notice: Dataset summaries, column names, statistics "
    "and selected categorical values are sent to Google Gemini "
    "when you ask a question. Avoid uploading confidential "
    "or sensitive information."
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Data Analytics Platform | "
    "Intelligent Dataset Conversation"
)
