
import streamlit as st
import pandas as pd


def load_dataset(uploaded_file):
    """Read and store the uploaded dataset."""

    if uploaded_file is None:
        return None

    try:
        if uploaded_file.name.lower().endswith(".csv"):
            try:
                df = pd.read_csv(
                    uploaded_file,
                    encoding="utf-8"
                )
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(
                    uploaded_file,
                    encoding="latin1"
                )
        else:
            df = pd.read_excel(uploaded_file)

        st.session_state["shared_dataset"] = df
        st.session_state["dataset_filename"] = uploaded_file.name

        return df

    except Exception as error:
        st.error(f"Unable to load dataset: {error}")
        return None


def get_dataset():
    """Return the currently shared dataset."""

    return st.session_state.get("shared_dataset")


def get_dataset_name():
    """Return the uploaded dataset filename."""

    return st.session_state.get("dataset_filename", "")


def clear_dataset():
    """Clear the shared dataset."""

    st.session_state.pop("shared_dataset", None)
    st.session_state.pop("dataset_filename", None)
