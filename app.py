"""Streamlit interface for the LLM-as-a-Judge evaluation harness."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from evaluation import calculate_metrics
from judge import JudgeError, demo_evaluation, evaluate_with_ollama

DATA_PATH = Path(__file__).parent / "data" / "sample_answers.csv"

st.set_page_config(page_title="LLM-as-a-Judge", page_icon="🧑‍⚖️", layout="wide")
st.title("LLM-as-a-Judge Evaluation Harness")
st.caption("Compare local LLM grading with human reference scores using a consistent rubric.")

with st.sidebar:
    st.header("Evaluation settings")
    mode = st.radio("Judge mode", ["Demo (no model required)", "Ollama (local model)"])
    model = st.text_input("Ollama model", value="llama3.2", disabled=mode.startswith("Demo"))
    st.markdown("---")
    st.caption("Rubric: Correctness · Relevance · Completeness · Clarity")

tab_grade, tab_compare = st.tabs(["Grade an answer", "Compare against human grades"])

with tab_grade:
    question = st.text_area(
        "Technical question",
        "What is the difference between a list and a tuple in Python?",
    )
    answer = st.text_area(
        "Student answer",
        "A list is mutable, so its items can be changed. A tuple is immutable after creation.",
    )
    human_score = st.slider("Human reference score (0–5)", min_value=0, max_value=5, value=4)

    if mode.startswith("Demo"):
        st.info("Demo mode shows a fixed illustrative result; it does not grade the text above. Select Ollama mode for an actual model evaluation.")

    button_label = "Show illustrative demo" if mode.startswith("Demo") else "Evaluate answer"
    if st.button(button_label, type="primary"):
        try:
            result = (
                demo_evaluation(question, answer)
                if mode.startswith("Demo")
                else evaluate_with_ollama(question, answer, model=model)
            )
            left, right = st.columns(2)
            left.metric("AI overall score", f"{result['overall_score']:.1f}/5")
            right.metric("Human reference score", f"{human_score}/5")
            st.subheader("Rubric breakdown")
            st.bar_chart(pd.Series(result["scores"], name="Score"))
            st.write("**Feedback:**", result["feedback"])
            st.caption(f"Judge: {result['model']}")
        except JudgeError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Unexpected evaluation error: {exc}")

with tab_compare:
    st.write("Load the included synthetic dataset or upload your own CSV.")
    uploaded = st.file_uploader(
        "CSV with human_score and ai_score columns",
        type="csv",
    )
    try:
        data = pd.read_csv(uploaded) if uploaded else pd.read_csv(DATA_PATH)
        required = {"human_score", "ai_score"}
        if not required.issubset(data.columns):
            st.error("CSV must include human_score and ai_score columns.")
        else:
            st.dataframe(data, use_container_width=True)
            metrics = calculate_metrics(data["human_score"], data["ai_score"])
            c1, c2, c3 = st.columns(3)
            kappa = metrics["weighted_kappa"]
            spearman = metrics["spearman"]
            c1.metric("Weighted Cohen's κ", f"{kappa:.3f}" if kappa is not None else "N/A")
            c2.metric("Spearman correlation", f"{spearman:.3f}" if spearman is not None else "N/A")
            c3.metric("Mean absolute error", f"{metrics['mae']:.3f}")
            st.caption(
                "Synthetic sample values demonstrate the workflow; they are not evidence "
                "of real-world judge performance. N/A means the statistic is undefined "
                "for this dataset."
            )
    except (ValueError, OSError) as exc:
        st.error(f"Could not evaluate this CSV: {exc}")
