from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

from src.preprocessing import clean_arabic

st.set_page_config(page_title="Arabic Sentiment Analyzer", page_icon="💬", layout="wide")
st.title("💬 Arabic Sentiment Analysis")
st.caption("A small NLP + Data Analytics project built with Python")

MODEL_PATH = Path("models/arabic_sentiment_model.joblib")
DATA_PATH = Path("data/reviews.csv")
CLASS_ORDER = ["negative", "neutral", "positive"]

LABELS = {
    "positive": "إيجابية 😊",
    "negative": "سلبية 🙁",
    "neutral": "محايدة 😐",
}

if not MODEL_PATH.exists():
    st.warning("Model not found. Run `python train_model.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

tab_predict, tab_analytics = st.tabs(["تحليل مراجعة", "لوحة تحليل البيانات"])

with tab_predict:
    review = st.text_area(
        "اكتبي المراجعة باللغة العربية",
        placeholder="مثال: الخدمة ممتازة والتوصيل سريع",
    )
    if st.button("حلّل المراجعة", type="primary"):
        if review.strip():
            prediction = model.predict([clean_arabic(review)])[0]
            st.success(f"النتيجة: {LABELS[prediction]}")
        else:
            st.info("اكتبي مراجعة أولاً.")

with tab_analytics:
    reviews = pd.read_csv(DATA_PATH)
    counts = reviews["sentiment"].value_counts().reindex(
        ["positive", "neutral", "negative"], fill_value=0
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("إجمالي المراجعات", len(reviews))
    col2.metric("إيجابية", int(counts["positive"]))
    col3.metric("سلبية", int(counts["negative"]))

    figure, axis = plt.subplots()
    axis.bar(["Positive", "Neutral", "Negative"], counts.values)
    axis.set_ylabel("Number of reviews")
    axis.set_title("Sentiment Distribution")
    st.pyplot(figure)
    plt.close(figure)

    st.divider()
    st.subheader("Confusion Matrix")
    st.caption(
        "Evaluation on the same stratified 25% hold-out test split used during training. "
        "Rows show actual labels; columns show predicted labels."
    )

    clean_reviews = reviews["review"].apply(clean_arabic)
    _, x_test, _, y_test = train_test_split(
        clean_reviews,
        reviews["sentiment"],
        test_size=0.25,
        random_state=42,
        stratify=reviews["sentiment"],
    )
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions, labels=CLASS_ORDER)

    matrix_figure, matrix_axis = plt.subplots(figsize=(7, 5))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Negative", "Neutral", "Positive"],
    )
    display.plot(ax=matrix_axis, values_format="d", colorbar=False)
    matrix_axis.set_title("Arabic Sentiment Classification")
    st.pyplot(matrix_figure)
    plt.close(matrix_figure)

    matrix_table = pd.DataFrame(
        matrix,
        index=["Actual Negative", "Actual Neutral", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Neutral", "Predicted Positive"],
    )
    st.dataframe(matrix_table, use_container_width=True)

    accuracy = accuracy_score(y_test, predictions)
    st.metric("Hold-out Accuracy", f"{accuracy:.1%}")

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_ORDER,
        target_names=["Negative", "Neutral", "Positive"],
        output_dict=True,
        zero_division=0,
    )
    report_table = pd.DataFrame(report).transpose().loc[
        ["Negative", "Neutral", "Positive"],
        ["precision", "recall", "f1-score", "support"],
    ]
    st.subheader("Classification Report")
    st.dataframe(report_table, use_container_width=True)

    st.info(
        "This project currently uses a small synthetic sample dataset. "
        "The evaluation is for demonstration and should not be treated as "
        "a reliable estimate of real-world performance."
    )

    st.subheader("عينة من البيانات")
    st.dataframe(reviews, use_container_width=True)
