from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.preprocessing import clean_arabic

st.set_page_config(page_title="Arabic Sentiment Analyzer", page_icon="💬", layout="wide")
st.title("💬 Arabic Sentiment Analysis")
st.caption("A small NLP + Data Analytics project built with Python")

MODEL_PATH = Path("models/arabic_sentiment_model.joblib")
DATA_PATH = Path("data/reviews.csv")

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

    st.subheader("عينة من البيانات")
    st.dataframe(reviews, use_container_width=True)
