from collections import Counter
from pathlib import Path

import arabic_reshaper
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from bidi.algorithm import get_display
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from wordcloud import WordCloud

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

ARABIC_STOP_WORDS = {
    "في", "من", "على", "الى", "إلى", "عن", "مع", "هذا", "هذه", "ذلك",
    "التي", "الذي", "كان", "كانت", "يكون", "تكون", "هو", "هي", "هم",
    "نحن", "انا", "أنت", "انت", "كل", "شيء", "جدا", "فقط", "بعد",
    "قبل", "عند", "ثم", "حيث", "كما", "لكن", "اذا", "إذا", "ان", "أن",
    "او", "أو", "و", "ب", "ل", "تم", "هناك", "الذي", "التي",
}

ARABIC_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
]


def find_arabic_font():
    """Find a system font with Arabic glyph support."""
    for font_path in ARABIC_FONT_CANDIDATES:
        if Path(font_path).exists():
            return font_path
    return None


def build_arabic_wordcloud(texts, colormap):
    """Build a word cloud after Arabic normalization and RTL text shaping."""
    frequencies = Counter()

    for review in texts.dropna().astype(str):
        for token in clean_arabic(review).split():
            if len(token) > 1 and token not in ARABIC_STOP_WORDS:
                frequencies[token] += 1

    if not frequencies:
        return None

    # Reshape Arabic letters and apply right-to-left display order for Pillow.
    display_frequencies = {
        get_display(arabic_reshaper.reshape(word)): count
        for word, count in frequencies.items()
    }
    font_path = find_arabic_font()
    if font_path is None:
        raise FileNotFoundError(
            "No Arabic-compatible font was found. Install Noto Sans Arabic or DejaVu Sans."
        )

    return WordCloud(
        font_path=font_path,
        width=1000,
        height=600,
        background_color="white",
        colormap=colormap,
        max_words=80,
        collocations=False,
        prefer_horizontal=0.9,
        random_state=42,
    ).generate_from_frequencies(display_frequencies)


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
    st.subheader("Word Cloud – الكلمات الأكثر تكرارًا")
    st.caption(
        "تُعرض الكلمات الأكثر تكرارًا في المراجعات الإيجابية والسلبية بعد تنظيف النصوص العربية. "
        "تم الإبقاء على كلمات النفي مثل «لا» لأنها قد تغيّر معنى المراجعة."
    )

    positive_col, negative_col = st.columns(2)
    try:
        with positive_col:
            st.markdown("#### المراجعات الإيجابية")
            positive_cloud = build_arabic_wordcloud(
                reviews.loc[reviews["sentiment"] == "positive", "review"],
                colormap="Greens",
            )
            if positive_cloud is not None:
                positive_figure, positive_axis = plt.subplots(figsize=(7, 4))
                positive_axis.imshow(positive_cloud, interpolation="bilinear")
                positive_axis.axis("off")
                st.pyplot(positive_figure, use_container_width=True)
                plt.close(positive_figure)
            else:
                st.info("لا توجد كلمات كافية لإنشاء Word Cloud.")

        with negative_col:
            st.markdown("#### المراجعات السلبية")
            negative_cloud = build_arabic_wordcloud(
                reviews.loc[reviews["sentiment"] == "negative", "review"],
                colormap="Reds",
            )
            if negative_cloud is not None:
                negative_figure, negative_axis = plt.subplots(figsize=(7, 4))
                negative_axis.imshow(negative_cloud, interpolation="bilinear")
                negative_axis.axis("off")
                st.pyplot(negative_figure, use_container_width=True)
                plt.close(negative_figure)
            else:
                st.info("لا توجد كلمات كافية لإنشاء Word Cloud.")
    except FileNotFoundError as error:
        st.warning(str(error))
        st.caption(
            "For Streamlit Community Cloud, the repository includes packages.txt "
            "to install Arabic-capable fonts during deployment."
        )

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
