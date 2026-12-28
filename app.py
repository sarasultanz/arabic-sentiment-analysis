from collections import Counter
import hashlib
import io
from pathlib import Path

import arabic_reshaper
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

from src.model import load_or_train_model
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


def read_uploaded_csv(uploaded_file):
    """Read a CSV file using common Arabic-compatible encodings."""
    file_bytes = uploaded_file.getvalue()
    last_decode_error = None

    for encoding in ("utf-8-sig", "utf-8", "cp1256"):
        try:
            try:
                frame = pd.read_csv(
                    io.BytesIO(file_bytes),
                    encoding=encoding,
                    sep=None,
                    engine="python",
                )
            except pd.errors.ParserError:
                # Fall back to the standard comma delimiter when sniffing fails.
                frame = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
            return frame, encoding
        except UnicodeDecodeError as error:
            last_decode_error = error

    raise ValueError(
        "تعذر قراءة ترميز الملف. احفظيه بصيغة UTF-8 أو CSV UTF-8 ثم أعيدي رفعه."
    ) from last_decode_error


@st.cache_resource(show_spinner="جارٍ تجهيز نموذج تحليل المشاعر لأول تشغيل...")
def get_sentiment_model():
    """Load the model, training it automatically if no saved artifact exists."""
    return load_or_train_model(model_path=MODEL_PATH, data_path=DATA_PATH)


try:
    model = get_sentiment_model()
except Exception as error:
    st.error("تعذر تجهيز نموذج تحليل المشاعر.")
    st.exception(error)
    st.stop()

tab_predict, tab_batch, tab_analytics = st.tabs(
    ["تحليل مراجعة", "تحليل ملف CSV", "لوحة تحليل البيانات"]
)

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

with tab_batch:
    st.subheader("تحليل مئات المراجعات دفعة واحدة")
    st.write(
        "ارفعي ملف CSV يحتوي على عمود للمراجعات، واختاري العمود المناسب. "
        "سيضيف النظام تصنيف المشاعر لكل صف ويتيح تنزيل النتائج."
    )
    st.caption(
        "يدعم ملفات CSV بترميز UTF-8 وWindows-1256، وحجمًا أقصى 20 MB. "
        "يمكن أن يحتوي الملف على أعمدة إضافية وسيتم الاحتفاظ بها."
    )
    st.warning(
        "تنبيه خصوصية: التطبيق عام. لا ترفعي بيانات شخصية أو سرية. "
        "يُعالج الملف داخل جلسة التطبيق ولا يضاف إلى مستودع GitHub."
    )

    uploaded_file = st.file_uploader(
        "ارفعي ملف المراجعات بصيغة CSV",
        type=["csv"],
        key="batch_csv_uploader",
    )

    if uploaded_file is not None:
        raw_file = uploaded_file.getvalue()
        file_fingerprint = hashlib.sha256(raw_file).hexdigest()

        if len(raw_file) > 20 * 1024 * 1024:
            st.error("حجم الملف أكبر من 20 MB. قلّصي حجم الملف ثم أعيدي رفعه.")
        else:
            try:
                uploaded_reviews, detected_encoding = read_uploaded_csv(uploaded_file)
            except (ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
                st.error(f"تعذر قراءة ملف CSV: {error}")
                uploaded_reviews = None

            if uploaded_reviews is not None:
                if uploaded_reviews.empty or len(uploaded_reviews.columns) == 0:
                    st.warning("الملف لا يحتوي على صفوف أو أعمدة قابلة للقراءة.")
                else:
                    st.success(
                        f"تمت قراءة الملف: {uploaded_file.name} "
                        f"({len(uploaded_reviews):,} صف، ترميز {detected_encoding})"
                    )

                    column_names = [str(column) for column in uploaded_reviews.columns]
                    original_columns = dict(zip(column_names, uploaded_reviews.columns))
                    common_review_names = {
                        "review", "reviews", "text", "review_text", "comment",
                        "feedback", "المراجعة", "المراجعات", "التعليق", "نص",
                    }
                    default_column_index = next(
                        (
                            index
                            for index, name in enumerate(column_names)
                            if name.strip().lower() in common_review_names
                        ),
                        0,
                    )
                    selected_column_name = st.selectbox(
                        "اختاري العمود الذي يحتوي على نص المراجعة",
                        options=column_names,
                        index=default_column_index,
                        key=f"batch_review_column_{file_fingerprint}",
                    )
                    selected_column = original_columns[selected_column_name]
                    st.dataframe(uploaded_reviews.head(5), use_container_width=True)

                    result_key = f"{file_fingerprint}:{selected_column_name}"
                    if st.button(
                        "حلّل جميع المراجعات",
                        type="primary",
                        key=f"run_batch_{file_fingerprint}_{selected_column_name}",
                    ):
                        review_texts = uploaded_reviews[selected_column].fillna("").astype(str)
                        non_empty_mask = review_texts.str.strip().ne("")
                        cleaned_texts = review_texts.loc[non_empty_mask].apply(clean_arabic)
                        usable_mask = cleaned_texts.str.len().gt(0)
                        usable_texts = cleaned_texts.loc[usable_mask]

                        if usable_texts.empty:
                            st.session_state.pop("batch_analysis", None)
                            st.error(
                                "لم أجد مراجعات نصية صالحة للتحليل في العمود المحدد."
                            )
                        else:
                            with st.spinner(
                                f"جارٍ تحليل {len(usable_texts):,} مراجعة..."
                            ):
                                batch_predictions = model.predict(usable_texts.tolist())

                            results = uploaded_reviews.copy()
                            results["predicted_sentiment"] = pd.NA
                            results["predicted_sentiment_ar"] = pd.NA
                            result_indices = usable_texts.index
                            arabic_predictions = {
                                "positive": "إيجابي",
                                "negative": "سلبي",
                                "neutral": "محايد",
                            }
                            results.loc[result_indices, "predicted_sentiment"] = batch_predictions
                            results.loc[result_indices, "predicted_sentiment_ar"] = [
                                arabic_predictions[label] for label in batch_predictions
                            ]

                            st.session_state["batch_analysis"] = {
                                "key": result_key,
                                "results": results,
                                "predictions": list(batch_predictions),
                                "skipped": len(uploaded_reviews) - len(usable_texts),
                                "filename": uploaded_file.name,
                            }

                    batch_state = st.session_state.get("batch_analysis")
                    if batch_state and batch_state.get("key") == result_key:
                        results = batch_state["results"]
                        prediction_series = pd.Series(batch_state["predictions"])
                        batch_counts = prediction_series.value_counts().reindex(
                            CLASS_ORDER, fill_value=0
                        )
                        skipped_rows = batch_state["skipped"]

                        st.divider()
                        st.subheader("نتائج التحليل")
                        metric1, metric2, metric3 = st.columns(3)
                        metric1.metric("المراجعات المصنفة", f"{len(prediction_series):,}")
                        metric2.metric("تم تجاهلها", f"{skipped_rows:,}")
                        metric3.metric("إجمالي صفوف الملف", f"{len(results):,}")

                        sentiment_cols = st.columns(3)
                        sentiment_cols[0].metric(
                            "إيجابية", f"{int(batch_counts['positive']):,}"
                        )
                        sentiment_cols[1].metric(
                            "محايدة", f"{int(batch_counts['neutral']):,}"
                        )
                        sentiment_cols[2].metric(
                            "سلبية", f"{int(batch_counts['negative']):,}"
                        )

                        batch_figure, batch_axis = plt.subplots()
                        batch_axis.bar(
                            ["Positive", "Neutral", "Negative"],
                            [
                                int(batch_counts["positive"]),
                                int(batch_counts["neutral"]),
                                int(batch_counts["negative"]),
                            ],
                        )
                        batch_axis.set_ylabel("Number of reviews")
                        batch_axis.set_title("Uploaded Reviews Sentiment Distribution")
                        st.pyplot(batch_figure)
                        plt.close(batch_figure)

                        st.subheader("معاينة النتائج")
                        st.dataframe(results.head(100), use_container_width=True)
                        csv_output = results.to_csv(index=False).encode("utf-8-sig")
                        st.download_button(
                            "تنزيل النتائج بصيغة CSV",
                            data=csv_output,
                            file_name="arabic_sentiment_results.csv",
                            mime="text/csv",
                            key=f"download_batch_{file_fingerprint}_{selected_column_name}",
                        )

                        st.info(
                            "التصنيفات تنبؤات آلية وليست تقييمًا بشريًا. "
                            "النموذج الحالي مدرّب على عينة تعليمية صغيرة ومصطنعة، "
                            "لذلك راجعي النتائج قبل استخدامها في قرارات فعلية."
                        )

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
