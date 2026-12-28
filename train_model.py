from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import clean_arabic

DATA_PATH = Path("data/reviews.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
CLASS_ORDER = ["negative", "neutral", "positive"]

reviews = pd.read_csv(DATA_PATH).dropna(subset=["review", "sentiment"])
reviews["clean_review"] = reviews["review"].apply(clean_arabic)

x_train, x_test, y_train, y_test = train_test_split(
    reviews["clean_review"],
    reviews["sentiment"],
    test_size=0.25,
    random_state=42,
    stratify=reviews["sentiment"],
)

model = Pipeline(
    [
        (
            "features",
            FeatureUnion(
                [
                    (
                        "word",
                        TfidfVectorizer(
                            analyzer="word", ngram_range=(1, 2), max_features=5000
                        ),
                    ),
                    (
                        "char",
                        TfidfVectorizer(
                            analyzer="char", ngram_range=(2, 5), max_features=8000
                        ),
                    ),
                ]
            ),
        ),
        ("classifier", LinearSVC(class_weight="balanced", random_state=42)),
    ]
)

model.fit(x_train, y_train)
predictions = model.predict(x_test)

print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=CLASS_ORDER,
        target_names=CLASS_ORDER,
        zero_division=0,
    )
)

matrix = confusion_matrix(y_test, predictions, labels=CLASS_ORDER)
matrix_df = pd.DataFrame(
    matrix,
    index=[f"Actual {label}" for label in CLASS_ORDER],
    columns=[f"Predicted {label}" for label in CLASS_ORDER],
)
print("\nConfusion Matrix (rows = actual, columns = predicted):")
print(matrix_df)

joblib.dump(model, MODEL_DIR / "arabic_sentiment_model.joblib")
print("\nSaved model to models/arabic_sentiment_model.joblib")
