from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import clean_arabic

CLASS_ORDER = ["negative", "neutral", "positive"]
DEFAULT_DATA_PATH = Path("data/reviews.csv")
DEFAULT_MODEL_PATH = Path("models/arabic_sentiment_model.joblib")


def build_model() -> Pipeline:
    """Create the TF-IDF + Linear SVM sentiment classifier."""
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                analyzer="word",
                                ngram_range=(1, 2),
                                max_features=5000,
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char",
                                ngram_range=(2, 5),
                                max_features=8000,
                            ),
                        ),
                    ]
                ),
            ),
            ("classifier", LinearSVC(class_weight="balanced", random_state=42)),
        ]
    )


def train_and_save_model(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
):
    """Train, evaluate on a hold-out split, save, and return model results."""
    if not data_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {data_path}")

    reviews = pd.read_csv(data_path).dropna(subset=["review", "sentiment"])
    if reviews.empty:
        raise ValueError("The training dataset has no labelled reviews.")

    unknown_labels = set(reviews["sentiment"].unique()) - set(CLASS_ORDER)
    if unknown_labels:
        raise ValueError(f"Unknown sentiment labels: {sorted(unknown_labels)}")

    clean_reviews = reviews["review"].apply(clean_arabic)
    x_train, x_test, y_train, y_test = train_test_split(
        clean_reviews,
        reviews["sentiment"],
        test_size=0.25,
        random_state=42,
        stratify=reviews["sentiment"],
    )

    model = build_model()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model, y_test, predictions


def load_or_train_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    data_path: Path = DEFAULT_DATA_PATH,
):
    """Load a saved model, or train one automatically on first app startup."""
    if model_path.exists():
        return joblib.load(model_path)

    model, _, _ = train_and_save_model(data_path=data_path, model_path=model_path)
    return model
