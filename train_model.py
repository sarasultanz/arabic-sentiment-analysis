from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import clean_arabic

DATA_PATH = Path("data/reviews.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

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
print(classification_report(y_test, predictions, zero_division=0))

joblib.dump(model, MODEL_DIR / "arabic_sentiment_model.joblib")
print("Saved model to models/arabic_sentiment_model.joblib")
