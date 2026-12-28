# Arabic Sentiment Analysis 🇸🇦

A beginner-friendly NLP and data analytics project that classifies Arabic customer reviews into **positive**, **negative**, and **neutral** sentiments.

## What this project does
- Normalizes Arabic text (diacritics, common letter variants, punctuation).
- Converts reviews into TF-IDF word and character features.
- Trains a Linear Support Vector Classifier (Linear SVM).
- Evaluates the model using accuracy, a classification report, and a confusion matrix.
- Visualizes frequent words in positive and negative reviews with Arabic-aware Word Clouds.
- Provides a Streamlit dashboard to classify a review, upload CSV files for batch analysis, and explore dataset and evaluation results.

## Tech stack
Python · Pandas · Scikit-learn · TF-IDF · Linear SVM · Streamlit · Matplotlib · WordCloud

## Project structure
```text
arabic-sentiment-analysis/
├── .github/
│   └── workflows/
│       └── ci.yml
├── .streamlit/
│   └── config.toml
├── app.py
├── train_model.py
├── data/
│   └── reviews.csv
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── preprocessing.py
├── tests/
│   └── test_preprocessing.py
├── requirements.txt
├── packages.txt
└── .gitignore
```

## Run locally
```bash
git clone https://github.com/sarasultanz/arabic-sentiment-analysis.git
cd arabic-sentiment-analysis
python -m venv .venv
```

Activate the environment, then install and run:
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

If `models/arabic_sentiment_model.joblib` is not present, the app trains the model automatically on first startup and saves it in the runtime's local storage. The model object is cached while the Streamlit process is running. Cloud instances can restart, so the model may need to be trained again after a restart; the generated model file is intentionally not committed to GitHub.

The Word Cloud uses `arabic-reshaper` and `python-bidi` to display connected Arabic letters in right-to-left order. It also needs an Arabic-capable font (Noto Sans Arabic or DejaVu Sans). The included `packages.txt` installs these fonts on Streamlit Community Cloud.

## Deploy to Streamlit Community Cloud
1. Open [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Select **Create app** and choose **Yup, I have an app**.
3. Set repository to `sarasultanz/arabic-sentiment-analysis`, branch to `main`, and main file path to `app.py`.
4. In **Advanced settings**, use Python **3.12** (the current Community Cloud default).
5. Deploy. The app trains its model automatically on its first start if the model file is not present.

Community Cloud rebuilds the app environment from `requirements.txt` and `packages.txt`. The repository is public, so do not upload private or sensitive review data to the public demo.

## Batch CSV format
Upload a CSV file with a column containing review text. The default column name `review` is detected automatically; otherwise, choose the correct column in the dashboard. Additional columns are retained in the downloaded results. A ready-to-use example is available at `data/upload_template.csv`.

## Dashboard features
- Single-review sentiment prediction.
- Batch CSV upload: select the review-text column, classify all valid rows, view sentiment counts and a chart, and download the enriched CSV results.
- Sentiment distribution chart.
- Separate Word Clouds for positive and negative reviews.
- Confusion matrix, hold-out accuracy, and per-class precision, recall, and F1-score.

## Automated checks
GitHub Actions runs on every push to `main` and on pull requests. It checks Python syntax, runs the Arabic text preprocessing unit tests, and trains/evaluates the model.

Run the unit tests locally with:
```bash
python -m unittest discover -s tests -v
```

## Understanding the confusion matrix
The matrix uses a fixed class order: **negative, neutral, positive**. Rows represent the actual class and columns represent the model prediction. Values on the main diagonal are correct predictions; off-diagonal values are classification errors.

## Dataset and limitations
The included 60 Arabic reviews are **synthetic examples created for learning**. They are not a representative real-world benchmark. The test split is small, so accuracy and per-class metrics can change noticeably with a different sample. The results demonstrate the evaluation workflow, not strong real-world generalization.

The Word Clouds summarize word frequency, not model importance or sentiment contribution. They may reflect the wording of this small sample rather than broader Arabic customer opinions. Negation words such as **لا** are intentionally retained because they can change a sentence's sentiment.

For a stronger project, replace the sample with a larger, human-labelled Arabic reviews dataset and evaluate on a carefully separated test set. Sentiment analysis can be difficult with dialect, sarcasm, negation, and context.

## Future improvements
- Replace the synthetic sample with a larger, human-labelled Arabic reviews dataset.
- Compare Logistic Regression, Naive Bayes, Linear SVM, and Arabic transformer models.
- Add cross-validation, error analysis, and dialect-aware preprocessing.
- Extend batch CSV analysis with filters and richer exports.
