# Arabic Sentiment Analysis 🇸🇦

A beginner-friendly NLP and data analytics project that classifies Arabic customer reviews into **positive**, **negative**, and **neutral** sentiments.

## What this project does
- Normalizes Arabic text (diacritics, common letter variants, punctuation).
- Converts reviews into TF-IDF word and character features.
- Trains a Linear Support Vector Classifier (Linear SVM).
- Reports held-out test metrics.
- Provides a Streamlit dashboard to classify a review and explore the sample dataset.

## Tech stack
Python · Pandas · Scikit-learn · TF-IDF · Linear SVM · Streamlit · Matplotlib

## Project structure
```text
arabic-sentiment-analysis/
├── app.py
├── train_model.py
├── data/
│   └── reviews.csv
├── src/
│   ├── __init__.py
│   └── preprocessing.py
├── requirements.txt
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

## Dataset and limitations
The included 60 Arabic reviews are **synthetic examples created for learning**. They are not a representative real-world benchmark. The small dataset is intended to demonstrate the workflow, not to claim strong generalization. Sentiment analysis can be difficult with dialect, sarcasm, negation, and context.

For a stronger project, replace the sample with a larger, human-labelled Arabic reviews dataset and evaluate on a carefully separated test set.

## Future improvements
- Add a larger public Arabic reviews dataset.
- Compare Logistic Regression, Naive Bayes, and Linear SVM.
- Add a confusion matrix and cross-validation.
- Support CSV upload and batch predictions.
