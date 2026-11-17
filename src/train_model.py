import pickle
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def cleancode(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "data"
    DATA_DIR.mkdir(exist_ok=True)

    dataset_path = DATA_DIR / "IMDB Dataset.csv"
    model_path = DATA_DIR / "sentiment_model.pkl"
    vectorizer_path = DATA_DIR / "vectorizer.pkl"

    print("Loading dataset...")
    df = pd.read_csv(dataset_path)

    print("Cleaning text...")
    df["cleaned_review"] = df["review"].apply(cleancode)

    print("Vectorizing...")
    vectorizer = TfidfVectorizer(max_features=5000)
    x = vectorizer.fit_transform(df["cleaned_review"])
    y = df["sentiment"]

    print("Splitting dataset...")
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    print("Training model...")
    model = LogisticRegression()
    model.fit(x_train, y_train)

    print("Saving model and vectorizer...")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)

    print("Done! Model saved to data/sentiment_model.pkl and data/vectorizer.pkl.")
