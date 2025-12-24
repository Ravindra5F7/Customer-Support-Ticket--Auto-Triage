import time
import pandas as pd
import joblib
from sklearn.metrics import classification_report, accuracy_score


def evaluate_model():
    # Load data
    df = pd.read_csv("data/processed/clean_tickets.csv")
    X_text = df['clean_text']
    y_true = df['Category']

    # Load model & vectorizer
    model = joblib.load("models/ticket_classifier.pkl")
    tfidf = joblib.load("models/tfidf_vectorizer.pkl")

    # Vectorize text
    X = tfidf.transform(X_text)

    # Measure latency
    start_time = time.time()
    y_pred = model.predict(X)
    end_time = time.time()

    latency = (end_time - start_time) / X.shape[0]


    # Metrics
    print("✅ Model Evaluation Results")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, zero_division=0))

    print(f"⏱ Average Latency per ticket: {latency:.6f} seconds")


if __name__ == "__main__":
    evaluate_model()
