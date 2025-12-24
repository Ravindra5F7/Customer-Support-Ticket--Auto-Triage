import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score


def train_ticket_classifier():
    # Load processed data
    df = pd.read_csv("data/processed/clean_tickets.csv")

    X_text = df['clean_text']
    y = df['Category']

    # Load TF-IDF vectorizer
    tfidf = joblib.load("models/tfidf_vectorizer.pkl")
    X = tfidf.transform(X_text)

    # Train on full dataset (small data handling)
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    # Predict on same data (demo purpose)
    y_pred = model.predict(X)

    print("✅ Model Training Completed (Full Data)")
    print("Accuracy:", accuracy_score(y, y_pred))
    print("\nClassification Report:\n")
    print(classification_report(y, y_pred, zero_division=0))

    # Save model
    joblib.dump(model, "models/ticket_classifier.pkl")
    print("✅ Model saved as models/ticket_classifier.pkl")


if __name__ == "__main__":
    train_ticket_classifier()
