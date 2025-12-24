import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer


def vectorize_text(input_path, output_vectorizer_path):
    """
    Converts cleaned text into TF-IDF features
    """
    # Load processed data
    df = pd.read_csv(input_path)

    X_text = df['clean_text']
    y = df['Category']

    # TF-IDF Vectorizer
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )

    X_tfidf = tfidf.fit_transform(X_text)

    # Save vectorizer
    joblib.dump(tfidf, output_vectorizer_path)

    print("✅ TF-IDF vectorization completed!")
    print(f"Shape of feature matrix: {X_tfidf.shape}")

    return X_tfidf, y


if __name__ == "__main__":
    vectorize_text(
        input_path="data/processed/clean_tickets.csv",
        output_vectorizer_path="models/tfidf_vectorizer.pkl"
    )
