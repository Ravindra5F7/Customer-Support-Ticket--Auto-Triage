import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources (run once)
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    """
    Cleans input text by:
    - Lowercasing
    - Removing special characters and numbers
    - Removing stopwords
    - Lemmatization
    """
    if pd.isna(text):
        return ""

    # Lowercase
    text = text.lower()

    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # Tokenization and stopword removal
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return " ".join(words)


def preprocess_data(input_path, output_path):
    """
    Loads raw data, cleans text, and saves processed data
    """
    df = pd.read_csv(input_path)

    # Fill missing values
    df['Subject'] = df['Subject'].fillna("")
    df['Description'] = df['Description'].fillna("")

    # Combine Subject and Description
    df['text'] = df['Subject'] + " " + df['Description']

    # Clean text
    df['clean_text'] = df['text'].apply(clean_text)

    # Keep required columns only
    final_df = df[['clean_text', 'Category']]

    # Save processed data
    final_df.to_csv(output_path, index=False)

    print("✅ Data preprocessing completed successfully!")


if __name__ == "__main__":
    preprocess_data(
        input_path="data/raw/tickets.csv",
        output_path="data/processed/clean_tickets.csv"
    )
