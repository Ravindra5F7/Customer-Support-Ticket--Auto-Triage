from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Create FastAPI app
app = FastAPI(
    title="Support Ticket Auto-Triage API",
    description="AI-powered API to classify customer support tickets",
    version="1.0"
)

# Load model and vectorizer
model = joblib.load("models/ticket_classifier.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")


# Input schema (this creates automatic docs)
class TicketInput(BaseModel):
    subject: str
    description: str


@app.get("/")
def home():
    return {"message": "Support Ticket Auto-Triage API is running"}


@app.post("/predict")
def predict_ticket(ticket: TicketInput):
    # Combine text
    text = ticket.subject + " " + ticket.description

    # Vectorize
    X = tfidf.transform([text])

    # Predict
    prediction = model.predict(X)[0]

    return {
        "predicted_category": prediction
    }
