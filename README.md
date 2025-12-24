Customer Support Ticket Auto-Triage



What is this project?

This project is an AI/ML system that automatically classifies customer support tickets into different categories like billing issues, technical problems, bug reports, etc.
Instead of a human reading every ticket, the machine learning model reads the ticket text and predicts the correct category.


Why is this useful?

Saves time for support teams
Reduces manual work
Faster ticket routing
Improves customer support efficiency
Ticket Categories


The model predicts one of the following categories:
Bug Report
Feature Request
Technical Issue
Billing Inquiry
Account Management

How does it work? (Simple Flow)

Customer writes a ticket (subject + description)
Text is cleaned (remove unwanted words and symbols)
Text is converted into numbers using TF-IDF
Machine learning model predicts the category
Result is returned through an API
Machine Learning Used

Text Cleaning: NLTK

Feature Extraction: TF-IDF

Model: Logistic Regression

The model is trained on a small sample dataset for demonstration purposes.

API Information
The model is deployed using FastAPI so predictions can be made in real time.

API Home
GET /

Response:

{
  "message": "Support Ticket Auto-Triage API is running"
}

Predict Ticket Category
POST /predict

Request:

{
  "subject": "Payment failed",
  "description": "Money deducted but order not placed"
}


Response:

{
  "predicted_category": "Billing Inquiry"
}

API Documentation

After running the server, open this link in your browser:

http://127.0.0.1:8000/docs


This page allows you to test the API directly.

Project Structure
support-ticket-auto-triage/
├── api/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── src/
├── README.md
└── requirements.txt

How to Run the Project
Step 1: Activate virtual environment
venv\Scripts\activate

Step 2: Install dependencies
pip install -r requirements.txt

Step 3: Run ML pipeline
python src/data_preprocessing.py
python src/feature_engineering.py
python src/train_model.py
python src/evaluate_model.py

Step 4: Run API
uvicorn api.app:app --reload

Technologies Used

Python
pandas, numpy
scikit-learn
NLTK
FastAPI
Uvicorn

Notes
This project uses a small dataset for learning and demonstration.
The same pipeline can be used with large real-world datasets.


Author
Raveendra Siraparapu

