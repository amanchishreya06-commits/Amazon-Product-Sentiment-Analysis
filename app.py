
import streamlit as st
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("reviews.csv")

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text.strip()

df["Cleaned_Review"] = df["Review"].apply(clean_text)

# Convert text into numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["Cleaned_Review"])

y = df["Sentiment"]

# Train model
model = LogisticRegression()
model.fit(X, y)

# Streamlit application
st.title("Amazon Product Review Sentiment Analysis")

st.write("Enter a product review to predict its sentiment.")

review = st.text_area("Enter your review:")

if st.button("Analyze Sentiment"):
    if review.strip():
        cleaned_review = clean_text(review)
        review_vector = vectorizer.transform([cleaned_review])
        prediction = model.predict(review_vector)[0]

        st.subheader("Prediction:")
        st.success(prediction)
    else:
        st.warning("Please enter a review.")
