import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load review dataset
df = pd.read_csv("reviews.csv")

# Display reviews
print("Amazon Product Reviews:")
print(df)

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Count positive and negative reviews
print("\nSentiment Count:")
print(df["Sentiment"].value_counts())

# Text Cleaning

import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text.strip()

df["Cleaned_Review"] = df["Review"].apply(clean_text)

print("\nCleaned Reviews:")
print(df[["Review", "Cleaned_Review"]])

# Convert text into numerical features

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["Cleaned_Review"])

print("\nTF-IDF Features:")
print(X.toarray())

print("\nFeature Names:")
print(vectorizer.get_feature_names_out())

# Split dataset into training and testing

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

y = df["Sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Train Machine Learning model
model = LogisticRegression()

model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Display accuracy
print("\nModel Accuracy:")
print(accuracy_score(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))