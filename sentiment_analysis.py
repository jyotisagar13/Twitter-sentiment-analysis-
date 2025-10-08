# Import necessary libraries
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Download NLTK stopwords - you only need to do this once
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')

# --- 1. Load the Data ---
try:
    df = pd.read_csv('Twitter_Data.csv')
except FileNotFoundError:
    print("Error: 'Twitter_Data.csv' not found. Make sure the file is in the correct directory.")
    exit()


# --- 2. Data Cleaning and Preprocessing ---

# Drop rows with missing values, if any
df.dropna(inplace=True)

# Define a function for text preprocessing
def preprocess_text(text):
    """
    Cleans and preprocesses a single text string.
    """
    # Make text lowercase
    text = str(text).lower() # Added str() to handle potential non-string data
    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    # Remove mentions and hashtags
    text = re.sub(r'@\w+|#\w+', '', text)
    # Remove non-alphanumeric characters
    text = re.sub(r'[^a-z\s]', '', text)
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    text = ' '.join(word for word in text.split() if word not in stop_words)
    # Stemming (optional, can be useful)
    stemmer = PorterStemmer()
    text = ' '.join(stemmer.stem(word) for word in text.split())
    return text

# Apply the preprocessing function to the 'clean_text' column
df['processed_text'] = df['clean_text'].apply(preprocess_text)


# --- 3. Splitting the Data ---

# Define features (X) and target (y)
X = df['processed_text']
y = df['category']

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# --- 4. Vectorizing the Text (TF-IDF) ---

# Initialize the TF-IDF Vectorizer
tfidf_vectorizer = TfidfVectorizer(max_features=5000)  # Using top 5000 features

# Fit and transform the training data
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)

# Transform the test data
X_test_tfidf = tfidf_vectorizer.transform(X_test)


# --- 5. Training the Sentiment Analysis Model ---

# Initialize the Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train_tfidf, y_train)


# --- 6. Evaluating the Model ---

# Make predictions on the test set
y_pred = model.predict(X_test_tfidf)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}\n")

# Display the classification report
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Display the confusion matrix
print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)


# --- 7. Visualizing the Confusion Matrix ---
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
# Use plt.show() to display the plot if you are running this interactively
# plt.show()
# Or save it to a file
plt.savefig('confusion_matrix.png')
print("\nConfusion matrix plot saved as 'confusion_matrix.png'")


# --- 8. Example Prediction ---
def predict_sentiment(text):
    """
    Predicts the sentiment of a given text string.
    """
    processed_text = preprocess_text(text)
    vectorized_text = tfidf_vectorizer.transform([processed_text])
    prediction = model.predict(vectorized_text)
    # Map numerical prediction to sentiment label
    if prediction[0] == 1:
        return 'Positive'
    elif prediction[0] == 0:
        return 'Neutral'
    else:
        return 'Negative'

# Example Usage
example_tweet = "Modi's new policy is a fantastic step for the country!"
print(f"\nSentiment of '{example_tweet}': {predict_sentiment(example_tweet)}")

example_tweet_2 = "The election results are just as I expected."
print(f"Sentiment of '{example_tweet_2}': {predict_sentiment(example_tweet_2)}")

example_tweet_3 = "I am very unhappy with the government's recent decisions."
print(f"Sentiment of '{example_tweet_3}': {predict_sentiment(example_tweet_3)}")