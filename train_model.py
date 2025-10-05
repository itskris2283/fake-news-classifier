import pandas as pd
import numpy as np
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Download NLTK resources
print("Downloading NLTK resources...")
for resource in ['stopwords', 'wordnet', 'punkt', 'punkt_tab']:
    try:
        nltk.download(resource, quiet=True)
    except Exception as e:
        print(f"Failed to download {resource}: {e}")
        if resource == 'punkt_tab':
            print("punkt_tab is not available as a separate download, continuing without it...")

# Load the dataset
print("Loading dataset...")
df = pd.read_csv('WELFake_Dataset.csv')

# Drop the unnamed index column and handle missing values
df = df.drop('Unnamed: 0', axis=1)
df['title'] = df['title'].fillna('')
df['text'] = df['text'].fillna('')

# Combine title and text for better feature extraction
df['content'] = df['title'] + ' ' + df['text']

# Text preprocessing function
def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters, numbers, and punctuation
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    
    # Tokenize (using a simpler approach to avoid punkt_tab dependency)
    tokens = text.split()
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return ' '.join(tokens)

# Apply preprocessing to the content
print("Preprocessing text data...")
df['processed_content'] = df['content'].apply(preprocess_text)

# Split the data
X = df['processed_content']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TF-IDF Vectorization
print("Vectorizing text data...")
tfidf_vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# Train a Logistic Regression model
print("Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Evaluate the model
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Plot confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Fake', 'Real'], 
            yticklabels=['Fake', 'Real'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')
plt.close()

# Save the model and vectorizer
print("\nSaving model and vectorizer...")
with open('fake_news_model.pkl', 'wb') as f:
    pickle.dump(model, f)
    
with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf_vectorizer, f)

print("Model and vectorizer saved successfully!")
print("Run the url_classifier.py script to classify news from URLs.")