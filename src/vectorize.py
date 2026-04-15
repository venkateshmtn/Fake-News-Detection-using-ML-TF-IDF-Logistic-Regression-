import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load processed data
df = pd.read_csv("data/processed_news.csv")

# Features and target
X = df['content']
y = df['label']

# Initialize TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)

# Transform text → vectors
X_tfidf = vectorizer.fit_transform(X)

print("Feature shape:", X_tfidf.shape)
print("Labels shape:", y.shape)