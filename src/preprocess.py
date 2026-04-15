import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (run once)
nltk.download('stopwords')

# Load data
df = pd.read_csv("data/Fake.csv")
df_real = pd.read_csv("data/True.csv")

# Labels
df['label'] = 0
df_real['label'] = 1

# Combine
df = pd.concat([df, df_real], ignore_index=True)

# Shuffle
df = df.sample(frac=1).reset_index(drop=True)

# Combine text
df['content'] = df['title'] + " " + df['text']

# Lowercase
df['content'] = df['content'].str.lower()

# Remove punctuation & numbers
df['content'] = df['content'].apply(lambda x: re.sub(r'[^a-z\s]', '', x))

# Remove stopwords
stop_words = set(stopwords.words('english'))
df['content'] = df['content'].apply(
    lambda x: " ".join([word for word in x.split() if word not in stop_words])
)

# Remove extra spaces
df['content'] = df['content'].str.strip()

# Save
df.to_csv("data/processed_news.csv", index=False)

print("✅ Preprocessing completed!")