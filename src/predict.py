import pickle
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

# Load model and vectorizer
model = pickle.load(open("models/model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

# Input
text = input("Enter news text: ")

# SAME preprocessing as training
text = text.lower()
text = re.sub(r'[^a-z\s]', '', text)

stop_words = set(stopwords.words('english'))
text = " ".join([word for word in text.split() if word not in stop_words])

# Vectorize
text_vector = vectorizer.transform([text])

# Predict
prediction = model.predict(text_vector)

if prediction[0] == 0:
    print("🟥 Fake News")
else:
    print("🟩 Real News")