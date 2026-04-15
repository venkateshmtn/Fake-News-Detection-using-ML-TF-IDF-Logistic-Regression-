# 🔍 Fake News Detection using Machine Learning
### TF-IDF Vectorization + Logistic Regression

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP-4A90D9?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)

> A production-structured **NLP + Machine Learning** project that detects fake news articles with **~98% accuracy** using TF-IDF feature extraction and Logistic Regression — complete with a **Streamlit web application** for real-time predictions.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [ML Pipeline](#-ml-pipeline)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Results](#-results)
- [Web Application](#-web-application)
- [Getting Started](#-getting-started)
- [Key Learnings](#-key-learnings)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🧠 Overview

Misinformation spreads faster than ever in the digital age, making automated fake news detection a critical real-world problem. This project demonstrates a complete, **production-structured ML solution** — from raw data ingestion and text preprocessing to model training, evaluation, and a deployable Streamlit web interface.

The project showcases skills in **NLP**, **classical machine learning**, **software engineering best practices** (modular `src/` layout, `.gitignore`, separated reports), and **interactive app deployment**.

---

## 🎯 Problem Statement

Given a news article, predict whether it is:

| Label | Meaning |
|-------|---------|
| `1` | ✅ **REAL** news |
| `0` | ❌ **FAKE** news |

---

## 📁 Project Structure

```
fake-news-detection/
│
├── data/                       # Raw and processed datasets (gitignored)
│
├── models/                     # Serialized trained model & vectorizer (gitignored)
│
├── reports/                    # Evaluation outputs (metrics, confusion matrix, plots)
│
├── src/                        # Modular source code
│   ├── preprocess.py           # Text cleaning & NLP preprocessing pipeline
│   ├── train.py                # Model training script
│   ├── evaluate.py             # Model evaluation & reporting
│   └── predict.py              # Inference / real-time prediction logic
│
├── app.py                      # Streamlit web application
├── requirements.txt            # Project dependencies
├── .gitignore                  # Excludes data, models, venv, cache
└── README.md                   # Project documentation
```

> **Note:** `data/` and `models/` are intentionally excluded from version control via `.gitignore` — following ML best practices for large binary files and sensitive datasets.

---

## 🛠️ Tech Stack

| Category | Tools & Libraries |
|---|---|
| Language | Python 3.8+ |
| ML & Feature Engineering | Scikit-learn (TF-IDF, Logistic Regression) |
| NLP & Text Processing | NLTK (Stopwords, Stemming) |
| Data Manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Dev Tooling | venv, .gitignore, modular `src/` layout |

---

## 🏗️ ML Pipeline

```
Raw Dataset (CSV)
       │
       ▼
┌─────────────────────────────┐
│   Text Preprocessing        │  → Lowercase, strip punctuation,
│   (src/preprocess.py)       │    remove stopwords, stem tokens
└─────────────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│   TF-IDF Vectorization      │  → Convert cleaned text to
│   (Scikit-learn)            │    weighted numerical feature matrix
└─────────────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│   Logistic Regression       │  → Train binary classifier on
│   (src/train.py)            │    TF-IDF feature vectors
└─────────────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│   Evaluation & Reports      │  → Accuracy, Confusion Matrix,
│   (src/evaluate.py)         │    Classification Report → reports/
└─────────────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│   Streamlit App (app.py)    │  → Real-time user-input prediction
└─────────────────────────────┘
```

---

## 📊 Dataset

- **Source:** [Kaggle — Fake News Dataset](https://www.kaggle.com/c/fake-news/data)
- **Volume:** ~44,000 labeled news articles
- **Features used:** `title`, `author`, `text` (merged into a single content field)
- **Labels:** `0` = Fake News · `1` = Real News
- **Split:** 80% Training / 20% Testing

---

## 🔬 Methodology

### Step 1 — Data Preprocessing (`src/preprocess.py`)
- Merged `title`, `author`, and `text` columns into a unified content field
- Dropped null values and duplicate rows
- Converted all text to **lowercase**
- Removed punctuation, numbers, and special characters
- Applied **NLTK stopword removal** (English corpus)
- Applied **Porter Stemming** to normalize word forms (e.g., *"running"* → *"run"*)

### Step 2 — Feature Engineering: TF-IDF
- Used Scikit-learn's `TfidfVectorizer` to transform the text corpus into a sparse numerical matrix
- **TF-IDF** (Term Frequency–Inverse Document Frequency) weights words by how uniquely important they are to each article — outperforming raw Bag-of-Words on noisy news text

### Step 3 — Model Training (`src/train.py`)
- Trained a `LogisticRegression` classifier on the TF-IDF feature matrix
- Logistic Regression is the ideal baseline for high-dimensional sparse text: fast, interpretable, and robust against irrelevant features via regularization

### Step 4 — Evaluation (`src/evaluate.py`)
- Metrics computed: **Accuracy**, **Precision**, **Recall**, **F1-Score**
- Confusion matrix plotted and saved to `reports/`
- Classification report exported for reproducibility

---

## 📈 Results

| Metric | Train Set | Test Set |
|---|---|---|
| **Accuracy** | ~98.7% | ~97.9% |
| **Precision** | High | High |
| **Recall** | High | High |
| **F1-Score** | High | High |

The model generalizes well to the test set with minimal overfitting, validating the effectiveness of TF-IDF + Logistic Regression as a strong baseline for text classification.

---

## 🌐 Web Application

This project includes a **Streamlit app** (`app.py`) for real-time fake news detection:

- Paste any news article text into the input box
- The app preprocesses the text, applies the saved TF-IDF vectorizer, and returns a prediction instantly
- Clean, simple UI suitable for demonstration or portfolio purposes

### Run the App

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/venkateshmtn/Fake-News-Detection-using-ML-TF-IDF-Logistic-Regression-.git
cd Fake-News-Detection-using-ML-TF-IDF-Logistic-Regression-

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK stopwords (one-time setup)
python -c "import nltk; nltk.download('stopwords')"
```

### Run the Pipeline

```bash
# Step 1: Train the model
python src/train.py

# Step 2: Evaluate and generate reports
python src/evaluate.py

# Step 3: Launch the web app
streamlit run app.py
```

### Make a Single Prediction

```python
from src.predict import predict

result = predict("Scientists confirm breakthrough in renewable energy storage...")
print(result)  # Output: "REAL" or "FAKE"
```

---

## 💡 Key Learnings

- Building a clean, **modular ML project structure** (`src/`, `data/`, `models/`, `reports/`) that mirrors industry standards
- Practical **NLP preprocessing**: understanding why stopword removal and stemming meaningfully reduce noise in news text
- How **TF-IDF** captures word importance better than raw frequency, especially for corpus-wide patterns like propaganda language
- Why **Logistic Regression** is a powerful and interpretable baseline for sparse, high-dimensional text features
- Model persistence and **pipeline separation** between training and inference
- Deploying an ML model as an interactive **Streamlit application**

---

## 🔮 Future Improvements

- [ ] Implement **transformer-based models** (BERT, RoBERTa) for improved generalization
- [ ] Add **cross-validation** and hyperparameter tuning with GridSearchCV
- [ ] Experiment with **n-gram TF-IDF** (bigrams, trigrams) to capture phrase-level patterns
- [ ] Build **model explainability** with SHAP or LIME to understand predictions
- [ ] Deploy the Streamlit app on **Streamlit Cloud or Hugging Face Spaces**
- [ ] Expand the dataset with multilingual or domain-specific news articles

---

## 👤 Author

**Venkatesh Metan**

[![GitHub](https://img.shields.io/badge/GitHub-venkateshmtn-181717?style=flat-square&logo=github)](https://github.com/venkateshmtn)

---

## 📄 License

This project is licensed under the **MIT License** — free to use, modify, and distribute with attribution.

---

> ⭐ If this project was helpful or interesting, consider giving it a star on GitHub!
