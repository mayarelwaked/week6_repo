import pandas as pd
import re
import nltk
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from gensim.models import Word2Vec

# Download nltk resources
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')


# -----------------------------------
# CLEAN TEXT
# -----------------------------------

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return words


# -----------------------------------
# LOAD DATA
# -----------------------------------

df = pd.read_csv("sentiment_data.csv")

df["clean_words"] = df["text"].apply(clean_text)
df["clean_text"] = df["clean_words"].apply(lambda x: " ".join(x))


# -----------------------------------
# METHOD 1 — TF-IDF
# -----------------------------------

tfidf = TfidfVectorizer()

X_tfidf = tfidf.fit_transform(df["clean_text"])
y = df["sentiment"]

X_train_t, X_test_t, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

model_tfidf = LogisticRegression(C=1.0)
model_tfidf.fit(X_train_t, y_train)

pred_tfidf = model_tfidf.predict(X_test_t)
acc_tfidf = accuracy_score(y_test, pred_tfidf)


# -----------------------------------
# METHOD 2 — WORD2VEC
# -----------------------------------

sentences = df["clean_words"].tolist()

w2v_model = Word2Vec(
    sentences,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4
)

def get_sentence_vector(words):
    vectors = []

    for word in words:
        if word in w2v_model.wv:
            vectors.append(w2v_model.wv[word])

    if len(vectors) == 0:
        return np.zeros(100)

    return np.mean(vectors, axis=0)


X_w2v = np.array(
    df["clean_words"].apply(get_sentence_vector).tolist()
)

X_train_w, X_test_w, y_train, y_test = train_test_split(
    X_w2v, y, test_size=0.2, random_state=42
)

model_w2v = LogisticRegression(C=1.0)
model_w2v.fit(X_train_w, y_train)

pred_w2v = model_w2v.predict(X_test_w)
acc_w2v = accuracy_score(y_test, pred_w2v)


# -----------------------------------
# RESULTS
# -----------------------------------

print("\nTF-IDF Accuracy:", acc_tfidf)
print("Word2Vec Accuracy:", acc_w2v)

print("\nClassification Report (TF-IDF):\n")
print(classification_report(y_test, pred_tfidf))


# -----------------------------------
# VISUALIZATION
# -----------------------------------

models = ["TF-IDF", "Word2Vec"]
scores = [acc_tfidf, acc_w2v]

plt.bar(models, scores)
plt.title("Model Comparison")
plt.ylabel("Accuracy")
plt.show()


# -----------------------------------
# SAVE MODEL
# -----------------------------------

joblib.dump(model_tfidf, "advanced_model.pkl")
joblib.dump(tfidf, "advanced_vectorizer.pkl")

print("\nAdvanced model saved successfully.")


# -----------------------------------
# PREDICT FUNCTION
# -----------------------------------

def predict_sentiment(text):
    model = joblib.load("advanced_model.pkl")
    vectorizer = joblib.load("advanced_vectorizer.pkl")

    cleaned = " ".join(clean_text(text))
    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)

    return prediction[0]


sample = "This product is excellent and amazing"
print("\nPrediction:", predict_sentiment(sample))