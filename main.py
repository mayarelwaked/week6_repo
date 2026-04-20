import pandas as pd
import re
import nltk
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Download nltk resources
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')


# --------------------------------------------------
# 1. load_dataset
# --------------------------------------------------

def load_dataset(file_path):
    df = pd.read_csv(file_path)
    return df


# --------------------------------------------------
# 2. explore_dataset
# --------------------------------------------------

def explore_dataset(df):
    print("\nFirst 5 rows:\n")
    print(df.head())

    print("\nMissing values:\n")
    print(df.isnull().sum())

    print("\nClass distribution:\n")
    print(df['sentiment'].value_counts())

    sns.countplot(x='sentiment', data=df)
    plt.title("Sentiment Distribution")
    plt.show()


# --------------------------------------------------
# 3. clean_text
# --------------------------------------------------

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+", "", text)

    # Remove special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)


# --------------------------------------------------
# 4. preprocess_dataset
# --------------------------------------------------

def preprocess_dataset(df):
    df['clean_text'] = df['text'].apply(clean_text)
    return df


# --------------------------------------------------
# 5. extract_features
# --------------------------------------------------

def extract_features(df):
    vectorizer = TfidfVectorizer()

    X = vectorizer.fit_transform(df['clean_text'])
    y = df['sentiment']

    return X, y, vectorizer


# --------------------------------------------------
# 6. split_data
# --------------------------------------------------

def split_data(X, y):
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


# --------------------------------------------------
# 7. train_model
# --------------------------------------------------

def train_model(X_train, y_train, model_name="logistic"):
    if model_name == "naive_bayes":
        model = MultinomialNB()
    else:
        model = LogisticRegression()

    model.fit(X_train, y_train)
    return model


# --------------------------------------------------
# 8. evaluate_model
# --------------------------------------------------

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("\nAccuracy:")
    print(accuracy_score(y_test, y_pred))

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


# --------------------------------------------------
# 9. save_model
# --------------------------------------------------

def save_model(model, vectorizer):
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("\nModel and vectorizer saved successfully.")


# --------------------------------------------------
# 10. load_model
# --------------------------------------------------

def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


# --------------------------------------------------
# 11. predict
# --------------------------------------------------

def predict(text):
    model, vectorizer = load_model()

    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)

    return prediction[0]


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    file_path = "sentiment_data.csv"

    df = load_dataset(file_path)

    explore_dataset(df)

    df = preprocess_dataset(df)

    X, y, vectorizer = extract_features(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_model(
        X_train,
        y_train,
        model_name="logistic"
    )

    evaluate_model(model, X_test, y_test)

    save_model(model, vectorizer)

    # Test prediction
    sample = "I really love this product"

    result = predict(sample)

    print(f"\nPrediction for '{sample}': {result}")