import joblib
import numpy as np


def load_models():
    vectorizer = joblib.load("advanced_vectorizer.pkl")
    model = joblib.load("advanced_model.pkl")
    return vectorizer, model


def explain_prediction(text, vectorizer, model):
    """
    Predict + explain using feature importance
    """

    # Vectorize text
    text_vec = vectorizer.transform([text])

    # Prediction
    prediction = model.predict(text_vec)[0]

    # Get feature names (words)
    feature_names = vectorizer.get_feature_names_out()

    # Model coefficients
    # shape: (classes, features)
    coef = model.coef_

    # Find class index
    class_index = list(model.classes_).index(prediction)

    # Get weights for this class
    weights = coef[class_index]

    # Get words present in the input
    nonzero_indices = text_vec.nonzero()[1]

    word_scores = []

    for i in nonzero_indices:
        word = feature_names[i]
        score = weights[i]
        word_scores.append((word, score))

    # Sort by strongest influence
    word_scores = sorted(word_scores, key=lambda x: abs(x[1]), reverse=True)

    return prediction, word_scores[:5]


def main():
    print("=== Sentiment Analysis Predictor (with explanation) ===")

    vectorizer, model = load_models()

    while True:
        user_input = input("\nEnter a sentence (or type 'exit'): ")

        if user_input.lower() == "exit":
            break

        prediction, reasons = explain_prediction(user_input, vectorizer, model)

        print("\nPrediction:", prediction)

        print("\nWhy this prediction?")
        if reasons:
            for word, score in reasons:
                direction = "positive impact" if score > 0 else "negative impact"
                print(f"- '{word}' → {direction}")
        else:
            print("- No strong features found")


if __name__ == "__main__":
    main()