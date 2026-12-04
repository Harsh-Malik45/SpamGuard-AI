
import pickle
import nltk

from pathlib import Path
from functools import lru_cache
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

BASE_DIR = Path(__file__).resolve().parent.parent / "models"

ps = PorterStemmer()

stop_words = set(stopwords.words("english"))

# ==========================================
# 1. TEXT PREPROCESSING
# ==========================================

def transform_text(text):

    text = str(text).lower()

    text = nltk.word_tokenize(text)

    text = [
        word for word in text
        if word.isalnum()
    ]

    text = [
        word for word in text
        if word not in stop_words
    ]

    text = [ps.stem(word) for word in text]

    return " ".join(text)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_model():

    with open(
        BASE_DIR / "tuned_vectorizer.pkl",
        "rb"
    ) as file:

        tfidf = pickle.load(file)

    with open(
        BASE_DIR / "tuned_model.pkl",
        "rb"
    ) as file:

        model = pickle.load(file)

    return tfidf, model

# ==========================================
# 3. SINGLE MESSAGE PREDICTION
# ==========================================

def predict_message(message):

    tfidf, model = load_model()

    processed = transform_text(message)

    vector = tfidf.transform([processed])

    prediction = int(model.predict(vector)[0])

    probabilities = model.predict_proba(vector)[0]

    classes = list(model.classes_)

    spam_index = classes.index(1)

    ham_index = classes.index(0)

    return {

        "message": message,

        "processed_text": processed,

        "prediction": (
            "Spam" if prediction == 1
            else "Not Spam"
        ),

        "label": prediction,

        "spam_probability": round(
            float(probabilities[spam_index]) * 100,
            2
        ),

        "ham_probability": round(
            float(probabilities[ham_index]) * 100,
            2
        ),

        "feature_shape": list(vector.shape)

    }

# ==========================================
# 4. BULK MESSAGE PREDICTION
# ==========================================

def predict_bulk(messages):

    if not messages:

        return []

    tfidf, model = load_model()

    processed_messages = [

        transform_text(message)

        for message in messages

    ]

    vectors = tfidf.transform(
        processed_messages
    )

    predictions = model.predict(vectors)

    probabilities = model.predict_proba(
        vectors
    )

    classes = list(model.classes_)

    spam_index = classes.index(1)

    ham_index = classes.index(0)

    results = []

    for i, message in enumerate(messages):

        prediction = int(predictions[i])

        results.append({

            "message": message,

            "processed_text": processed_messages[i],

            "prediction": (
                "Spam" if prediction == 1
                else "Not Spam"
            ),

            "label": prediction,

            "spam_probability": round(
                float(probabilities[i, spam_index]) * 100,
                2
            ),

            "ham_probability": round(
                float(probabilities[i, ham_index]) * 100,
                2
            )

        })

    return results

# ==========================================
# 5. MODEL INFORMATION
# ==========================================

def get_model_info():

    tfidf, model = load_model()

    return {

        "algorithm": type(model).__name__,

        "kernel": model.kernel,

        "C": float(model.C),

        "features": len(
            tfidf.get_feature_names_out()
        ),

        "accuracy": 97.87,

        "precision": 98.23,

        "recall": 84.73,

        "f1_score": 90.98

    }

# ==========================================
# 6. TEST ML ENGINE
# ==========================================

if __name__ == "__main__":

    result = predict_message(

        "Congratulations! You have won a free prize."

    )

    print(result)