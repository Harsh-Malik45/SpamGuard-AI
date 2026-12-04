from pathlib import Path
import pandas as pd
import nltk
import string
import pickle

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix

# 1. Download NLTK resources
nltk.download('punkt_tab')
nltk.download('stopwords')

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# 2. Text preprocessing
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    text = [word for word in text if word.isalnum()]

    text = [
        word for word in text
        if word not in stop_words
        and word not in string.punctuation
    ]

    text = [ps.stem(word) for word in text]

    return " ".join(text)


# 3. Load dataset
df = pd.read_csv(DATA_DIR / 'spam.csv', encoding='latin-1')

# 4. Data cleaning
df = df[['v1', 'v2']].copy()
df.columns = ['target', 'text']

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

# Convert labels into numbers
df['target'] = df['target'].map({
    'ham': 0,
    'spam': 1
})

# 5. Preprocess messages
df['transformed_text'] = df['text'].apply(transform_text)

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df['transformed_text'],
    df['target'],
    test_size=0.2,
    random_state=42,
    stratify=df['target']
)

# 7. TF-IDF vectorization
tfidf = TfidfVectorizer(max_features=3000)

X_train = tfidf.fit_transform(X_train)
X_test = tfidf.transform(X_test)

# 8. Train ML model
model = MultinomialNB()
model.fit(X_train, y_train)

# 9. Evaluate model
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 10. Save newly trained files
with open(MODELS_DIR / 'vectorizer.pkl', 'wb') as file:
    pickle.dump(tfidf, file)

with open(MODELS_DIR / 'model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model trained successfully!")
print("Model and vectorizer saved successfully!")
