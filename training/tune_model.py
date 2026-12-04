from pathlib import Path
import pandas as pd
import nltk
import pickle

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# 1. Text preprocessing

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))


def transform_text(text):

    text = text.lower()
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


# 2. Load and clean dataset

df = pd.read_csv(DATA_DIR / 'spam.csv', encoding='latin-1')

df = df[['v1', 'v2']].copy()

df.columns = ['target', 'text']

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

df['target'] = df['target'].map({
    'ham': 0,
    'spam': 1
})


# 3. Preprocess messages

df['transformed_text'] = df['text'].apply(
    transform_text
)


# 4. Train-test split

X_train, X_test, y_train, y_test = train_test_split(
    df['transformed_text'],
    df['target'],
    test_size=0.2,
    random_state=42,
    stratify=df['target']
)


# 5. Create ML pipeline

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('classifier', SVC(random_state=42))
])


# 6. Define hyperparameter search space

param_grid = [

    # Linear kernel combinations
    {
        'tfidf__max_features': [3000, 5000],
        'tfidf__ngram_range': [(1, 1), (1, 2)],
        'classifier__C': [0.1, 1, 10, 100],
        'classifier__kernel': ['linear']
    },

    # RBF kernel combinations
    {
        'tfidf__max_features': [3000],
        'tfidf__ngram_range': [(1, 1)],
        'classifier__C': [1, 10, 100],
        'classifier__kernel': ['rbf'],
        'classifier__gamma': ['scale', 'auto']
    }
]


# 7. Cross-validation

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 8. Configure GridSearchCV

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring='f1',
    cv=cv,
    n_jobs=1,
    verbose=2,
    refit=True
)


# 9. Start hyperparameter tuning

print("Starting hyperparameter tuning...")

grid_search.fit(X_train, y_train)


# 10. Display best hyperparameters

print("\nBest Parameters:")

for key, value in grid_search.best_params_.items():
    print(f"{key}: {value}")

print(
    "\nBest CV F1 Score:",
    grid_search.best_score_
)


# 11. Save all tuning results

results = pd.DataFrame(
    grid_search.cv_results_
)

results = results.sort_values(
    'rank_test_score'
)

results.to_csv(
    REPORTS_DIR / 'tuning_results.csv',
    index=False
)

# 12. Get best pipeline

best_pipeline = grid_search.best_estimator_


# Enable probability predictions
# for our Streamlit application

best_pipeline.set_params(
    classifier__probability=True
)

best_pipeline.fit(X_train, y_train)


# 13. Evaluate final model

y_pred = best_pipeline.predict(X_test)

print("\nFinal Test Performance")

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(
    y_test, y_pred, zero_division=0
))

print("Recall:", recall_score(
    y_test, y_pred, zero_division=0
))

print("F1 Score:", f1_score(
    y_test, y_pred, zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=['Not Spam', 'Spam'],
    zero_division=0
))


# 14. Extract trained components

best_vectorizer = best_pipeline.named_steps['tfidf']

best_model = best_pipeline.named_steps['classifier']


# 15. Save tuned model separately

with open(MODELS_DIR / 'tuned_model.pkl', 'wb') as file:
    pickle.dump(best_model, file)

with open(MODELS_DIR / 'tuned_vectorizer.pkl', 'wb') as file:
    pickle.dump(best_vectorizer, file)

with open(MODELS_DIR / 'tuned_pipeline.pkl', 'wb') as file:
    pickle.dump(best_pipeline, file)


print("\nHyperparameter tuning completed!")

print("Tuned model saved successfully!")
