from pathlib import Path
import pandas as pd
import nltk
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

# Import ML algorithms
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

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


# 2. Load dataset

df = pd.read_csv(
    DATA_DIR / 'spam.csv',
    encoding='latin-1'
)

df = df[['v1', 'v2']].copy()

df.columns = ['target', 'text']

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

df['target'] = df['target'].map({
    'ham': 0,
    'spam': 1
})


# 3. Preprocess dataset

df['transformed_text'] = df['text'].apply(
    transform_text
)


# 4. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    df['transformed_text'],
    df['target'],
    test_size=0.2,
    random_state=42,
    stratify=df['target']
)


# 5. Create ML models

models = {

    'Naive Bayes': MultinomialNB(),

    'Logistic Regression': LogisticRegression(
        max_iter=1000
    ),

    'SVM': SVC(
        kernel='linear',
        probability=True,
        random_state=42
    ),

    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    'XGBoost': XGBClassifier(
        n_estimators=100,
        random_state=42,
        eval_metric='logloss'
    )

}


# 6. Cross-validation configuration

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = [
    'accuracy',
    'precision',
    'recall',
    'f1'
]


# 7. Train and evaluate every model

results = []

for name, model in models.items():

    print(f"Evaluating {name}...")

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=3000
        )),
        ('classifier', model)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    results.append({

        'Model': name,

        'Accuracy': scores[
            'test_accuracy'
        ].mean(),

        'Precision': scores[
            'test_precision'
        ].mean(),

        'Recall': scores[
            'test_recall'
        ].mean(),

        'F1 Score': scores[
            'test_f1'
        ].mean()

    })


# 8. Create performance dataframe

performance_df = pd.DataFrame(results)

performance_df = performance_df.sort_values(
    by='F1 Score',
    ascending=False
)

print("\nModel Performance Comparison:\n")

print(
    performance_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# 9. Save comparison results

performance_df.to_csv(
    REPORTS_DIR / 'model_comparison.csv',
    index=False
)


# 10. Visualize model performance

performance_df.set_index('Model').plot(
    kind='bar',
    figsize=(12, 6),
    ylim=(0, 1.05)
)

plt.title('ML Algorithm Performance Comparison')
plt.ylabel('Score')
plt.xlabel('Machine Learning Algorithm')
plt.xticks(rotation=20)
plt.legend(loc='lower right')
plt.tight_layout()

plt.savefig(REPORTS_DIR / 'model_comparison.png')
plt.show()



# 11. Import additional libraries

import pickle

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# 12. Select best-performing model

best_model_name = performance_df.iloc[0]['Model']

print("\nBest Model:", best_model_name)

best_model = models[best_model_name]


# 13. Create final ML pipeline

final_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=3000)),
    ('classifier', best_model)
])


# 14. Train selected model

final_pipeline.fit(X_train, y_train)


# 15. Evaluate on held-out test data

y_pred = final_pipeline.predict(X_test)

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


# 16. Extract trained components

final_vectorizer = final_pipeline.named_steps['tfidf']

final_model = final_pipeline.named_steps['classifier']


# 17. Save new vectorizer

with open(MODELS_DIR / 'vectorizer.pkl', 'wb') as file:
    pickle.dump(final_vectorizer, file)

# 18. Save new ML model

with open(MODELS_DIR / 'model.pkl', 'wb') as file:
    pickle.dump(final_model, file)


# 19. Save complete pipeline

with open(MODELS_DIR / 'spam_pipeline.pkl', 'wb') as file:
    pickle.dump(final_pipeline, file)


print("\nBest model saved successfully!")
print("Selected algorithm:", best_model_name)
