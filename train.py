# Author: Your Name
# Project: Fake News Detection System

import pandas as pd
import joblib, json, os
from preprocess import clean_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# Load prepared data
df = pd.read_csv('news_data.csv')
df['content'] = df['content'].apply(clean_text)

X = df['content']
y = df['label']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=6000)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec  = tfidf.transform(X_test)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
f1  = f1_score(y_test, y_pred)
cm  = confusion_matrix(y_test, y_pred).tolist()

print(f"\n✅ Accuracy : {acc*100:.2f}%")
print(f"✅ F1 Score : {f1:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Fake','Real']))

# Save
os.makedirs('outputs', exist_ok=True)
joblib.dump(model, 'outputs/model.joblib')
joblib.dump(tfidf,  'outputs/vectorizer.joblib')
json.dump({'accuracy': round(acc,4), 'f1_score': round(f1,4),
           'confusion_matrix': cm},
          open('outputs/metrics.json','w'), indent=2)

print("\n✅ Model and vectorizer saved to outputs/")