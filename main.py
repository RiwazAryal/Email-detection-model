import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

# -------------------------------
# FILE PATHS
# -------------------------------
MODEL_FILE = "model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"

# -------------------------------
# LOAD DATA (ALWAYS)
# -------------------------------
df = pd.read_csv("email.csv")

# Keep only ham & spam
df = df[df["Category"].isin(["ham", "spam"])]

# Map labels
df["Category"] = df["Category"].map({"ham": 0, "spam": 1})

X = df["Message"]   # text
y = df["Category"]  # labels

# -------------------------------
# TRAIN-TEST SPLIT (ALWAYS)
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------------
# TRAIN OR LOAD MODEL
# -------------------------------
if not os.path.exists(MODEL_FILE):

    print("🔄 Training new model...")

    # Vectorizer
    vectorizer = TfidfVectorizer(
        max_features=3000,
        stop_words="english",
        lowercase=True,
        ngram_range=(1, 2)
    )

    # Vectorize data
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Model
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # Save model & vectorizer
    joblib.dump(model, MODEL_FILE)
    joblib.dump(vectorizer, VECTORIZER_FILE)

    print("✅ Model & Vectorizer saved!")

else:
    print("📦 Loading saved model...")

    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE)

    # Transform test data
    X_test_vec = vectorizer.transform(X_test)

# -------------------------------
# EVALUATION (ALWAYS)
# -------------------------------
y_pred = model.predict(X_test_vec)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Ham (0)", "Spam (1)"]))

print("\n🔢 Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\n📖 Interpretation:")
print(f"✅ True Ham (correctly identified): {cm[0][0]}")
print(f"❌ False Spam (ham marked as spam): {cm[0][1]}")
print(f"❌ False Ham (spam not detected): {cm[1][0]}")
print(f"✅ True Spam (correctly detected): {cm[1][1]}")



    


