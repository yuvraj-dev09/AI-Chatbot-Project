"""Train the intent classifier and save chatbot_model.pkl."""
import json
import pickle
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
INTENTS_FILE = BASE_DIR / "intents.json"
CSV_FILE = BASE_DIR / "kaggle_intents.csv"  # Optional: user_input,intent columns
MODEL_FILE = BASE_DIR / "chatbot_model.pkl"

with INTENTS_FILE.open("r", encoding="utf-8") as f:
    intent_data = json.load(f)

sentences, labels = [], []
for intent in intent_data["intents"]:
    for pattern in intent.get("patterns", []):
        if str(pattern).strip():
            sentences.append(str(pattern).strip())
            labels.append(intent["tag"])

# Use the Kaggle file only when it exists and has the expected columns.
if CSV_FILE.exists():
    data = pd.read_csv(CSV_FILE)
    required = {"user_input", "intent"}
    if required.issubset(data.columns):
        data = data.dropna(subset=["user_input", "intent"])
        for _, row in data.iterrows():
            text = str(row["user_input"]).strip()
            tag = str(row["intent"]).strip()
            if text and tag:
                sentences.append(text)
                labels.append(tag)
    else:
        print("WARNING: kaggle_intents.csv must contain user_input and intent columns. Ignoring it.")
else:
    print("Optional kaggle_intents.csv not found; training with intents.json only.")

# Remove duplicate text/label pairs and prevent conflicting labels for identical text.
df = pd.DataFrame({"text": sentences, "label": labels})
df["normalized"] = df["text"].str.lower().str.strip()
df = df.drop_duplicates(subset=["normalized"], keep="first")
if df.empty or df["label"].nunique() < 2:
    raise SystemExit("Need at least two intent classes with training examples.")

X = df["text"].tolist()
y = df["label"].tolist()
print(f"Total examples: {len(X)}")
print(f"Total unique intents: {len(set(y))}")

# Make a safe holdout split. Classes with only one example stay in training,
# avoiding sklearn's 'least populated class has only 1 member' error.
by_label = defaultdict(list)
for i, label in enumerate(y):
    by_label[label].append(i)
train_idx, test_idx = [], []
for label, indices in by_label.items():
    if len(indices) >= 2:
        test_count = max(1, round(len(indices) * 0.2))
        test_count = min(test_count, len(indices) - 1)
        test_idx.extend(indices[:test_count])
        train_idx.extend(indices[test_count:])
    else:
        train_idx.extend(indices)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True)),
    ("classifier", LogisticRegression(max_iter=3000, class_weight="balanced", C=2.0))
])

if test_idx and len(set(y[i] for i in train_idx)) >= 2:
    eval_model = Pipeline(pipeline.steps)
    eval_model.fit([X[i] for i in train_idx], [y[i] for i in train_idx])
    predictions = eval_model.predict([X[i] for i in test_idx])
    score = accuracy_score([y[i] for i in test_idx], predictions)
    print(f"Holdout test examples: {len(test_idx)}")
    print(f"Holdout accuracy: {score * 100:.2f}%")
else:
    print("Not enough examples for a reliable holdout score; model will be trained on all data.")

# Final model uses every available example.
pipeline.fit(X, y)
with MODEL_FILE.open("wb") as f:
    pickle.dump(pipeline, f)
print(f"Model saved: {MODEL_FILE.name}")
print("Training completed successfully.")
