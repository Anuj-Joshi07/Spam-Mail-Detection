import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# 1. Load Dataset
# -----------------------------
data = pd.read_csv("D:\notes\practice of ML\Spam-Mail-App\mail_data.csv")

# Replace null values with empty string
data = data.where((pd.notnull(data)), '')

# -----------------------------
# 2. Convert Labels (spam=0, ham=1)
# -----------------------------
data.loc[data["Category"] == "spam", "Category"] = 0
data.loc[data["Category"] == "ham", "Category"] = 1

X = data["Message"]
Y = data["Category"].astype("int")

# -----------------------------
# 3. Train-Test Split
# -----------------------------
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Vectorization (Tokenization + TF-IDF)
# -----------------------------
vectorizer = TfidfVectorizer(
    min_df=1,
    stop_words='english',
    lowercase=True
)

X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)

# -----------------------------
# 5. Train Model
# -----------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_features, Y_train)

# -----------------------------
# 6. Accuracy Check
# -----------------------------
train_predictions = model.predict(X_train_features)
test_predictions = model.predict(X_test_features)

train_accuracy = accuracy_score(Y_train, train_predictions)
test_accuracy = accuracy_score(Y_test, test_predictions)

print("Training Accuracy:", train_accuracy)
print("Test Accuracy:", test_accuracy)

# -----------------------------
# 7. Save Model & Vectorizer
# -----------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model and Vectorizer saved successfully!")
