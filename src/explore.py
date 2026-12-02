import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.svm import LinearSVC

import joblib

df = pd.read_csv("data/dataset.csv")

print ("First five rows: ")
print(df.head())

print("\nDataset shape: ")
print(df.shape)

print("\nColoumns: ")
print(df.columns.tolist())

print ("\nDataset information: ")
print(df.info())

print("\nMissing values: ")
print(df.isnull().sum())

print("\nIntent distribution: ")
print(df["intent"].value_counts())

print("\nDuplicate instructions: ")
print(df["instruction"].duplicated().sum())

print("\nExample messages:")
for intent in df["intent"].unique()[:5]:
    print(f"\nIntent: {intent}")
    print(df[df["intent"] == intent]["instruction"].head(3).to_string(index=False))


# Select the columns we need
data = df[["instruction", "intent"]].copy()

print("\nPrepared dataset:")
print(data.head())

print("\nPrepared dataset shape:")
print(data.shape)

# Remove duplicate customer messages
data = data.drop_duplicates(subset="instruction")

print("\nShape after removing duplicates:")
print(data.shape)

x = data["instruction"]
y = data["intent"]

print("\nX shape: ")
print(x.shape)

print("\ny shape: ")
print(y.shape)


X_train , X_test , y_train , y_test = train_test_split(
    x,
    y,
    test_size = 0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

#TF-IDF
vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF training shape:")
print(X_train_tfidf.shape)

print("\nTF-IDF testing shape:")
print(X_test_tfidf.shape)


model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train_tfidf , y_train)
print("\nModel training completed!")

#Make prediction

y_pred = model.predict(X_test_tfidf)

print("\nFirst 10 predictions: ")
print(y_pred[:10])

print("\nActual labels: ")
print(y_test.iloc[:10].values)

accuracy = accuracy_score(y_test , y_pred)

print("\nAccuracy: ")
print(accuracy)

print("\nClassification report: ")
print(classification_report(y_test , y_pred))

#analyze incorrect predictions

results = pd.DataFrame({
    "message":X_test.values,
    "actual":y_test.values,
    "predicted":y_pred
})

wrong_predictions = results[
    results["actual"] != results["predicted"]
]
print("\nNumber of incorrect predictions:")
print(len(wrong_predictions))

print("\nIncorrect predictions:")
print(wrong_predictions.to_string(index=False))

cm = confusion_matrix(y_test , y_pred , labels = model.classes_)
plt.figure(figsize=(18 ,14))

sns.heatmap(
    cm,
    xticklabels=model.classes_,
    yticklabels=model.classes_,
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("confusion Matrix")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()

#count actual -> predicted mistakes

confusion_pairs = Counter(
    zip(
        wrong_predictions["actual"],
        wrong_predictions["predicted"]
    )
)

print("\nMost common confusion paris: ")

for (actual, predicted), count in confusion_pairs.most_common():
    print(f"{actual} → {predicted}: {count}")


#Model 2: Linear SVM

# =========================
# Linear SVM
# =========================

svm_model = LinearSVC()

svm_model.fit(X_train_tfidf, y_train)

svm_pred = svm_model.predict(X_test_tfidf)

svm_accuracy = accuracy_score(y_test, svm_pred)

print("\nLinear SVM Accuracy:")
print(svm_accuracy)

print("\nLinear SVM Classification Report:")
print(classification_report(y_test, svm_pred))

svm_results = pd.DataFrame({
    "message": X_test.values,
    "actual":y_test.values,
    "predicted":svm_pred
})
svm_wrong = svm_results[
    svm_results["actual"] != svm_results["predicted"]
]
print("\nSVM incorrect predictions:")
print(len(svm_wrong))

print("\nSVM mistakes:")
print(svm_wrong.to_string(index=False))



new_messages = [
    "I forgot my password and cannot log into my account",
    "Where is my package?",
    "I want to cancel my order",
    "How can I change the address for my delivery?",
    "I want to create a new account",
    "Can I get a refund for my purchase?",
    "What payment methods do you accept?",
    "I want to track my refund"
]

new_messages_tfidf = vectorizer.transform(new_messages)

predictions = svm_model.predict(new_messages_tfidf)

print("\nPredictions for new messages:")

for message, prediction in zip(new_messages, predictions):
    print(f"\nMessage: {message}")
    print(f"Predicted intent: {prediction}")



joblib.dump(svm_model, "models/intent_classifier.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved!")

