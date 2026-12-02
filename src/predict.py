import joblib
from responses import responses


# =========================
# Load trained model
# =========================

model = joblib.load("models/intent_classifier.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


# =========================
# Prediction function
# =========================

def predict_intent(message):

    message_tfidf = vectorizer.transform([message])

    prediction = model.predict(message_tfidf)

    return prediction[0]


# =========================
# Interactive chatbot
# =========================

print("===================================")
print("   Customer Support Assistant")
print("===================================")
print("Type 'exit' to quit.\n")


while True:

    message = input("Customer: ")

    if message.lower() == "exit":
        print("Goodbye!")
        break

    intent = predict_intent(message)

    response = responses.get(
        intent,
        "I'm sorry, I couldn't determine how to help with that."
    )

    print(f"\nIntent: {intent}")
    print(f"Assistant: {response}\n")