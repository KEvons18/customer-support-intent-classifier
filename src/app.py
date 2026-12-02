import streamlit as st
import joblib
from pathlib import Path


# =========================
# Paths
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "intent_classifier.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"


# =========================
# Load model
# =========================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


model, vectorizer = load_model()


# =========================
# Load responses
# =========================

from responses import responses


# =========================
# Page configuration
# =========================

st.set_page_config(
    page_title="Customer Support Assistant",
    page_icon="🤖",
    layout="centered"
)


# =========================
# Title
# =========================

st.title("🤖 Customer Support Assistant")

st.write(
    "Enter a customer message and the NLP model will "
    "predict the customer's intent."
)


# =========================
# User input
# =========================

message = st.text_area(
    "Customer message",
    placeholder="Example: I forgot my password...",
    height=120
)


# =========================
# Prediction
# =========================

if st.button("Predict Intent"):

    if not message.strip():

        st.warning("Please enter a customer message.")

    else:

        # Convert message to TF-IDF features
        message_tfidf = vectorizer.transform([message])

        # Predict intent
        intent = model.predict(message_tfidf)[0]

        # Get response
        response = responses.get(
            intent,
            "I'm sorry, I couldn't determine how to help with that."
        )

        # Display results
        st.subheader("Prediction")

        st.success(intent)

        st.subheader("Assistant Response")

        st.info(response)