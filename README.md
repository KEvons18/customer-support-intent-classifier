# Customer Support Intent Classifier

A Streamlit app that predicts a customer's support intent from their message and returns a canned response.

- **Model:** Linear SVM (`LinearSVC`) over character-level TF-IDF (3–5 char n-grams)
- **Training:** `src/explore.py`
- **App:** `src/app.py`
- **Responses:** `src/responses.py`

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
streamlit run src/app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. **New app** → pick the repo and branch.
4. Main file path: `src/app.py`
5. Python version: **3.12** (must match the version the model was pickled with).
6. Deploy.

No secrets or environment variables are required.
