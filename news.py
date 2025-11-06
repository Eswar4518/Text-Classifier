import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

import os

# Load the trained model and tokenizer safely
model = None
tokenizer = None
model_path = "news_classifier_rnn.h5"
tokenizer_candidates = ["tokenizer.pkl", "tokenizer.pickle", "tokenizer.bin"]
load_model_error = None

if os.path.exists(model_path):
    try:
        model = load_model(model_path)
    except Exception as e:
        model = None
        load_model_error = str(e)
else:
    load_model_error = f"Model file not found: {model_path}"

for tpath in tokenizer_candidates:
    if os.path.exists(tpath):
        try:
            with open(tpath, "rb") as handle:
                tokenizer = pickle.load(handle)
            tokenizer_path = tpath
            break
        except Exception:
            tokenizer = None
            tokenizer_path = tpath
else:
    tokenizer_path = None

max_len = 100  # Should match training

# ----- Enhanced CSS -----
st.markdown(
    """
    <style>
        .main {
            background: linear-gradient(110deg, #f0faff 15%, #e0f2e9 100%);
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .header-img {
            border-radius: 2em;
            margin-bottom: 1.5em;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, .15);
        }
        .big-title {
            font-size: 2.5em;
            font-weight: bold;
            color: #005577;
            margin-bottom: 0.2em;
        }
        .news-card {
            background-color: #f8fafb;
            border-radius: 1em;
            box-shadow: 0 4px 18px 0 rgba(44, 62, 80, 0.09);
            padding: 2em 1.6em;
            margin: 1.5em 0;
        }
        .stTextArea textarea {
            background-color: #e7f0fd;
            border-radius: 0.5em;
            font-size: 1.08em;
            border: 2px solid #0099cc;
        }
        .stButton>button {
            background-color: #0099cc;
            color: white;
            font-weight: 600;
            border-radius: 0.5em;
            padding: 0.375rem 1.25rem;
            font-size: 1.12em;
            transition: 0.2s;
        }
        .stButton>button:hover {
            background-color: #007799;
        }
        .pred-label {
            background-color: #017fee;
            color: white;
            display: inline-block;
            padding: 0.48em 1.25em;
            border-radius: 0.5em;
            font-size: 1.2em;
            margin-top: 1em;
        }
        .footer {
            margin-top: 2em;
            color: #7c7c7c;
            font-size: 0.9em;
        }
    </style>
""",
    unsafe_allow_html=True,
)

# ----- HEADER IMAGE -----
if os.path.exists("news_logo.png"):
    st.image("news_logo.png", width=120, caption="AI News Classifier")
else:
    st.markdown("### AI News Classifier")

# ----- Custom Title -----
st.markdown('<div class="big-title">📰 News Classifier</div>', unsafe_allow_html=True)

# Optional: Banner Image or section divider
if os.path.exists("headline_banner.jpg"):
    st.image(
        "headline_banner.jpg",
        use_container_width=True,
        caption="Classify Your News Articles Instantly",
    )
else:
    st.markdown("### Classify Your News Articles Instantly")

# ----- Instructions/Description -----
st.write(
    "**This tool uses a trained RNN model to predict the news category from your headline and body text.🔥**"
)

# ----- Main Card -----
st.markdown('<div class="news-card">', unsafe_allow_html=True)

user_input = st.text_area("✏️ Enter the headline + body:")

category_images = {
    0: "politics.png",
    1: "sports.png",
    2: "Bussiness.png",
    3: "Science.png",
}

category_names = {
    0: "Politics/World",
    1: "Sports",
    2: "Business/Economy",
    3: "Science/Tech",
}

# If model/tokenizer failed to load, show clear messages and avoid running predict
if model is None or tokenizer is None:
    st.warning(
        "Model or tokenizer not available. Please ensure 'news_classifier_rnn.h5' and a tokenizer file (e.g. tokenizer.pkl) exist in the app folder."
    )
    if model is None:
        st.write(f"Model load error: {load_model_error}")
    if tokenizer is None:
        st.write(f"Tokenizer file not found (tried: {tokenizer_candidates})")

if st.button("🧠 Classify"):
    if model is None or tokenizer is None:
        st.error("Cannot classify because the model or tokenizer is missing.")
    elif not user_input or user_input.strip() == "":
        st.info("Please enter some text to classify.")
    else:
        seq = tokenizer.texts_to_sequences([user_input])
        pad = pad_sequences(seq, maxlen=max_len)
        pred = model.predict(pad)
        idx = int(np.argmax(pred, axis=1)[0])  # 0-based index

        st.markdown(
            f'<div class="pred-label">Predicted class: <b>{category_names.get(idx, idx)}</b></div>',
            unsafe_allow_html=True,
        )
        img = category_images.get(idx)
        if img and os.path.exists(img):
            st.image(img, width=180, caption=f"Category: {category_names.get(idx)}")
        else:
            st.write("No category image available.")

st.markdown("</div>", unsafe_allow_html=True)

# ----- Footer with Icon -----
st.markdown(
    '<div class="footer">🚀 Powered by <b>AI & Streamlit</b></div>',
    unsafe_allow_html=True,
)
