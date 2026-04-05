import streamlit as st
import joblib
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image

# ----------------------------
# Load Saved Objects
# ----------------------------
Vectorization = joblib.load("tfidf_vectorizer.joblib")
scaler = joblib.load("maxabs_scaler.joblib")
model = load_model("movie_sentiment_model.h5")

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Movie Sentiment Analyzer",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ----------------------------
# Background Styling
# ----------------------------
background_image = "assets/background.jpg"
st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url("{background_image}");
        background-size: cover;
        background-position: center;
    }}
    .stTextInput > div > input, .stTextArea > div > textarea {{
        padding: 12px;
        font-size: 16px;
        border-radius: 8px;
    }}
    .stButton > button {{
        background-color: #1f77b4;
        color: white;
        font-size: 16px;
        padding: 10px 20px;
        border-radius: 8px;
        border: none;
    }}
    .stButton > button:hover {{
        background-color: #105ca3;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------------
# Header
# ----------------------------
st.markdown(
    """
    <div style="text-align:center; background-color:rgba(255,255,255,0.85); padding:20px; border-radius:15px;">
        <h1 style="margin:0; font-family:sans-serif;">Movie Sentiment Analyzer</h1>
        <p style="margin:5px 0 0 0; font-size:18px;">Predict if a movie review is Positive or Negative</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("\n")  # spacing

# ----------------------------
# User Input
# ----------------------------
review = st.text_area(
    "Enter your movie review here:",
    height=150
)

# ----------------------------
# Prediction
# ----------------------------
if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a movie review to analyze.")
    else:
        # Transform input
        review_vec = Vectorization.transform([review])
        review_scaled = scaler.transform(review_vec)

        # Predict sentiment
        prediction = model.predict(review_scaled)[0][0]

        # Display result
        if prediction > 0.5:
            sentiment = "Positive"
            color = "#2ca02c"
        else:
            sentiment = "Negative"
            color = "#d62728"

        st.markdown(
            f"""
            <div style="text-align:center; background-color:rgba(255,255,255,0.85); padding:15px; border-radius:12px;">
                <h2 style="color:{color}; margin:0;">{sentiment}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )
