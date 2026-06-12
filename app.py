import streamlit as st
import tensorflow as tf
import joblib
import numpy as np
import random

from tensorflow.keras.preprocessing.sequence import (
    pad_sequences
)

import plotly.graph_objects as go

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Spam Shield",
    page_icon="🛡️",
    layout="wide"
)

# =====================================================
# LOAD FILES
# =====================================================

model = tf.keras.models.load_model(
    "models/gru_model.keras"
)

tokenizer = joblib.load(
    "models/tokenizer.pkl"
)

max_length = joblib.load(
    "models/max_length.pkl"
)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🛡️ Spam Shield")

    st.markdown("---")

    example_choice = st.selectbox(
        "⚡ Quick Test Center",
        [
            "Select Example",
            "Lottery Scam",
            "Bank OTP",
            "Friend Message",
            "Delivery Update",
            "Job Offer Scam"
        ]
    )

    example_messages = {

        "Lottery Scam":
        "Congratulations! You have won ₹5,00,000. Claim your reward now.",

        "Bank OTP":
        "Your SBI OTP is 567890. Do not share it with anyone.",

        "Friend Message":
        "Hey, are we still meeting after class today?",

        "Delivery Update":
        "Your Amazon package will be delivered tomorrow.",

        "Job Offer Scam":
        "Earn ₹50,000 per week from home. Limited seats available."
    }

    st.markdown("---")

    st.subheader("🚩 Common Spam Indicators")

    st.markdown("""
    - Free money offers
    - Lottery winnings
    - Urgent action requests
    - Suspicious links
    - Work-from-home scams
    - Claim reward messages
    """)

    st.markdown("---")

    tips = [
        "Never share OTPs with anyone.",
        "Avoid clicking unknown links.",
        "Verify job offers independently.",
        "Ignore lotteries you never entered.",
        "Check sender authenticity."
    ]

    st.info(
        "🛡️ Tip:\n\n" +
        random.choice(tips)
    )

# =====================================================
# TITLE
# =====================================================

st.title("📱 SMS Spam Detection")

st.write(
    "Analyze SMS messages and identify potential spam using Deep Learning."
)

st.markdown("---")

# =====================================================
# MESSAGE INPUT
# =====================================================

default_text = ""

if example_choice != "Select Example":
    default_text = example_messages[
        example_choice
    ]

message = st.text_area(
    "Enter SMS Message",
    value=default_text,
    height=180
)

# =====================================================
# MESSAGE STATISTICS
# =====================================================

if message:

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Words",
            len(message.split())
        )

    with col2:
        st.metric(
            "Characters",
            len(message)
        )

# =====================================================
# PREDICT
# =====================================================

if st.button("🔍 Analyze Message"):

    if len(message.strip()) == 0:

        st.warning(
            "Please enter a message."
        )

    else:

        sequence = tokenizer.texts_to_sequences(
            [message]
        )

        padded = pad_sequences(
            sequence,
            maxlen=max_length,
            padding="post"
        )

        prediction = model.predict(
            padded,
            verbose=0
        )

        spam_probability = float(
            prediction[0][0]
        )

        ham_probability = (
            1 - spam_probability
        )

        st.markdown("---")

        col1, col2 = st.columns(2)

        # ==========================================
        # RESULT CARD
        # ==========================================

        with col1:

            if spam_probability > 0.5:

                st.error(
                    "🚨 SPAM MESSAGE"
                )

            else:

                st.success(
                    "✅ SAFE MESSAGE"
                )

        # ==========================================
        # CONFIDENCE
        # ==========================================

        with col2:

            confidence = max(
                spam_probability,
                ham_probability
            ) * 100

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

        # ==========================================
        # RISK LEVEL
        # ==========================================

        st.subheader(
            "Risk Assessment"
        )

        if spam_probability < 0.20:

            st.success(
                "🟢 Very Safe"
            )

        elif spam_probability < 0.50:

            st.info(
                "🔵 Low Risk"
            )

        elif spam_probability < 0.80:

            st.warning(
                "🟡 Suspicious"
            )

        else:

            st.error(
                "🔴 Highly Suspicious"
            )

        # ==========================================
        # GAUGE
        # ==========================================

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=spam_probability * 100,
                title={
                    "text":
                    "Spam Risk (%)"
                },
                gauge={
                    "axis": {
                        "range": [0, 100]
                    }
                }
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ==========================================
        # BREAKDOWN
        # ==========================================

        st.subheader(
            "Probability Breakdown"
        )

        st.write(
            f"🚨 Spam Probability: {spam_probability*100:.2f}%"
        )

        st.progress(
            spam_probability
        )

        st.write(
            f"✅ Safe Probability: {ham_probability*100:.2f}%"
        )