# Author: Your Name
# Project: Fake News Detection System

import streamlit as st
import joblib
from preprocess import clean_text

model = joblib.load('outputs/model.joblib')
tfidf = joblib.load('outputs/vectorizer.joblib')

st.set_page_config(page_title="Fake News Detector", page_icon="📰")
st.title("📰 Fake News Detection System")
st.markdown("Paste any news article below to check if it's **Real or Fake**.")

user_input = st.text_area("News Article:", height=200,
                           placeholder="Paste news content here...")

if st.button("🔍 Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned = clean_text(user_input)
        vec  = tfidf.transform([cleaned])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]

        if pred == 1:
            st.success(f"✅ REAL News  (Confidence: {prob[1]*100:.1f}%)")
        else:
            st.error(f"🚨 FAKE News  (Confidence: {prob[0]*100:.1f}%)")