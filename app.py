import streamlit as st
import torch
from transformers import AutoTokenizer
from models.model import SentimentEmotionModel

st.title("🧠 AI for Mental Health - Sentiment & Emotion Detection")

model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Dummy model load (for demonstration)
num_labels = 3
model = SentimentEmotionModel(model_name, num_labels)
model.eval()

labels = ["Positive", "Neutral", "Negative"]

user_input = st.text_area("How are you feeling today?", "")

if st.button("Analyze"):
    if user_input.strip():
        inputs = tokenizer(user_input, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            logits = model(inputs["input_ids"], inputs["attention_mask"])
            pred = torch.argmax(logits, dim=1).item()
        st.subheader(f"Emotion Detected: **{labels[pred]}**")