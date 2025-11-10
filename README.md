# AI for Mental Health (Sentiment & Emotion Detection)

This project uses a Transformer-based embedding + BiLSTM classification head to detect **sentiment** and **emotions** in user text. 
It is deployed using **Streamlit** for real-time interaction and visualization.

## Features
- Transformer embeddings (HuggingFace)
- BiLSTM classifier
- Multi-class emotion detection
- Streamlit UI for real-time use

## Run
```bash
pip install -r requirements.txt
streamlit run src/app.py
```