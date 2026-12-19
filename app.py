"""Streamlit web interface for the AI chatbot."""
import json, pickle, random, re
from pathlib import Path
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
with (BASE_DIR / "intents.json").open("r", encoding="utf-8") as f:
    INTENTS = json.load(f)
MODEL_PATH = BASE_DIR / "chatbot_model.pkl"

st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")
st.title("🤖 Personal AI Chatbot")
st.caption("An intent-based chatbot powered by TF-IDF and Logistic Regression")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train.py` in the project folder first.")
    st.stop()
with MODEL_PATH.open("rb") as f:
    model = pickle.load(f)
responses = {item["tag"]: item["responses"] for item in INTENTS["intents"]}

def clean(text):
    return re.sub(r"[^\w\s]", "", text.lower()).strip()

def reply_to(message):
    q = clean(message)
    if q in {"hello", "hi", "hey", "hii"}:
        return "greeting", "Hello! How can I help you?"
    if q == "help":
        return "help", "I can answer questions about AI, Machine Learning, Python and customer support."
    tag = model.predict([q])[0]
    confidence = float(max(model.predict_proba([q])[0])) if hasattr(model, "predict_proba") else 1.0
    if confidence < 0.25:
        return "unknown", "I am not sure I understood. Please ask about AI, Machine Learning, Python or customer support."
    return tag, random.choice(responses.get(tag, ["I recognized your message, but I do not have an answer for that topic yet."]))

if "messages" not in st.session_state:
    st.session_state.messages = [{"role":"assistant", "content":"Hi! I am your AI chatbot. Ask me something about AI, Python or Machine Learning."}]
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

prompt = st.chat_input("Type your message...")
if prompt:
    st.session_state.messages.append({"role":"user", "content":prompt})
    tag, answer = reply_to(prompt)
    st.session_state.messages.append({"role":"assistant", "content":answer})
    st.rerun()

with st.sidebar:
    st.header("About this project")
    st.write("This chatbot classifies user messages into intents using a TF-IDF vectorizer and Logistic Regression model.")
    st.subheader("Supported topics")
    for item in INTENTS["intents"]:
        st.write("• " + item["tag"].replace("_", " ").title())
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()
