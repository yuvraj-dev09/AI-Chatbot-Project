"""Command-line AI intent chatbot."""
import json
import pickle
import random
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
with (BASE_DIR / "intents.json").open("r", encoding="utf-8") as f:
    intent_data = json.load(f)
model_path = BASE_DIR / "chatbot_model.pkl"
if not model_path.exists():
    raise SystemExit("Model not found. Run: python train.py")
with model_path.open("rb") as f:
    model = pickle.load(f)

responses = {item["tag"]: item["responses"] for item in intent_data["intents"]}

# A small confidence guard prevents very unrelated questions from receiving
# a confidently incorrect answer. Tune only after testing your own dataset.
CONFIDENCE_THRESHOLD = 0.25

def clean_text(text):
    return re.sub(r"[^\w\s]", "", text.lower()).strip()

def get_reply(question):
    if question in {"hello", "hi", "hey", "hii"}:
        return "greeting", "Hello! How can I help you?"
    if question == "help":
        return "help", "I can answer questions about AI, Machine Learning, Python and customer support."

    tag = model.predict([question])[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(max(model.predict_proba([question])[0]))
        if confidence < CONFIDENCE_THRESHOLD:
            return "unknown", "Sorry, I am not sure I understood. Try asking about AI, Machine Learning, Python or customer support."
    options = responses.get(tag)
    if not options:
        return tag, "I recognized your message, but I do not have a response for that topic yet."
    return tag, random.choice(options)

def main():
    print("=" * 52)
    print("             WELCOME TO MY AI CHATBOT")
    print("=" * 52)
    name = input("What is your name? ").strip().title() or "Friend"
    print(f"\nHello {name}! I am your personal AI chatbot.")
    print("Ask me about AI, Machine Learning, Python or customer support.")
    print("Type 'help' for topics and 'bye' to exit.\n")
    while True:
        try:
            raw = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print(f"\nBot: Goodbye {name}! Have a great day!")
            break
        question = clean_text(raw)
        if not question:
            print("Bot: Please type a question.")
            continue
        if question in {"bye", "goodbye", "exit", "quit"}:
            print(f"Bot: Goodbye {name}! Have a great day!")
            break
        if question == "help":
            print("Bot: Topics: Greetings, Python, Artificial Intelligence, Machine Learning, Customer Support and Thanks.")
            continue
        tag, reply = get_reply(question)
        print(f"Predicted Intent: {tag}")
        print("Bot:", reply)

if __name__ == "__main__":
    main()
