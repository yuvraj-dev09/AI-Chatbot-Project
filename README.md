# AI Chatbot Project

## Features
- Intent classification using TF-IDF + Logistic Regression
- Command-line chatbot
- Streamlit graphical web interface
- JSON-based intents and responses
- Optional Kaggle CSV training data

## Setup (Windows / VS Code)
1. Open this folder in VS Code.
2. Open Terminal in VS Code.
3. Install dependencies: `python -m pip install -r requirements.txt`
4. Train the model: `python train.py`
5. Run terminal chatbot: `python chatbot.py`
6. Run GUI: `python -m streamlit run app.py`

You can also double-click `run_chatbot.bat` or `run_gui.bat`.

## Optional Kaggle dataset
Place `kaggle_intents.csv` in this folder. It must contain columns named `user_input` and `intent`. The training script works without this file and uses `intents.json`.

## Important
The printed holdout accuracy is an estimate based on the small available dataset. Add more varied, correctly labelled examples per intent and test on unseen questions before claiming production-level accuracy.
