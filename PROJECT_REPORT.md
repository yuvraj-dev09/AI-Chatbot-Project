# AI Chatbot Using Machine Learning

## 1. Introduction
This project implements an intent-based conversational chatbot. It accepts a user's text message, predicts the message category (intent), and selects a suitable response from a JSON knowledge base.

## 2. Objectives
- Build a simple conversational interface.
- Classify messages into predefined intents.
- Generate responses based on the predicted intent.
- Provide both command-line and browser-based interfaces.

## 3. Technologies Used
- Python
- Scikit-learn
- TF-IDF (Term Frequency-Inverse Document Frequency)
- Logistic Regression
- JSON for intent patterns and responses
- Streamlit for the graphical web interface

## 4. System Workflow
1. User enters a message.
2. The message is normalized (lowercase and punctuation removal).
3. TF-IDF converts text into numerical features.
4. Logistic Regression predicts the most likely intent.
5. The chatbot selects a response associated with that intent.
6. The response is displayed to the user.

## 5. Main Modules
- `intents.json`: stores intent tags, example patterns and responses.
- `train.py`: prepares training examples, trains and evaluates the classifier, and saves `chatbot_model.pkl`.
- `chatbot.py`: runs the command-line chatbot.
- `app.py`: provides the Streamlit web interface.

## 6. Supported Intents
Greeting, Goodbye, Thanks, Artificial Intelligence, Machine Learning, Python, Customer Support and Help.

## 7. Model
The model uses a Scikit-learn Pipeline containing a TF-IDF Vectorizer and Logistic Regression classifier. The training script prints a holdout accuracy estimate and then trains the final saved model using all available examples.

## 8. Sample Testing
| User input | Expected intent |
|---|---|
| What is AI? | artificial_intelligence |
| What is machine learning? | machine_learning |
| Explain Python | python |
| I need customer support | customer_support |
| Thank you | thanks |
| Bye | goodbye |

## 9. How to Run
Install dependencies with `python -m pip install -r requirements.txt`, then run `python train.py`. For terminal mode use `python chatbot.py`. For the browser interface use `python -m streamlit run app.py`.

## 10. Limitations and Future Scope
The current chatbot is an intent-classification prototype and can only answer topics represented in its training examples. Its measured holdout score is not a guarantee of real-world performance, especially with a small dataset. Future improvements can include more diverse labelled examples, multilingual support, spelling correction, a database for conversation history, and integration with a larger language model or verified FAQ knowledge base.

## 11. Conclusion
The project demonstrates a complete basic NLP chatbot pipeline: text preprocessing, feature extraction, intent classification, response selection and a user interface. It can be extended by adding more intents and training examples.
