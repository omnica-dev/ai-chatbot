"""
Train and save the AI-Powered Chatbot model
Using NLP Pipeline for preprocessing and embeddings
"""

import json
import os
from src.model import ChatbotModel

DATA_DIR = "../data"
MODEL_DIR = "../models"
os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------
# Load intents and patterns
# -----------------------------
with open(os.path.join(DATA_DIR, "intents.json"), "r") as f:
    intents_data = json.load(f)

patterns = []
tags = []

for intent in intents_data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(intent["tag"])

# -----------------------------
# Train model
# -----------------------------
chatbot = ChatbotModel(model_dir=MODEL_DIR)
chatbot.train(patterns, tags, n_neighbors=3)

# -----------------------------
# Save trained model
# -----------------------------
chatbot.save_model()
