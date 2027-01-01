"""
Chatbot model training and inference using NLP Pipeline
"""

import os
import pickle
from typing import List
from sklearn.neighbors import KNeighborsClassifier
from src.nlp_pipeline import NLPPipeline
import numpy as np

class ChatbotModel:
    """
    Wrapper for training and predicting chatbot intents
    """

    def __init__(self, model_dir: str = "../models"):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.nlp = NLPPipeline()
        self.classifier = None

    def train(self, patterns: List[str], intents: List[str], n_neighbors: int = 3) -> None:
        """
        Train the KNN classifier on embedded patterns
        
        Args:
            patterns (List[str]): list of user patterns
            intents (List[str]): corresponding intent tags
            n_neighbors (int): KNN neighbors
        """
        embeddings = self.nlp.process(patterns)
        self.nlp.fit_labels(intents)
        labels = self.nlp.encode_labels(intents)
        self.classifier = KNeighborsClassifier(n_neighbors=n_neighbors)
        self.classifier.fit(embeddings, labels)

    def predict_intent(self, text: str) -> str:
        """
        Predict intent for a single input text
        
        Args:
            text (str): user input
        
        Returns:
            str: predicted intent
        """
        embedding = self.nlp.process([text])
        pred_label = self.classifier.predict(embedding)[0]
        return self.nlp.decode_label(pred_label)

    def save_model(self, filename: str = "chatbot_model.pkl") -> None:
        """
        Save classifier and NLP pipeline
        """
        path = os.path.join(self.model_dir, filename)
        with open(path, "wb") as f:
            pickle.dump({
                "classifier": self.classifier,
                "nlp_pipeline": self.nlp
            }, f)
        print(f"Saved model to {path}")

    def load_model(self, filename: str = "chatbot_model.pkl") -> None:
        """
        Load classifier and NLP pipeline from file
        """
        path = os.path.join(self.model_dir, filename)
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.classifier = data["classifier"]
        self.nlp = data["nlp_pipeline"]
        print(f"Loaded model from {path}")
