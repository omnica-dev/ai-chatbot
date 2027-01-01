"""
NLP Pipeline for AI-Powered Chatbot

Responsibilities:
- Text cleaning and normalization
- Tokenization
- Embedding generation using SentenceTransformer
- Label encoding for intent classification
"""

import re
from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder

class NLPPipeline:
    """
    End-to-end NLP preprocessing pipeline.
    """

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize the pipeline with an embedding model.

        Args:
            embedding_model (str): Hugging Face SentenceTransformer model name
        """
        self.embedding_model = SentenceTransformer(embedding_model)
        self.label_encoder = LabelEncoder()

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Lowercase, remove punctuation, extra spaces, and special characters.

        Args:
            text (str): raw input string

        Returns:
            str: cleaned string
        """
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """
        Simple whitespace tokenizer.

        Args:
            text (str): cleaned text

        Returns:
            List[str]: tokens
        """
        return text.split()

    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Convert text(s) into dense embeddings.

        Args:
            texts (Union[str, List[str]]): single string or list of strings

        Returns:
            np.ndarray: embedding(s)
        """
        if isinstance(texts, str):
            texts = [texts]
        cleaned = [self.clean_text(t) for t in texts]
        embeddings = self.embedding_model.encode(cleaned)
        return np.array(embeddings)

    def fit_labels(self, labels: List[str]) -> None:
        """
        Fit label encoder on intent labels.

        Args:
            labels (List[str]): list of intent tags
        """
        self.label_encoder.fit(labels)

    def encode_labels(self, labels: List[str]) -> np.ndarray:
        """
        Encode intent labels to integers.

        Args:
            labels (List[str]): list of intent tags

        Returns:
            np.ndarray: encoded integers
        """
        return self.label_encoder.transform(labels)

    def decode_label(self, encoded: int) -> str:
        """
        Decode integer label back to intent tag.

        Args:
            encoded (int): encoded label

        Returns:
            str: decoded intent tag
        """
        return self.label_encoder.inverse_transform([encoded])[0]

    def process(self, texts: List[str]) -> np.ndarray:
        """
        Full preprocessing + embedding pipeline.

        Args:
            texts (List[str]): list of input strings

        Returns:
            np.ndarray: embeddings
        """
        return self.encode(texts)
