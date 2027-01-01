import pytest
from src.model import ChatbotModel

def test_train_predict():
    patterns = ["Hello", "Bye"]
    intents = ["greeting", "farewell"]
    model = ChatbotModel(model_dir="./")
    model.train(patterns, intents, n_neighbors=1)
    pred = model.predict_intent("Hello")
    assert pred in intents
