import pytest
from src.preprocessing import Preprocessor

def test_clean_text():
    preprocessor = Preprocessor()
    assert preprocessor.clean_text("Hello, World!") == "hello world"
    assert preprocessor.clean_text("  Spaces  ") == "spaces"

def test_encode_decode_labels():
    preprocessor = Preprocessor()
    intents = ["greeting", "goodbye"]
    preprocessor.fit_encode_labels(intents)
    encoded = preprocessor.encode_labels(intents)
    decoded = [preprocessor.decode_label(e) for e in encoded]
    assert decoded == intents
