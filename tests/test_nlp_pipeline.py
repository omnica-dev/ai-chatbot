import pytest
from src.nlp_pipeline import NLPPipeline

def test_clean_text():
    nlp = NLPPipeline()
    assert nlp.clean_text("Hello, World!") == "hello world"
    assert nlp.clean_text("Multiple   Spaces") == "multiple spaces"

def test_tokenize():
    nlp = NLPPipeline()
    tokens = nlp.tokenize("hello world")
    assert tokens == ["hello", "world"]

def test_labels():
    nlp = NLPPipeline()
    labels = ["greeting", "farewell"]
    nlp.fit_labels(labels)
    encoded = nlp.encode_labels(labels)
    decoded = [nlp.decode_label(e) for e in encoded]
    assert decoded == labels
