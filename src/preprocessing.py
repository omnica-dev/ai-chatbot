"""
Legacy preprocessing module for compatibility.
Delegates all preprocessing to nlp_pipeline.py
"""

from src.nlp_pipeline import NLPPipeline

# Alias for backward compatibility
Preprocessor = NLPPipeline
