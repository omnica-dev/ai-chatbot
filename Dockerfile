# AI-Powered Chatbot Dockerfile

FROM python:3.11-slim

WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install sentence-transformers scikit-learn

# Copy source, scripts, data
COPY src/ src/
COPY scripts/ scripts/
COPY data/ data/

# Expose API port
EXPOSE 8000

# Train model if not exists
RUN python scripts/train_save_model.py

# Run FastAPI
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
