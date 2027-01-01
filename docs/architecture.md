
# 🧠 AI Chatbot – System Architecture

## 📘 Overview
The **AI-Powered Chatbot** is a modular, extensible conversational AI system that combines **NLP preprocessing**, **intent classification**, and **response generation** into a clean, production-ready architecture.

It’s built to demonstrate scalable design, testability, and real-world ML deployment workflows using **FastAPI**, **Docker**, and **Python 3.11+**.

---

## 🧩 High-Level Architecture

```

```
    ┌───────────────────────────┐
    │        User Input         │
    └────────────┬──────────────┘
                 │
                 ▼
    ┌───────────────────────────┐
    │    NLP Preprocessing      │
    │ (tokenization, lemmatize) │
    └────────────┬──────────────┘
                 │
                 ▼
    ┌───────────────────────────┐
    │  Embedding / Vectorizer   │
    │   (TF-IDF or spaCy)       │
    └────────────┬──────────────┘
                 │
                 ▼
    ┌───────────────────────────┐
    │  Intent Classification    │
    │  (ML model or neural net) │
    └────────────┬──────────────┘
                 │
                 ▼
    ┌───────────────────────────┐
    │   Response Selection      │
    │  (rules / templates / LM) │
    └────────────┬──────────────┘
                 │
                 ▼
    ┌───────────────────────────┐
    │     API Response JSON     │
    └───────────────────────────┘
```

````

---

## ⚙️ Components

### **1. Data Layer (`data/`)**
Contains datasets used for model training and runtime responses:
- `intents.json` – maps user patterns to labeled intents.
- `responses.json` – defines response templates for each intent.
- (Optional) `embedding_cache.pkl` for precomputed embeddings.

---

### **2. Preprocessing Layer (`src/nlp_pipeline.py`)**
Handles all text normalization steps:
- Tokenization
- Lemmatization / stemming
- Stopword removal
- Vectorization via TF-IDF or word embeddings

Each step is modularized for easy replacement or upgrading (e.g., swapping TF-IDF for transformer embeddings).

---

### **3. Model Layer (`src/model.py`)**
Implements training, prediction, and serialization of the chatbot model:
- Uses **scikit-learn** classifier (e.g., LogisticRegression, SVM, or RandomForest)
- Saves trained model as a `.pkl` file for fast reload
- Exposes `.predict_intent(text)` and `.load_model()` methods

---

### **4. API Layer (`src/api.py`)**
Provides a REST interface using **FastAPI**:
- `/` → health check
- `/chat` → returns chatbot response
- Input: `{ "message": "Hi there" }`
- Output: `{ "intent": "greeting", "response": "Hello!" }`

---

### **5. Notebook Layer (`notebooks/`)**
For data exploration, model experimentation, and demos:
- `01_data_exploration.ipynb` → explore intents & patterns
- `02_model_training.ipynb` → model building and evaluation
- `03_chat_demo.ipynb` → interactive chatbot demo

---

### **6. Deployment Layer**
- **Dockerized** for consistent environment setup and deployment.
- **CI/CD Integration** via GitHub Actions runs:
  - `pytest` for tests
  - `flake8` for linting
  - Auto-build and deploy (optional)

---

## 🧱 Data Flow

1. User sends message → API receives text  
2. Message passes through `nlp_pipeline` for preprocessing  
3. Model predicts intent  
4. Response retrieved from `responses.json`  
5. API returns structured JSON output  

---

## 🧪 Testing Architecture
Test suite covers:
- Data pipeline integrity
- Model inference accuracy
- API endpoint behavior
- Edge case handling (e.g., unknown intent)

Run tests with:
```bash
pytest -v --disable-warnings
````

---

## 📦 Deployment Overview

### **Docker Workflow**

```bash
docker build -t ai-chatbot .
docker run -p 8000:8000 ai-chatbot
```

### **CI/CD**

Located in `.github/workflows/ci.yml`:

* Installs dependencies
* Runs lint and tests
* Builds Docker image (if tests pass)
* Deploys to registry or server (configurable)

---

## 🧭 Future Extensions

* Transformer-based embeddings (e.g., BERT, SentenceTransformers)
* Context-aware dialogue management (RNN or LLM fine-tune)
* Persistent user session memory
* Integration with messaging platforms (Slack, Telegram, Discord)

---

## 🏁 Summary

This architecture balances **simplicity, modularity, and real-world scalability**.
It’s designed to evolve — starting from an ML-based intent recognizer and scaling into a context-aware conversational agent.





