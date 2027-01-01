# 🚀 Project 02: AI-Powered Chatbot

## 🧠 Overview

The **AI-Powered Chatbot** is an intelligent conversational agent designed to handle **context-aware conversations**, leveraging **transformer-based models** (e.g., Hugging Face’s `transformers`) and **Rasa-style dialogue management**.
It’s built with **FastAPI** for real-time interaction and fully containerized with **Docker** for scalable deployment.

This project demonstrates **modern NLP best practices**, including **preprocessing pipelines**, **embedding-based retrieval**, **conversation memory**, and **CI/CD automation**, all production-ready.

---

## ✨ Features

* 🗣 **Context-aware conversational AI** with embeddings & transformer models
* ⚡ **FastAPI REST API** for chat interface
* 🧹 **Text preprocessing pipeline** (tokenization, normalization, intent detection)
* 🧪 **Comprehensive test suite** with pytest
* 🐳 **Dockerized for deployment**
* 📓 **Jupyter notebooks** for data exploration, model fine-tuning, and evaluation
* 🧭 **Modular & extensible architecture**
* 🤖 **CI/CD pipeline** for automated testing and Docker deployment

---

## 🧰 Tech Stack

| Layer                           | Technology                                                    |
| ------------------------------- | ------------------------------------------------------------- |
| **Language**                    | Python 3.11+                                                  |
| **NLP / ML**                    | Hugging Face Transformers, SentenceTransformers, scikit-learn |
| **API Framework**               | FastAPI                                                       |
| **Data Handling**               | pandas, numpy                                                 |
| **Containerization**            | Docker                                                        |
| **Testing / CI/CD**             | pytest, GitHub Actions                                        |
| **Visualization / Exploration** | Jupyter Notebooks, matplotlib, seaborn                        |

---

## 📂 Project Structure

```
02_ai_chatbot/
├── Dockerfile
├── README.md
├── requirements.txt
├── .github/
│   └── workflows/
│       └── ci-cd.yml
├── data/
│   ├── intents.json
│   └── responses.json
├── models/
│   └── chatbot_model.pkl   # Serialized transformer or embedding model
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── api.py
│   ├── memory.py
│   └── utils.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_chat_demo.ipynb
├── scripts/
│   └── train_save_model.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_api.py
└── docs/
    └── architecture.md
```

---

## ⚡ Quick Start

### 1️⃣ Clone & Setup

```bash
git clone https://github.com/<your-username>/ai-chatbot.git
cd ai-chatbot
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Train / Load Model

```bash
python scripts/train_save_model.py
```

### 4️⃣ Run the API

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Visit: 👉 [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🧩 Docker Deployment

```bash
docker build -t ai-chatbot .
docker run -p 8000:8000 ai-chatbot
```

---

## ✅ Key Notes

* **`data/intents.json`** → defines intents, example utterances, and categories
* **`data/responses.json`** → maps intents to possible responses
* **`models/chatbot_model.pkl`** → serialized transformer or embedding-based model
* Supports **context tracking**, **multi-turn conversations**, and **custom knowledge injection**.

---
