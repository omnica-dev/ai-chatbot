"""
FastAPI server for AI-Powered Chatbot
Integrated with NLP Pipeline
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.model import ChatbotModel
import os
import json
import random

MODEL_DIR = "../models"
DATA_DIR = "../data"

app = FastAPI(title="AI-Powered Chatbot API")
chatbot = ChatbotModel(model_dir=MODEL_DIR)
chatbot.load_model()

# Load responses
with open(os.path.join(DATA_DIR, "responses.json"), "r") as f:
    responses_data = json.load(f)["responses"]

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    intent: str
    response: str

@app.get("/")
def health_check():
    return {"message": "AI Chatbot API is live!"}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not request.message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    
    intent = chatbot.predict_intent(request.message)
    response_list = responses_data.get(intent, ["Sorry, I didn't understand that."])
    response = random.choice(response_list)
    
    return {"intent": intent, "response": response}
