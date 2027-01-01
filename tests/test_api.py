from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health():
    response = client.get("/")
    assert response.status_code == 200
    assert "live" in response.json()["message"]

def test_chat():
    response = client.post("/chat", json={"message": "Hello"})
    assert response.status_code == 200
    assert "intent" in response.json()
    assert "response" in response.json()
