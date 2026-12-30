import pytest
from fastapi.testclient import TestClient

from app import main


client = TestClient(main.app)


class FakeRAGService:
    def answer_question(self, question: str, k: int = 4) -> dict:
        return {
            "answer": "Class 14 mein RAG aur vector databases cover hote hain.",
            "sources": [
                {
                    "source_id": 1,
                    "source": "course-outline.pdf",
                    "page_number": 6,
                    "distance": 0.42,
                }
            ],
        }


class BrokenRAGService:
    def answer_question(self, question: str, k: int = 4) -> dict:
        raise RuntimeError("Simulated service failure")


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_chat_returns_answer_and_source(monkeypatch):
    monkeypatch.setattr(
        main,
        "get_rag_service",
        lambda: FakeRAGService(),
    )

    response = client.post(
        "/chat",
        json={"question": "Class 14 mein kya parhaya jayega?"},
    )

    assert response.status_code == 200
    body = response.json()

    assert "RAG" in body["answer"]
    assert body["sources"][0]["source_id"] == 1
    assert body["sources"][0]["page_number"] == 6


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "Class 14?", "k": 0},
        {"question": "Class 14?", "k": 11},
    ],
)
def test_chat_rejects_invalid_input(payload):
    response = client.post("/chat", json=payload)

    assert response.status_code == 422


def test_chat_returns_502_when_service_fails(monkeypatch):
    monkeypatch.setattr(
        main,
        "get_rag_service",
        lambda: BrokenRAGService(),
    )

    response = client.post(
        "/chat",
        json={"question": "Class 14 mein kya parhaya jayega?"},
    )

    assert response.status_code == 502