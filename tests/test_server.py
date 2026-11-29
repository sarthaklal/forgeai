"""Tests for ForgeAI FastAPI server and Web Chat UI."""
import json
from fastapi.testclient import TestClient

from forgeai.llm.fake import FakeClient
from forgeai.server import app, load_agents


def test_server_health_and_chat():
    fake = FakeClient(default=json.dumps({
        "status": "answered",
        "answer": "Full-time employees can carry over up to 5 days of annual leave.",
        "clarification_request": "",
        "citations": [{"document_id": "leave_policy.md", "locator": "heading:Annual Leave", "excerpt": ""}],
    }))
    load_agents(llm_override=fake)
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "ForgeAI" in r_home.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert "hr-policy" in r_health.json()["agents"]

    r_agents = client.get("/api/agents")
    assert r_agents.status_code == 200
    assert len(r_agents.json()) >= 2

    r_chat = client.post("/api/chat", json={"agent_id": "hr-policy", "question": "How many leave days carry over?"})
    assert r_chat.status_code == 200
    assert r_chat.json()["status"] == "answered"


def test_agent_dict_citations_and_brackets():
    fake = FakeClient(default=json.dumps({
        "status": "success",
        "answer": {"summary": "Up to 5 days carryover", "limit": 5},
        "clarification_request": [],
        "citations": {"Leave Section": ["[1]"]},
    }))
    load_agents(llm_override=fake)
    client = TestClient(app)
    r = client.post("/api/chat", json={"agent_id": "hr-policy", "question": "Annual leave carryover days?"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered"
    assert "summary:" in body["answer"]
    assert len(body["citations"]) >= 1


def test_punctuation_only_query_handled_without_llm_call():
    fake = FakeClient()
    load_agents(llm_override=fake)
    client = TestClient(app)
    r = client.post("/api/chat", json={"agent_id": "hr-policy", "question": "???"})
    assert r.status_code == 200
    assert r.json()["status"] == "clarification_needed"
    assert len(fake.call_log) == 0
