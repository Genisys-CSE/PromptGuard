from app.app import app


def test_flask_demo_page_and_json_endpoint():
    client = app.test_client()
    page = client.get("/")
    assert page.status_code == 200
    assert b"PromptGuard" in page.data
    response = client.post("/api/check", json={"text": "A benign question about shipping rates."})
    assert response.status_code == 200
    result = response.get_json()
    assert result["mode"] in {"tfidf", "preprocess-only", "fusion"}
    assert "forward action" in result["forward_action"]


def test_flask_rejects_non_text_payload():
    response = app.test_client().post("/api/check", json={"text": ["not", "text"]})
    assert response.status_code == 400
