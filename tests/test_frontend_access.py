"""单页面访问和浏览器跨域协议验证，不调用真实外部服务。"""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings
from app.main import create_app


@pytest.mark.parametrize("origin", ["null", "http://127.0.0.1:5500", "http://localhost:5500"])
def test_browser_preflight_allows_local_upload_headers(client, origin):
    response = client.options(
        "/api/v1/knowledge-bases/1/documents",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,idempotency-key",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
    assert "access-control-allow-credentials" not in response.headers
    assert "idempotency-key" in response.headers["access-control-allow-headers"].lower()


def test_browser_preflight_rejects_unknown_origin(client):
    response = client.options(
        "/api/v1/knowledge-bases",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_browser_preflight_does_not_allow_cross_origin_delete(client):
    response = client.options(
        "/api/v1/knowledge-bases/1/documents/1",
        headers={"Origin": "null", "Access-Control-Request-Method": "DELETE"},
    )
    assert response.status_code == 400


def test_cors_exposes_upload_id_and_request_id(client, kb_id):
    response = client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        headers={"Origin": "null", "Idempotency-Key": "frontend-test-upload"},
        files={"file": ("notes.txt", "报销材料包括发票。".encode(), "text/plain")},
    )
    assert response.status_code == 201
    assert response.headers["access-control-allow-origin"] == "null"
    assert response.headers["idempotency-key"] == "frontend-test-upload"
    assert response.headers["x-request-id"]
    exposed = {item.strip().lower() for item in response.headers["access-control-expose-headers"].split(",")}
    assert {"x-request-id", "idempotency-key"} <= exposed


def test_cors_headers_survive_body_limit_error(client):
    response = client.post(
        "/api/v1/knowledge-bases",
        headers={"Origin": "null", "Content-Length": str(3 * 1024 * 1024)},
        content=b"{}",
    )
    assert response.status_code == 413
    assert response.headers["access-control-allow-origin"] == "null"
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"


def test_cors_origin_setting_overrides_local_defaults(monkeypatch, runtime):
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", '["https://knowledge.example"]')
    settings = Settings(_env_file=None, upload_dir=runtime.settings.upload_dir)
    with TestClient(create_app(settings, runtime)) as client:
        accepted = client.options(
            "/api/v1/knowledge-bases",
            headers={"Origin": "https://knowledge.example", "Access-Control-Request-Method": "POST"},
        )
        rejected = client.options(
            "/api/v1/knowledge-bases",
            headers={"Origin": "null", "Access-Control-Request-Method": "POST"},
        )
    assert accepted.status_code == 200
    assert rejected.status_code == 400


def test_cors_wildcard_configuration_is_rejected():
    with pytest.raises(ValidationError, match="CORS_ALLOW_ORIGINS"):
        Settings(_env_file=None, cors_allow_origins=["*"])


def test_homepage_serves_only_explicit_html_file(client, monkeypatch, tmp_path):
    page = tmp_path / "index.html"
    page.write_text("<!doctype html><html><body>Knowledge</body></html>", encoding="utf-8")
    (tmp_path / ".env").write_text("PRIVATE_TEST_TOKEN=should-not-be-served", encoding="utf-8")
    monkeypatch.setattr("app.main.FRONTEND_PATH", page)
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.text == page.read_text(encoding="utf-8")
    for path in ("/.env", "/frontend/.env", "/frontend/../.env", "/app/core/config.py"):
        denied = client.get(path)
        assert denied.status_code == 404
        assert "PRIVATE_TEST_TOKEN" not in denied.text


def test_missing_frontend_returns_404(client, monkeypatch, tmp_path):
    monkeypatch.setattr("app.main.FRONTEND_PATH", tmp_path / "missing.html")
    assert client.get("/").status_code == 404
