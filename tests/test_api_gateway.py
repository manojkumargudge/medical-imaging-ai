"""Hosted demo authentication and actor attribution with the normal API entry points."""

from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from test_api import THRESHOLDS, FakeDb, FakeOrthanc
from test_api_uploads import png, send
from test_worker import dx

from src.api import studies
from src.api.app import Services, create_app, load_thresholds

ORIGIN = "https://demo.example.org"
SECRET = "a" * 64


@pytest.fixture
def hosted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, FakeDb]:
    monkeypatch.setenv("DEMO_GATEWAY_REQUIRED", "1")
    monkeypatch.setenv("DEMO_GATEWAY_SECRET", SECRET)
    monkeypatch.setenv("DEMO_ORIGIN", ORIGIN)
    monkeypatch.setenv("DEMO_REVIEWERS", "reviewer")
    orthanc, db = FakeOrthanc(), FakeDb()
    orthanc.add("s", "1.1", {"DX": [dx(1)]})
    db.add_result("1.1", studies.CLASSIFIER, instances=[{"labels": {}}])
    app = create_app(Services(orthanc, db, tmp_path, load_thresholds(THRESHOLDS)))
    return TestClient(app), db


def test_untrusted_gateway_identity_is_rejected(hosted: tuple[TestClient, FakeDb]) -> None:
    client, _ = hosted
    assert client.get("/api/studies").status_code == 401
    assert client.get("/api/studies", headers={"X-Demo-User": "reviewer"}).status_code == 401
    assert client.get("/api/health").json() == {"ok": True}
    assert (
        client.get(
            "/api/studies",
            headers=[
                ("X-Demo-User", "reviewer"),
                ("X-Demo-Gateway-Secret", SECRET),
                ("X-Demo-Gateway-Secret", SECRET),
            ],
        ).status_code
        == 401
    )


def test_viewer_is_read_only(hosted: tuple[TestClient, FakeDb]) -> None:
    client, db = hosted
    client.headers.update({"X-Demo-Gateway-Secret": SECRET, "X-Demo-User": "viewer"})
    assert client.get("/api/studies").status_code == 200
    assert client.get("/api/audit").status_code == 403
    client.headers["Origin"] = ORIGIN
    assert send(client, png()).status_code == 403
    assert db.upload_rows == []


def test_reviewer_actions_use_authenticated_identity(hosted: tuple[TestClient, FakeDb]) -> None:
    client, db = hosted
    client.headers.update({"X-Demo-Gateway-Secret": SECRET, "X-Demo-User": "reviewer"})
    assert send(client, png()).status_code == 403
    client.headers["Origin"] = "https://other.example.org"
    assert send(client, png()).status_code == 403
    client.headers["Origin"] = ORIGIN
    assert send(client, png(), uploader="impersonated").status_code == 201
    assert db.upload_rows[0]["uploader"] == "reviewer"
    assert db.audit_rows[0]["actor"] == "reviewer"
    assert db.audit_rows[0]["details"]["uploader_verified"] is True
    review = client.post(
        "/api/studies/s/reviews",
        json={
            "reviewer": "impersonated",
            "decision": "approve",
            "submit_token": str(uuid4()),
            "inference_result_id": 1,
        },
    )
    assert review.status_code == 201
    assert review.json()["review"]["reviewer"] == "reviewer"
    assert db.audit_rows[1]["actor"] == "reviewer"
    assert db.audit_rows[1]["details"]["reviewer_verified"] is True
    assert client.get("/api/audit").headers["Cache-Control"] == "no-store"


def test_review_write_requires_gateway_before_study_lookup(
    hosted: tuple[TestClient, FakeDb],
) -> None:
    client, _ = hosted
    response = client.post(
        "/api/studies/unknown/reviews",
        json={
            "reviewer": "impersonated",
            "decision": "approve",
            "submit_token": str(uuid4()),
            "inference_result_id": 1,
        },
    )
    assert response.status_code == 401
