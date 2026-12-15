"""API v1 (nécessite fastapi/httpx : exécutés par pytest et la CI, ignorés hors ligne).

Les données sont des fixtures de test injectées dans l'état applicatif ; le dataset réel n'est pas requis.
"""
import os
import tempfile
from pathlib import Path

from atelier.ml.dataset import FAULTS, FEATURES
from tests.helpers import fake_plates

try:
    from fastapi.testclient import TestClient
except Exception:  # fastapi/httpx absents
    TestClient = None


def _client() -> "TestClient":
    from atelier.api.app import app
    from atelier.api.state import state
    from atelier.llm.assistant import Assistant
    from atelier.ml.predict import DefectModel
    from atelier.ml.train import train

    df = fake_plates(300)
    df["fault"] = df[FAULTS].astype(int).idxmax(axis=1)
    tmp = tempfile.mkdtemp()
    train(df, Path(tmp), quick=True)
    state.plates, state.model, state.assistant = df, DefectModel.load(Path(tmp)), Assistant(None)
    state.rebuild_scenario()
    return TestClient(app)


def test_health_and_error_format():
    if TestClient is None:
        return
    c = _client()
    assert c.get("/api/v1/health").json()["status"] == "ok"
    r = c.get("/api/v1/schedule")  # aucun planning encore
    assert r.status_code == 409 and r.json()["error"]["code"] == "AUCUN_PLANNING"


def test_api_key_required_when_configured():
    if TestClient is None:
        return
    c = _client()
    os.environ["ATELIER_API_KEYS"] = "secret-1"
    try:
        assert c.get("/api/v1/meta").status_code == 401
        assert c.get("/api/v1/meta").json()["error"]["code"] == "NON_AUTHENTIFIE"
        assert c.get("/api/v1/meta", headers={"X-API-Key": "mauvaise"}).status_code == 401
        assert "secret-1" not in c.get("/api/v1/meta", headers={"X-API-Key": "mauvaise"}).text
        assert c.get("/api/v1/meta", headers={"X-API-Key": "secret-1"}).status_code == 200
        assert c.get("/api/v1/health").status_code == 200  # santé publique
    finally:
        del os.environ["ATELIER_API_KEYS"]


def test_predict_contract_and_validation():
    if TestClient is None:
        return
    c = _client()
    ok = c.post("/api/v1/ml/predict", json={"plate_ids": [0, 1]})
    assert ok.status_code == 200 and len(ok.json()["predictions"]) == 2
    bad = c.post("/api/v1/ml/predict", json={"rows": [{"X_Minimum": 1.0}]})
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "ENTREE_INVALIDE"
    assert c.post("/api/v1/ml/predict", json={"plate_ids": [10**6]}).json()["error"]["code"] == "PLAQUE_INCONNUE"


def test_solve_replan_approve_flow_requires_validation():
    if TestClient is None:
        return
    c = _client()
    s = c.post("/api/v1/schedule/solve", json={"method": "heuristic"}).json()
    assert s["validation"]["status"] == "PASS"
    sug = c.post("/api/v1/replan/suggest?kind=panne_machine").json()
    prop = c.post("/api/v1/replan/propose", json={"replan_at": sug["replan_at"], "event": sug["event"]}).json()
    assert prop["validation"]["status"] == "PASS" and prop["status"] == "proposée"
    # rien n'est appliqué tant que la proposition n'est pas validée
    assert c.get("/api/v1/schedule").json()["notes"] == s["notes"]
    applied = c.post(f"/api/v1/replan/{prop['proposal_id']}/approve")
    assert applied.status_code == 200
    again = c.post(f"/api/v1/replan/{prop['proposal_id']}/approve")
    assert again.status_code == 409 and again.json()["error"]["code"] == "PROPOSITION_CLOTUREE"
    actions = [e["action"] for e in c.get("/api/v1/audit").json()["events"]]
    assert "replan_proposed" in actions and "replan_approved" in actions


def test_rejected_proposal_leaves_schedule_unchanged():
    if TestClient is None:
        return
    c = _client()
    c.post("/api/v1/schedule/solve", json={"method": "heuristic"})
    before = c.get("/api/v1/schedule").json()["schedule"]
    sug = c.post("/api/v1/replan/suggest?kind=commande_urgente").json()
    prop = c.post("/api/v1/replan/propose", json={"replan_at": sug["replan_at"], "event": sug["event"]}).json()
    assert c.post(f"/api/v1/replan/{prop['proposal_id']}/reject").status_code == 200
    assert c.get("/api/v1/schedule").json()["schedule"] == before


def test_assistant_and_docs_whitelist():
    if TestClient is None:
        return
    c = _client()
    r = c.post("/api/v1/assistant/ask", json={"question": "Qu'est-ce que le makespan ?"}).json()
    assert r["sources"] and r["generated_by"]
    assert c.get("/api/v1/docs/..%2F..%2Fetc%2Fpasswd").status_code == 404
    assert c.post("/api/v1/assistant/ask", json={"question": "x"}).status_code == 422
