"""API FastAPI v1 : données réelles, IA, ordonnancement, replanification validée, assistant."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Literal

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from atelier import __version__, paths
from atelier.api.security import ApiError, audit, auth_enabled, read_audit, require_key
from atelier.api.state import records, state
from atelier.ml import dataset
from atelier.ml.predict import InvalidInput, load_metrics
from atelier.scheduling import engine
from atelier.scheduling.heuristic import SchedulingError
from atelier.scheduling.quality import ACTIONS, REWORK_MINUTES_PER_PLATE
from atelier.scheduling.replan import replan, suggest_event

app = FastAPI(title="Atelier IA", version=__version__, docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])
V1 = "/api/v1"
guard = [Depends(require_key)]


@app.exception_handler(ApiError)
async def _api_error(_: Request, exc: ApiError):
    return JSONResponse(status_code=exc.status, content={"error": {"code": exc.code, "message": exc.message}})


@app.exception_handler(RequestValidationError)
async def _validation(_: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": {"code": "REQUETE_INVALIDE",
                        "message": "Requête invalide.", "details": json.loads(json.dumps(exc.errors(), default=str))[:5]}})


@app.on_event("startup")
def _startup() -> None:
    state.load()


# ---------------- schémas ----------------
class PredictRequest(BaseModel):
    rows: list[dict[str, float]] | None = Field(default=None, max_length=500)
    plate_ids: list[int] | None = Field(default=None, max_length=500)


class SolveRequest(BaseModel):
    method: Literal["heuristic", "cpsat", "compare"] = "heuristic"
    time_limit: float = Field(default=60, ge=1, le=600)


class RebuildRequest(BaseModel):
    n_orders: int = Field(default=30, ge=5, le=60)


class EventRequest(BaseModel):
    type: Literal["panne_machine", "absence_operateur", "commande_urgente"]
    target: str | None = None
    start: str | None = None
    duration_minutes: int = Field(default=120, ge=15, le=480)
    family: str | None = None
    quantity: int = Field(default=10, ge=1, le=60)
    due_date: str | None = None


class ProposeRequest(BaseModel):
    replan_at: str
    event: EventRequest


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=400)


def _need_scenario():
    if state.scenario is None:
        raise ApiError(503, "DATASET_ABSENT", state.data_error or "Dataset réel absent : lancez scripts/download_data.py.")
    return state.scenario


def _need_result() -> dict:
    _need_scenario()
    if state.result is None:
        raise ApiError(409, "AUCUN_PLANNING", "Aucun planning calculé : lancez d'abord la résolution.")
    return state.result


def _payload(result: dict) -> dict:
    return {"method": result["method"], "status": result["status"], "kpis": result["kpis"],
            "validation": result["validation"], "order_metrics": records(result["order_metrics"]),
            "schedule": records(result["schedule"]), "comparison": result.get("comparison", {}),
            "notes": result.get("notes", []), "seconds": result.get("seconds"),
            "suggested_replan_at": state.default_replan_at().strftime("%Y-%m-%d %H:%M")}


# ---------------- routes ----------------
@app.get(f"{V1}/health")
def health():
    return {"status": "ok", "version": __version__, "dataset_ready": state.plates is not None,
            "model_ready": state.model is not None, "llm_ready": bool(state.assistant and state.assistant.llm),
            "ortools": engine.ortools_available(), "auth_required": auth_enabled()}


@app.get(f"{V1}/meta", dependencies=guard)
def meta():
    return {"dataset": dataset.META, "source": dataset.source_info(), "data_error": state.data_error,
            "model_error": state.model_error, "assistant": state.assistant.status() if state.assistant else None,
            "faults": dataset.FAULTS, "features": dataset.FEATURES, "rework_minutes": REWORK_MINUTES_PER_PLATE,
            "actions": ACTIONS}


@app.get(f"{V1}/dataset/summary", dependencies=guard)
def dataset_summary():
    if state.plates is None:
        raise ApiError(503, "DATASET_ABSENT", state.data_error or "Dataset réel absent.")
    df = state.plates
    desc = df[dataset.FEATURES].describe().T[["mean", "std", "min", "50%", "max"]].round(3)
    desc.insert(0, "feature", desc.index)
    return {"quality": dataset.quality_report(df), "features": records(desc), "source": dataset.source_info(),
            "meta": dataset.META}


@app.get(f"{V1}/dataset/sample", dependencies=guard)
def dataset_sample(n: int = 12, fault: str | None = None):
    if state.plates is None:
        raise ApiError(503, "DATASET_ABSENT", state.data_error or "Dataset réel absent.")
    df = state.plates
    if fault:
        if fault not in dataset.FAULTS:
            raise ApiError(422, "DEFAUT_INCONNU", f"Défaut inconnu : {fault}")
        df = df[df["fault"] == fault]
    part = df.sample(min(max(n, 1), 50), random_state=None)
    rows = part[dataset.FEATURES + ["fault"]].copy()
    rows.insert(0, "plate_id", part.index.astype(int))
    return {"rows": records(rows)}


@app.get(f"{V1}/ml/metrics", dependencies=guard)
def ml_metrics():
    m = load_metrics()
    if m is None:
        raise ApiError(503, "MODELE_ABSENT", "Aucun modèle entraîné : lancez `python -m atelier.ml.train`.")
    return m


@app.post(f"{V1}/ml/predict", dependencies=guard)
def ml_predict(req: PredictRequest):
    if state.model is None:
        raise ApiError(503, "MODELE_ABSENT", state.model_error or "Modèle absent.")
    rows = req.rows
    truth = None
    if req.plate_ids:
        if state.plates is None:
            raise ApiError(503, "DATASET_ABSENT", "Dataset réel absent.")
        bad = [i for i in req.plate_ids if i < 0 or i >= len(state.plates)]
        if bad:
            raise ApiError(422, "PLAQUE_INCONNUE", f"Identifiants de plaques hors limites : {bad[:3]}")
        sub = state.plates.iloc[req.plate_ids]
        rows, truth = sub[dataset.FEATURES].to_dict("records"), sub["fault"].tolist()
    if not rows:
        raise ApiError(422, "REQUETE_INVALIDE", "Fournir `rows` ou `plate_ids`.")
    try:
        preds = state.model.predict_rows(rows)
    except InvalidInput as exc:
        raise ApiError(422, "ENTREE_INVALIDE", str(exc)) from None
    except Exception:  # noqa: BLE001
        audit("predict_error")
        raise ApiError(500, "ERREUR_MODELE", "Erreur interne du modèle.") from None
    for i, p in enumerate(preds):
        p["action"] = ACTIONS.get(p["label"])
        if truth:
            p["truth"] = truth[i]
    audit("predict", n=len(preds), abstentions=sum(p["abstain"] for p in preds))  # jamais les valeurs saisies
    return {"predictions": preds, "threshold": state.model.threshold}


@app.get(f"{V1}/scenario", dependencies=guard)
def get_scenario():
    scn = _need_scenario()
    return {"meta": scn.meta, "orders": records(scn.t["orders"]), "operations": records(scn.t["operations"]),
            "machines": records(scn.t["machines"]), "operators": records(scn.t["operators"]),
            "quality": state.quality, "quality_enabled": state.model is not None,
            "disruptions": records(scn.t["disruptions"])}


@app.post(f"{V1}/scenario/rebuild", dependencies=guard)
def rebuild(req: RebuildRequest):
    _need_scenario()
    state.rebuild_scenario(n_orders=req.n_orders)
    audit("scenario_rebuild", n_orders=req.n_orders)
    return {"ok": True}


@app.post(f"{V1}/schedule/solve", dependencies=guard)
def solve(req: SolveRequest):
    scn = _need_scenario()
    try:
        result = engine.solve(scn, req.method, req.time_limit)
    except SchedulingError as exc:
        raise ApiError(422, "PLANNING_IMPOSSIBLE", str(exc)) from None
    state.result, state.proposals, state.last_replan = result, {}, []
    audit("solve", method=result["method"], requested=req.method, status=result["status"],
          validation=result["validation"]["status"], operations=result["kpis"]["operations"])
    return _payload(result)


@app.get(f"{V1}/schedule", dependencies=guard)
def get_schedule():
    return _payload(_need_result())


@app.post(f"{V1}/replan/suggest", dependencies=guard)
def replan_suggest(kind: Literal["panne_machine", "absence_operateur", "commande_urgente"], replan_at: str | None = None):
    result = _need_result()
    at = datetime.strptime(replan_at, "%Y-%m-%d %H:%M") if replan_at else state.default_replan_at()
    return {"replan_at": at.strftime("%Y-%m-%d %H:%M"), "event": suggest_event(state.scenario, result["schedule"], at, kind)}


@app.post(f"{V1}/replan/propose", dependencies=guard)
def replan_propose(req: ProposeRequest):
    result = _need_result()
    try:
        at = datetime.strptime(req.replan_at, "%Y-%m-%d %H:%M")
        out = replan(state.scenario, result["schedule"], at, req.event.model_dump(exclude_none=True))
    except ValueError as exc:
        raise ApiError(422, "EVENEMENT_INVALIDE", str(exc)) from None
    except SchedulingError as exc:
        raise ApiError(422, "PLANNING_IMPOSSIBLE", str(exc)) from None
    validation = engine.validate(out["scenario"], out["schedule"], result["schedule"], at)
    pid = state.new_proposal(out, req.event.model_dump(exclude_none=True), at, validation)
    audit("replan_proposed", proposal=pid, event=req.event.type, validation=validation["status"])
    return {"proposal_id": pid, "status": "proposée", "event_label": out["event_label"], "explanation": out["explanation"],
            "kpis_before": out["kpis_before"], "kpis_after": out["kpis_after"], "validation": validation,
            "comparison": records(out["comparison"]), "schedule": records(out["schedule"]),
            "delayed_orders": out["delayed_orders"], "frozen": out["frozen"]}


def _proposal(pid: str) -> dict:
    p = state.proposals.get(pid)
    if p is None:
        raise ApiError(404, "PROPOSITION_INCONNUE", "Proposition de replanification introuvable.")
    if p["status"] != "proposée":
        raise ApiError(409, "PROPOSITION_CLOTUREE", f"Proposition déjà {p['status']}.")
    return p


@app.post(f"{V1}/replan/{{pid}}/approve", dependencies=guard)
def replan_approve(pid: str):
    p = _proposal(pid)
    if p["validation"]["status"] != "PASS":
        raise ApiError(409, "VALIDATION_ECHEC", "Le planning proposé ne passe pas la validation : application refusée.")
    out = p["result"]
    state.scenario = out["scenario"]
    state.result = {"method": "heuristic (replanification)", "status": "FEASIBLE", "schedule": out["schedule"],
                    "order_metrics": out["order_metrics"], "kpis": out["kpis_after"], "validation": p["validation"],
                    "comparison": {}, "notes": [out["event_label"]], "seconds": None}
    state.last_replan = out["explanation"]
    p["status"] = "appliquée"
    audit("replan_approved", proposal=pid, event=p["event"].get("type"))
    return _payload(state.result)


@app.post(f"{V1}/replan/{{pid}}/reject", dependencies=guard)
def replan_reject(pid: str):
    p = _proposal(pid)
    p["status"] = "rejetée"
    audit("replan_rejected", proposal=pid)
    return {"ok": True}


@app.post(f"{V1}/assistant/ask", dependencies=guard)
def ask(req: AskRequest):
    if state.assistant is None:
        raise ApiError(503, "ASSISTANT_ABSENT", "Assistant non initialisé.")
    res = state.assistant.answer(req.question, state.live_passages())
    audit("assistant_ask", chars=len(req.question), generated_by=res["generated_by"], grounding=res.get("grounding"))
    return res


@app.get(f"{V1}/assistant/status", dependencies=guard)
def assistant_status():
    return state.assistant.status() if state.assistant else {"llm_ready": False}


@app.get(f"{V1}/llm/report", dependencies=guard)
def llm_report():
    p = paths.MODELS / "minillm_report.json"
    if not p.exists():
        raise ApiError(503, "LLM_ABSENT", "Mini-LLM non entraîné : lancez `python -m atelier.llm.train`.")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get(f"{V1}/audit", dependencies=guard)
def get_audit(limit: int = 100):
    return {"events": read_audit(min(max(limit, 1), 500))}


DOC_WHITELIST = ["README.md", "ARCHITECTURE.md", "DATASET_CARD.md", "ML_REPORT.md", "MINI_LLM.md", "SECURITY.md"]


@app.get(f"{V1}/docs", dependencies=guard)
def docs_list():
    out = []
    for name in DOC_WHITELIST:
        p = (paths.ROOT / name) if name == "README.md" else (paths.DOCS / name)
        if p.exists():
            out.append(name)
    return {"docs": out}


@app.get(f"{V1}/docs/{{name}}", dependencies=guard)
def docs_get(name: str):
    if name not in DOC_WHITELIST:  # liste blanche : pas de lecture de chemin arbitraire
        raise ApiError(404, "DOCUMENT_INCONNU", "Document introuvable.")
    p = (paths.ROOT / name) if name == "README.md" else (paths.DOCS / name)
    if not p.exists():
        raise ApiError(404, "DOCUMENT_INCONNU", "Document introuvable.")
    return {"name": name, "markdown": p.read_text(encoding="utf-8")}


_dist = paths.ROOT / "frontend" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=str(_dist), html=True), name="frontend")
