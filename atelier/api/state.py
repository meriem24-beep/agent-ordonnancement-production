"""État applicatif : données réelles, modèles, scénario et planning courant."""
from __future__ import annotations

import threading
import uuid
from datetime import datetime

import pandas as pd

from atelier.llm.assistant import Assistant
from atelier.llm.retrieval import Passage
from atelier.ml import dataset
from atelier.ml.predict import DefectModel, ModelUnavailable, load_metrics
from atelier.scheduling.quality import add_quality_operations
from atelier.scheduling.scenario import Scenario, build_scenario


def records(df: pd.DataFrame) -> list[dict]:
    return df.astype(object).where(pd.notna(df), None).to_dict("records")


class AppState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.plates: pd.DataFrame | None = None
        self.model: DefectModel | None = None
        self.model_error: str | None = None
        self.data_error: str | None = None
        self.scenario: Scenario | None = None
        self.quality: list[dict] = []
        self.result: dict | None = None
        self.proposals: dict[str, dict] = {}
        self.assistant: Assistant | None = None
        self.last_replan: list[str] = []

    # ---------- chargement ----------
    def load(self) -> None:
        with self.lock:
            try:
                self.plates = dataset.load_faults()
                self.data_error = None
            except dataset.DatasetUnavailable as exc:
                self.plates, self.data_error = None, str(exc)
            try:
                self.model, self.model_error = DefectModel.load(), None
            except ModelUnavailable as exc:
                self.model, self.model_error = None, str(exc)
            self.assistant = Assistant.create()
            if self.plates is not None:
                self.rebuild_scenario()

    def rebuild_scenario(self, n_orders: int = 30, start=None) -> Scenario:
        with self.lock:
            if self.plates is None:
                raise RuntimeError(self.data_error or "Dataset absent")
            scn = build_scenario(self.plates, n_orders=n_orders, start=start)
            self.quality = []
            if self.model is not None:
                scn, self.quality = add_quality_operations(
                    scn, self.plates, lambda rows: self.model.predict_rows(rows, explain=False))
            self.scenario, self.result, self.proposals, self.last_replan = scn, None, {}, []
            return scn

    # ---------- planning ----------
    def default_replan_at(self) -> datetime:
        days = self.scenario.workdays
        return datetime.combine(days[min(2, len(days) - 1)], datetime.min.time()).replace(hour=10)

    def live_passages(self) -> list[Passage]:
        """Contexte vivant donné à l'assistant : état réel de l'application."""
        out: list[Passage] = []
        m = load_metrics()
        if m:
            t = m["test"]
            out.append(Passage(
                f"Le meilleur modèle de classification est {m['best_model']}. Sur le jeu de test, le F1 macro vaut "
                f"{t['f1_macro']:.3f} et l'exactitude équilibrée {t['balanced_accuracy']:.3f}. Le modèle naïf obtient "
                f"un F1 macro de {t['baseline_dummy_f1_macro']:.3f}. Le seuil d'abstention est {t['abstention']['threshold']:.2f}.",
                "models/ml_metrics.json"))
        if self.result:
            k = self.result["kpis"]
            out.append(Passage(
                f"Le planning courant contient {k['orders']} ordres et {k['operations']} opérations, calculés par la méthode "
                f"{self.result['method']}. Le makespan est de {k['makespan_minutes']} minutes, {k['late_orders']} ordres sont "
                f"en retard, le retard pondéré vaut {k['weighted_tardiness']}. La validation indépendante donne "
                f"{self.result['validation']['status']}.", "planning courant"))
        if self.last_replan:
            out.append(Passage("Dernière replanification : " + " ".join(self.last_replan), "dernière replanification"))
        return out

    def new_proposal(self, result: dict, event: dict, replan_at: datetime, validation: dict) -> str:
        pid = uuid.uuid4().hex[:8]
        self.proposals[pid] = {"id": pid, "status": "proposée", "event": event, "replan_at": replan_at,
                               "result": result, "validation": validation,
                               "created": datetime.now().isoformat(timespec="seconds")}
        return pid


state = AppState()
