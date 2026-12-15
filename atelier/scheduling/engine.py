"""Façade d'ordonnancement : résolution (heuristique ou CP-SAT), validation, indicateurs."""
from __future__ import annotations

import json
import tempfile
import time as _time
from datetime import datetime
from pathlib import Path

import pandas as pd

from atelier.scheduling import validator
from atelier.scheduling.heuristic import SchedulingError, run_heuristic
from atelier.scheduling.metrics import kpis, order_metrics
from atelier.scheduling.scenario import Scenario


def ortools_available() -> bool:
    try:
        import ortools  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def validate(scn: Scenario, schedule: pd.DataFrame, baseline: pd.DataFrame | None = None,
             replan_at: datetime | None = None) -> dict:
    """Validation INDÉPENDANTE du planning (ne fait pas confiance au solveur)."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        scn.write(folder)
        schedule.to_csv(folder / "schedule.csv", index=False)
        base_path = None
        if baseline is not None:
            base_path = folder / "baseline.csv"
            baseline.to_csv(base_path, index=False)
        return validator.validate(folder, folder / "schedule.csv", base_path, replan_at)


def _solve_cpsat(scn: Scenario, order_ids: list[str] | None, time_limit: float) -> tuple[str, pd.DataFrame | None, str]:
    from atelier.scheduling import solver_cp_sat
    with tempfile.TemporaryDirectory() as tmp:
        data_dir, out_dir = Path(tmp) / "data", Path(tmp) / "out"
        scn.write(data_dir)
        solver_cp_sat.solve(data_dir, out_dir, order_ids, time_limit)
        report = json.loads((out_dir / "solver_report.json").read_text(encoding="utf-8"))
        status = str(report.get("status", "UNKNOWN"))
        if status in ("OPTIMAL", "FEASIBLE") and (out_dir / "schedule.csv").exists():
            return status, pd.read_csv(out_dir / "schedule.csv"), report.get("message", "")
        return status, None, str(report.get("message", ""))


def solve(scn: Scenario, method: str = "heuristic", time_limit: float = 60.0,
          order_ids: list[str] | None = None) -> dict:
    """method : 'heuristic', 'cpsat' (avec repli heuristique) ou 'compare' (les deux)."""
    started = _time.time()
    notes: list[str] = []
    used, status, schedule = method, "FEASIBLE", None
    comparison: dict = {}

    def heuristic() -> pd.DataFrame:
        return run_heuristic(scn, order_ids=order_ids)

    if method in ("cpsat", "compare"):
        if not ortools_available():
            notes.append("OR-Tools n'est pas installé : repli sur l'heuristique.")
            used = "heuristic"
        else:
            t0 = _time.time()
            c_status, c_sched, msg = _solve_cpsat(scn, order_ids, time_limit)
            comparison["cpsat"] = {"status": c_status, "seconds": round(_time.time() - t0, 2)}
            if c_sched is not None:
                schedule, status, used = c_sched, c_status, "cpsat"
                comparison["cpsat"]["objective"] = kpis(scn, c_sched)["objective"]
            else:
                notes.append(f"CP-SAT n'a pas trouvé de planning ({c_status}) : repli sur l'heuristique. {msg}")
                used = "heuristic"
    if schedule is None or method == "compare":
        t0 = _time.time()
        h_sched = heuristic()
        comparison["heuristic"] = {"status": "FEASIBLE", "seconds": round(_time.time() - t0, 2),
                                   "objective": kpis(scn, h_sched)["objective"]}
        if schedule is None:
            schedule, status = h_sched, "FEASIBLE"
            used = "heuristic"
    validation = validate(scn, schedule)
    return {
        "method": used, "requested_method": method, "status": status, "schedule": schedule,
        "order_metrics": order_metrics(scn, schedule), "kpis": kpis(scn, schedule), "validation": validation,
        "comparison": comparison, "notes": notes, "seconds": round(_time.time() - started, 2),
    }


__all__ = ["solve", "validate", "SchedulingError", "ortools_available"]
