"""Ordonnancement : l'heuristique doit produire des plannings acceptés par le validateur INDÉPENDANT."""
from datetime import date, datetime

import pandas as pd

from atelier.scheduling import engine
from atelier.scheduling.heuristic import run_heuristic
from atelier.scheduling.metrics import kpis
from atelier.scheduling.replan import replan, suggest_event
from atelier.scheduling.scenario import build_scenario, workdays
from tests.helpers import fake_plates

START = date(2026, 12, 14)


def _scn():
    return build_scenario(fake_plates(), start=START)


def test_workdays_skip_weekends():
    days = workdays(date(2026, 12, 18), 3)  # vendredi
    assert [d.weekday() for d in days] == [4, 0, 1]


def test_scenario_is_deterministic():
    a, b = _scn(), _scn()
    pd.testing.assert_frame_equal(a.t["orders"], b.t["orders"])
    pd.testing.assert_frame_equal(a.t["operations"], b.t["operations"])


def test_scenario_orders_reference_plates():
    scn = _scn()
    assert scn.t["orders"]["plate_ids"].str.len().min() > 0
    assert scn.t["operations"]["processing_time_minutes"].between(20, 230).all()


def test_heuristic_schedule_passes_independent_validator():
    scn = _scn()
    schedule = run_heuristic(scn)
    assert len(schedule) == len(scn.t["operations"])
    result = engine.validate(scn, schedule)
    assert result["status"] == "PASS", result["errors"][:3]


def test_no_machine_or_operator_overlap():
    schedule = run_heuristic(_scn())
    schedule["s"], schedule["e"] = pd.to_datetime(schedule["start"]), pd.to_datetime(schedule["end"])
    for col in ("machine_id", "operator_id"):
        for _, g in schedule.groupby(col):
            g = g.sort_values("s")
            assert (g["s"].iloc[1:].values >= g["e"].iloc[:-1].values).all()


def test_kpis_have_expected_keys():
    scn = _scn()
    k = kpis(scn, run_heuristic(scn))
    assert k["operations"] == len(scn.t["operations"]) and k["makespan_minutes"] > 0
    assert all(0 <= m["utilization"] <= 1 for m in k["machine_load"])


def _replan(kind):
    scn = _scn()
    base = run_heuristic(scn)
    at = datetime(2026, 12, 16, 10, 0)
    event = suggest_event(scn, base, at, kind)
    out = replan(scn, base, at, event)
    return scn, base, at, out


def test_replan_freezes_started_operations_for_every_event():
    for kind in ("panne_machine", "absence_operateur", "commande_urgente"):
        _, base, at, out = _replan(kind)
        check = engine.validate(out["scenario"], out["schedule"], base, at)
        assert check["status"] == "PASS", (kind, check["errors"][:3])
        assert check["checks"]["frozen_operations_preserved"] == out["frozen"] > 0


def test_urgent_order_is_added_and_scheduled():
    _, base, _, out = _replan("commande_urgente")
    assert "OF_URGENT_01" in set(out["schedule"]["order_id"])
    assert (out["comparison"]["status"] == "nouvelle").sum() >= 3


def test_replan_rejects_event_before_freeze_instant():
    scn = _scn()
    base = run_heuristic(scn)
    at = datetime(2026, 12, 16, 10, 0)
    try:
        replan(scn, base, at, {"type": "panne_machine", "target": "M_PEI_01", "start": "2026-12-15 09:00", "duration_minutes": 60})
    except ValueError as exc:
        assert "instant de replanification" in str(exc)
    else:
        raise AssertionError("un événement antérieur au gel doit être refusé")


def test_replan_rejects_conflict_with_started_operation():
    scn = _scn()
    base = run_heuristic(scn)
    at = datetime(2026, 12, 16, 10, 0)
    started = base[pd.to_datetime(base["start"]) < at].sort_values("end").iloc[-1]
    ev = {"type": "panne_machine", "target": started.machine_id, "start": at.strftime("%Y-%m-%d %H:%M"), "duration_minutes": 60}
    if pd.to_datetime(started.end) > at:
        try:
            replan(scn, base, at, ev)
        except ValueError:
            return
        raise AssertionError("conflit avec une opération gelée non détecté")
