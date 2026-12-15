"""Passerelle ML -> planning."""
from datetime import date

from atelier.scheduling import engine
from atelier.scheduling.quality import ABSTAIN_EXTRA_MINUTES, add_quality_operations, rework_minutes
from atelier.scheduling.scenario import build_scenario
from tests.helpers import fake_plates


def _predict(label, abstain=False):
    return lambda rows: [{"label": label, "confidence": 0.9, "abstain": abstain} for _ in rows]


def test_rework_depends_on_predicted_defects():
    bumps = rework_minutes([{"label": "Bumps"}] * 5)
    stains = rework_minutes([{"label": "Stains"}] * 5)
    assert bumps > stains


def test_abstention_adds_inspection_time():
    base = rework_minutes([{"label": "Stains", "abstain": False}] * 8)
    more = rework_minutes([{"label": "Stains", "abstain": True}] * 8)
    assert more - base == 8 * ABSTAIN_EXTRA_MINUTES


def test_quality_operation_is_last_and_schedulable():
    plates = fake_plates()
    scn = build_scenario(plates, start=date(2026, 12, 14))
    scn2, summaries = add_quality_operations(scn, plates, _predict("Z_Scratch"))
    assert len(summaries) == len(scn.t["orders"])
    ops = scn2.t["operations"]
    for oid, g in ops.groupby("order_id"):
        last = g.sort_values("sequence").iloc[-1]
        assert last.required_machine_type == "controle"
    result = engine.solve(scn2)
    assert result["validation"]["status"] == "PASS"
    assert result["kpis"]["operations"] == len(ops)


def test_different_predictions_change_the_schedule_workload():
    plates = fake_plates()
    scn = build_scenario(plates, start=date(2026, 12, 14))
    a, _ = add_quality_operations(scn, plates, _predict("Stains"))
    b, _ = add_quality_operations(scn, plates, _predict("Bumps"))
    assert b.t["operations"]["processing_time_minutes"].sum() > a.t["operations"]["processing_time_minutes"].sum()
