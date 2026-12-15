"""Replanification sur événement : panne machine, absence opérateur, commande urgente.

Règle de gel : toute opération dont le début est antérieur à l'instant de
replanification garde exactement sa machine, son opérateur et ses horaires
(contrôlé ensuite par le validateur indépendant).
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd

from atelier.scheduling.heuristic import run_heuristic
from atelier.scheduling.metrics import kpis, order_metrics
from atelier.scheduling.scenario import DISRUPTION_COLUMNS, FAMILIES, Scenario, build_operations

EVENT_TYPES = ("panne_machine", "absence_operateur", "commande_urgente")


def _next_event_id(scn: Scenario) -> str:
    return f"EVT{len(scn.t['disruptions']) + 1:03d}"


def suggest_event(scn: Scenario, baseline: pd.DataFrame, replan_at: datetime, kind: str) -> dict:
    """Événement par défaut sans conflit avec les opérations déjà commencées."""
    future = baseline[pd.to_datetime(baseline["start"]) >= replan_at]
    if kind == "commande_urgente":
        return {"type": kind, "family": FAMILIES[0], "quantity": 10, "due_date": None}
    col, label = ("machine_id", "panne_machine") if kind == "panne_machine" else ("operator_id", "absence_operateur")
    target = future[col].value_counts().index[0] if len(future) else baseline[col].iloc[0]
    frozen = baseline[(pd.to_datetime(baseline["start"]) < replan_at) & (baseline[col] == target)]
    start = replan_at
    if len(frozen):
        start = max(start, pd.to_datetime(frozen["end"]).max().to_pydatetime())
    start = start + timedelta(minutes=15)
    if start.time() > time(13, 0) or start.weekday() >= 5:
        nxt = start.date() + timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += timedelta(days=1)
        start = datetime.combine(nxt, time(9, 0))
    return {"type": label, "target": str(target), "start": start.strftime("%Y-%m-%d %H:%M"), "duration_minutes": 120}


def _add_event(scn: Scenario, event: dict, replan_at: datetime, frozen: pd.DataFrame) -> tuple[Scenario, str]:
    new = scn.copy()
    kind = event.get("type")
    if kind not in EVENT_TYPES:
        raise ValueError(f"Type d'événement inconnu : {kind}")
    eid = _next_event_id(new)
    if kind == "commande_urgente":
        family = event.get("family") or FAMILIES[0]
        if family not in FAMILIES:
            raise ValueError(f"Famille inconnue : {family}")
        qty = int(event.get("quantity") or 10)
        days = new.workdays
        due = event.get("due_date")
        if due is None:
            after = [d for d in days if d > replan_at.date()]
            due = after[min(1, len(after) - 1)].isoformat() if after else days[-1].isoformat()
        existing = new.t["orders"]["order_id"].astype(str)
        n = sum(1 for o in existing if o.startswith("OF_URGENT")) + 1
        oid = f"OF_URGENT_{n:02d}"
        next_op = int(new.t["operations"]["operation_id"].str.extract(r"(\d+)")[0].astype(int).max()) + 1
        new.t["orders"] = pd.concat([new.t["orders"], pd.DataFrame([{
            "order_id": oid, "product_family": family, "quantity": qty,
            "release_date": replan_at.date().isoformat(), "due_date": str(due), "priority": "haute",
            "material": "acier_A300", "variant": "standard", "plate_ids": ""}])], ignore_index=True)
        new.t["operations"] = pd.concat(
            [new.t["operations"], pd.DataFrame(build_operations(oid, family, qty, 0.5, next_op))], ignore_index=True)
        row = {"event_id": eid, "event_type": kind, "event_date": replan_at.date().isoformat(),
               "start_time": replan_at.strftime("%H:%M"), "end_time": "", "target_id": oid,
               "description": f"Commande urgente de {qty} pièces ({family}), échéance {due}"}
        label = f"Commande urgente {oid} ({qty} pièces, échéance {due})"
    else:
        start = datetime.strptime(str(event["start"]), "%Y-%m-%d %H:%M")
        end = start + timedelta(minutes=int(event.get("duration_minutes", 120)))
        if start < replan_at:
            raise ValueError("L'événement doit commencer à ou après l'instant de replanification.")
        if end.date() != start.date():
            raise ValueError("L'événement doit tenir dans une seule journée.")
        target = str(event["target"])
        col = "machine_id" if kind == "panne_machine" else "operator_id"
        valid = set(new.t["machines" if kind == "panne_machine" else "operators"][col])
        if target not in valid:
            raise ValueError(f"Cible inconnue : {target}")
        clash = frozen[(frozen[col] == target) & (pd.to_datetime(frozen["start"]) < end)
                       & (pd.to_datetime(frozen["end"]) > start)]
        if len(clash):
            raise ValueError(
                f"Une opération déjà commencée ({clash.iloc[0]['operation_id']}) chevauche l'événement : "
                "choisissez un début plus tardif.")
        what = "Panne" if kind == "panne_machine" else "Absence"
        row = {"event_id": eid, "event_type": kind, "event_date": start.date().isoformat(),
               "start_time": start.strftime("%H:%M"), "end_time": end.strftime("%H:%M"), "target_id": target,
               "description": f"{what} de {target} de {start:%H:%M} à {end:%H:%M}"}
        label = f"{what} de {target} le {start:%d/%m} de {start:%H:%M} à {end:%H:%M}"
    new.t["disruptions"] = pd.concat([new.t["disruptions"], pd.DataFrame([row], columns=DISRUPTION_COLUMNS)],
                                     ignore_index=True)
    return new, label


def replan(scn: Scenario, baseline: pd.DataFrame, replan_at: datetime, event: dict) -> dict:
    starts = pd.to_datetime(baseline["start"])
    frozen = baseline[starts < replan_at].copy()
    new_scn, label = _add_event(scn, event, replan_at, frozen)
    new_schedule = run_heuristic(new_scn, frozen=frozen, not_before=replan_at)

    old = baseline.set_index("operation_id")
    rows = []
    for r in new_schedule.itertuples(index=False):
        if r.operation_id not in old.index:
            status, o_m, o_s, o_e = "nouvelle", "", "", ""
        else:
            o = old.loc[r.operation_id]
            o_m, o_s, o_e = o.machine_id, o.start, o.end
            if pd.to_datetime(o.start) < replan_at:
                status = "gelée"
            elif (o_m, o_s, o.operator_id) == (r.machine_id, r.start, r.operator_id):
                status = "inchangée"
            else:
                status = "déplacée"
        rows.append({"operation_id": r.operation_id, "order_id": r.order_id, "machine_type": r.machine_type,
                     "status": status, "old_machine": o_m, "new_machine": r.machine_id, "old_start": o_s,
                     "new_start": r.start, "old_end": o_e, "new_end": r.end})
    comparison = pd.DataFrame(rows)
    before, after = kpis(scn, baseline), kpis(new_scn, new_schedule)
    m_before = order_metrics(scn, baseline).set_index("order_id")
    m_after = order_metrics(new_scn, new_schedule).set_index("order_id")
    delayed = [oid for oid in m_after.index if oid in m_before.index
               and m_after.loc[oid, "tardiness_days"] > m_before.loc[oid, "tardiness_days"]]
    counts = comparison["status"].value_counts().to_dict()
    explanation = [
        f"Événement : {label}.",
        f"Instant de replanification : {replan_at:%d/%m/%Y %H:%M}.",
        f"{counts.get('gelée', 0)} opérations déjà commencées sont conservées à l'identique.",
        f"{counts.get('déplacée', 0)} opérations futures ont été déplacées, "
        f"{counts.get('nouvelle', 0)} opérations nouvelles ont été planifiées.",
        f"Ordres dont le retard augmente : {', '.join(delayed) if delayed else 'aucun'}.",
        f"Fin du planning : {before['last_end']} → {after['last_end']}.",
    ]
    return {"scenario": new_scn, "schedule": new_schedule, "comparison": comparison, "kpis_before": before,
            "kpis_after": after, "order_metrics": order_metrics(new_scn, new_schedule), "explanation": explanation,
            "event_label": label, "delayed_orders": delayed, "frozen": int(len(frozen))}
