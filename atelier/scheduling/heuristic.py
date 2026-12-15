"""Ordonnanceur heuristique (liste, échéance d'abord) : base de référence et secours.

Respecte les mêmes contraintes que le validateur indépendant : une machine et un
opérateur qualifié par opération, calendriers, précédences, non-chevauchement,
temps de réglage dépendants de la séquence, pannes et absences, gel des
opérations déjà commencées lors d'une replanification.
Il sert (1) de point de comparaison pour CP-SAT, (2) de solution de secours quand
CP-SAT ne trouve rien dans le temps imparti.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd

from atelier.scheduling.scenario import TS, Scenario

WEIGHT = {"haute": 5, "normale": 3, "basse": 1}
SCHEDULE_COLUMNS = ["operation_id", "order_id", "sequence", "machine_id", "operator_id", "start", "end",
                    "duration_minutes", "machine_type", "product_family"]


class SchedulingError(RuntimeError):
    pass


def _dt(d: date, t: str) -> datetime:
    return datetime.combine(d, time.fromisoformat(str(t)))


def disruption_blocks(disruptions: pd.DataFrame, kind: str) -> dict[str, list[tuple[datetime, datetime]]]:
    out: dict[str, list[tuple[datetime, datetime]]] = {}
    for e in disruptions.itertuples(index=False):
        if e.event_type == kind and pd.notna(e.start_time) and pd.notna(e.end_time):
            d = date.fromisoformat(str(e.event_date))
            out.setdefault(str(e.target_id), []).append((_dt(d, e.start_time), _dt(d, e.end_time)))
    return out


def run_heuristic(scn: Scenario, *, order_ids: list[str] | None = None,
                  frozen: pd.DataFrame | None = None, not_before: datetime | None = None) -> pd.DataFrame:
    T = scn.t
    orders = T["orders"]
    ops = T["operations"]
    if order_ids:
        orders = orders[orders.order_id.isin(order_ids)]
        ops = ops[ops.order_id.isin(order_ids)]
    family_of = dict(zip(orders.order_id, orders.product_family))
    due_of = dict(zip(orders.order_id, orders.due_date))
    prio_of = dict(zip(orders.order_id, orders.priority))
    release_of = dict(zip(orders.order_id, orders.release_date))

    machines = {str(r.machine_id): r for r in T["machines"].itertuples(index=False)}
    operators = {str(r.operator_id): r for r in T["operators"].itertuples(index=False)}
    by_type: dict[str, list[str]] = {}
    for mid, m in machines.items():
        by_type.setdefault(str(m.machine_type), []).append(mid)
    tool_of_machine = {mid: str(m.tool_id) for mid, m in machines.items()}
    skilled: dict[str, list[str]] = {}
    for oid, o in operators.items():
        for s in str(o.skills).split(";"):
            skilled.setdefault(s, []).append(oid)
    setup = {(str(r.machine_type), str(r.from_product_family), str(r.to_product_family)): int(r.setup_time_minutes)
             for r in T["setup_times"].itertuples(index=False)}
    days = scn.workdays
    down = disruption_blocks(T["disruptions"], "panne_machine")
    absent = disruption_blocks(T["disruptions"], "absence_operateur")

    busy: dict[str, list[tuple[datetime, datetime]]] = {o: [] for o in operators}
    m_last: dict[str, tuple[datetime, str]] = {}
    rows: list[dict] = []
    done_end: dict[str, datetime] = {}
    frozen_ids: set[str] = set()

    if frozen is not None and len(frozen):
        for r in frozen.itertuples(index=False):
            s, e = datetime.fromisoformat(str(r.start)), datetime.fromisoformat(str(r.end))
            frozen_ids.add(str(r.operation_id))
            rows.append({c: getattr(r, c) for c in SCHEDULE_COLUMNS})
            busy.setdefault(str(r.operator_id), []).append((s, e))
            prev = m_last.get(str(r.machine_id))
            if prev is None or e > prev[0]:
                m_last[str(r.machine_id)] = (e, str(r.product_family))
            done_end[str(r.order_id)] = max(done_end.get(str(r.order_id), e), e)

    def find_start(ready: datetime, dur: int, mid: str, oid: str, fam: str) -> datetime | None:
        m, o = machines[mid], operators[oid]
        mfree, mfam = m_last.get(mid, (None, None))
        stp = 0 if mfam is None else setup[(str(m.machine_type), mfam, fam)]
        day0 = max(ready, mfree) if mfree else ready
        m_start, m_end = date.fromisoformat(str(m.availability_start)), date.fromisoformat(str(m.availability_end))
        o_start, o_end = date.fromisoformat(str(o.availability_start)), date.fromisoformat(str(o.availability_end))
        for day in days:
            if day < day0.date() or day < max(m_start, o_start) or day > min(m_end, o_end):
                continue
            d8 = datetime.combine(day, time(8, 0))
            hi = min(d8 + timedelta(minutes=int(m.available_minutes_per_day)), _dt(day, o.shift_end))
            lo = max(d8, _dt(day, o.shift_start), ready)
            if mfam is not None:
                lo = max(lo, max(mfree, d8) + timedelta(minutes=stp))
            s = lo
            while True:
                e = s + timedelta(minutes=dur)
                if e > hi:
                    break
                moved = False
                for ds, de in down.get(mid, []):
                    if ds < e and s - timedelta(minutes=stp) < de:
                        s = max(s, de + timedelta(minutes=stp)); moved = True; break
                if moved:
                    continue
                for a_s, a_e in absent.get(oid, []):
                    if a_s < e and s < a_e:
                        s = a_e; moved = True; break
                if moved:
                    continue
                for b_s, b_e in busy[oid]:
                    if b_s < e and s < b_e:
                        s = b_e; moved = True; break
                if moved:
                    continue
                return s
        return None

    queue = sorted(orders.order_id, key=lambda i: (str(due_of[i]), -WEIGHT.get(str(prio_of[i]), 1), str(i)))
    by_order = {oid: g.sort_values("sequence") for oid, g in ops.groupby("order_id")}
    for oid in queue:
        ready = datetime.combine(date.fromisoformat(str(release_of[oid])), time(8, 0))
        if not_before is not None:
            ready = max(ready, not_before)
        ready = max(ready, done_end.get(oid, ready))
        fam = str(family_of[oid])
        for op in by_order.get(oid, pd.DataFrame()).itertuples(index=False):
            if str(op.operation_id) in frozen_ids:
                continue
            mtype, dur = str(op.required_machine_type), int(op.processing_time_minutes)
            best = None
            for mid in by_type.get(mtype, []):
                if tool_of_machine[mid] != str(op.required_tool_id):
                    continue
                for ope in skilled.get(mtype, []):
                    s = find_start(ready, dur, mid, ope, fam)
                    if s is None:
                        continue
                    key = (s + timedelta(minutes=dur), s, mid, ope)
                    if best is None or key < best:
                        best = key
            if best is None:
                raise SchedulingError(f"Aucun créneau pour {op.operation_id} ({mtype}) dans l'horizon de planification.")
            end, start, mid, ope = best
            m_last[mid] = (end, fam)
            busy[ope].append((start, end))
            ready = end
            rows.append({
                "operation_id": str(op.operation_id), "order_id": oid, "sequence": int(op.sequence),
                "machine_id": mid, "operator_id": ope, "start": start.strftime(TS), "end": end.strftime(TS),
                "duration_minutes": dur, "machine_type": mtype, "product_family": fam,
            })
    out = pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)
    return out.sort_values(["start", "operation_id"]).reset_index(drop=True)
