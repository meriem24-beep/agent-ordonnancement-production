"""Indicateurs de planning : retards, makespan, utilisation des machines."""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd

from atelier.scheduling.heuristic import WEIGHT
from atelier.scheduling.scenario import Scenario


def order_metrics(scn: Scenario, schedule: pd.DataFrame) -> pd.DataFrame:
    orders = scn.t["orders"].set_index("order_id")
    done = schedule.assign(end_dt=pd.to_datetime(schedule["end"])).groupby("order_id")["end_dt"].max()
    rows = []
    for oid, comp in done.items():
        due = date.fromisoformat(str(orders.loc[oid, "due_date"]))
        late = int(np.busday_count(due, comp.date())) if comp.date() > due else 0
        rows.append({"order_id": oid, "due_date": due.isoformat(), "completion": comp.strftime("%Y-%m-%d %H:%M:%S"),
                     "tardiness_days": late, "priority": orders.loc[oid, "priority"]})
    return pd.DataFrame(rows, columns=["order_id", "due_date", "completion", "tardiness_days", "priority"])


def _model_minute(ts: datetime, index: dict[date, int]) -> int:
    return index[ts.date()] * 480 + (ts.hour - 8) * 60 + ts.minute


def kpis(scn: Scenario, schedule: pd.DataFrame) -> dict:
    if schedule.empty:
        return {"operations": 0}
    days = scn.workdays
    index = {d: i for i, d in enumerate(days)}
    starts = pd.to_datetime(schedule["start"])
    ends = pd.to_datetime(schedule["end"])
    makespan = max(_model_minute(e.to_pydatetime(), index) for e in ends) - min(
        _model_minute(s.to_pydatetime(), index) for s in starts)
    metrics = order_metrics(scn, schedule)
    weighted = int(sum(WEIGHT.get(str(p), 1) * int(t) for p, t in zip(metrics.priority, metrics.tardiness_days)))
    first_day, last_day = starts.min().date(), ends.max().date()
    span_days = max(1, int(np.busday_count(first_day, last_day)) + 1)
    load = []
    for m in scn.t["machines"].itertuples(index=False):
        g = schedule[schedule.machine_id == m.machine_id]
        busy = int(g.duration_minutes.sum()) if len(g) else 0
        cap = span_days * int(m.available_minutes_per_day)
        load.append({"machine_id": m.machine_id, "machine_name": m.machine_name, "machine_type": m.machine_type,
                     "operations": int(len(g)), "busy_minutes": busy, "utilization": round(busy / cap, 3) if cap else 0.0})
    return {
        "orders": int(schedule.order_id.nunique()), "operations": int(len(schedule)),
        "makespan_minutes": int(makespan), "late_orders": int((metrics.tardiness_days > 0).sum()),
        "total_tardiness_days": int(metrics.tardiness_days.sum()), "weighted_tardiness": weighted,
        "objective": 100 * weighted + int(makespan),
        "first_start": starts.min().strftime("%Y-%m-%d %H:%M"), "last_end": ends.max().strftime("%Y-%m-%d %H:%M"),
        "machine_load": load,
    }
