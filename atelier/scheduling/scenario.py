"""Scénario d'ordonnancement construit à partir de VRAIES plaques d'acier.

Le dataset Kaggle / UCI « Steel Plates Faults » ne contient pas d'ordres de
fabrication. Les ordres sont donc *dérivés* des plaques réelles par des règles
déterministes et documentées (voir docs/DATASET_CARD.md) :

* un ordre regroupe N plaques réelles (échantillonnées régulièrement dans le fichier) ;
* la famille produit dépend de l'épaisseur réelle des plaques (rang centile) ;
* les durées dépendent du nombre de plaques et de leur surface réelle (Pixels_Areas) ;
* les machines, opérateurs et outillages sont une CONFIGURATION d'atelier
  (data/plant/*.csv), pas un jeu de données.

Aucune valeur aléatoire n'est tirée : le même fichier source donne le même scénario.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from atelier import paths

TABLES = ["orders", "operations", "machines", "operators", "tools", "setup_times", "disruptions"]
FAMILIES = ["coffret_industriel", "armoire_electrique", "caisson_machine"]
ROUTES = {
    "armoire_electrique": ["decoupe", "pliage", "soudage", "peinture", "assemblage"],
    "coffret_industriel": ["decoupe", "pliage", "soudage", "peinture"],
    "caisson_machine": ["decoupe", "pliage", "assemblage"],
}
MINUTES_PER_PLATE = {"decoupe": 6.0, "pliage": 7.0, "soudage": 9.0, "peinture": 8.0, "assemblage": 7.0}
TOOL_OF_TYPE = {"decoupe": "T_DEC", "pliage": "T_PLI", "soudage": "T_SOU", "peinture": "T_PEI",
                "assemblage": "T_ASS", "controle": "T_CTL"}
PLATES_PER_ORDER = [6, 9, 12, 8, 14, 7, 10, 11]
PRIORITY_CYCLE = ["normale", "haute", "normale", "basse", "normale"]
LEAD_WORKDAYS = {"haute": 5, "normale": 8, "basse": 11}
OP_MIN, OP_MAX = 20, 230
DISRUPTION_COLUMNS = ["event_id", "event_type", "event_date", "start_time", "end_time", "target_id", "description"]
TS = "%Y-%m-%d %H:%M:%S"


def workdays(start: date, count: int) -> list[date]:
    """`count` jours ouvrés (lundi à vendredi) à partir de `start` (inclus si ouvré)."""
    days: list[date] = []
    cursor = start
    while len(days) < count:
        if cursor.weekday() < 5:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def next_monday(today: date | None = None) -> date:
    today = today or date.today()
    return today + timedelta(days=(7 - today.weekday()) % 7 or 7)


def op_minutes(step: str, quantity: int, area_norm: float) -> int:
    value = quantity * MINUTES_PER_PLATE[step] * (0.6 + 0.8 * float(area_norm))
    return int(min(OP_MAX, max(OP_MIN, round(value))))


@dataclass
class Scenario:
    t: dict[str, pd.DataFrame]
    meta: dict

    def copy(self) -> "Scenario":
        return Scenario({k: v.copy() for k, v in self.t.items()}, dict(self.meta))

    def write(self, folder: Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name in TABLES:
            self.t[name].to_csv(folder / f"{name}.csv", index=False, encoding="utf-8")
        return folder

    @classmethod
    def read(cls, folder: Path) -> "Scenario":
        folder = Path(folder)
        tables = {n: pd.read_csv(folder / f"{n}.csv", encoding="utf-8-sig") for n in TABLES}
        meta_path = folder / "meta.json"
        import json
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return cls(tables, meta)

    def save(self, folder: Path) -> None:
        import json
        self.write(folder)
        (Path(folder) / "meta.json").write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")

    @property
    def workdays(self) -> list[date]:
        m = self.t["machines"]
        start = date.fromisoformat(str(m.availability_start.min()))
        end = date.fromisoformat(str(m.availability_end.max()))
        days, cursor = [], start
        while cursor <= end:
            if cursor.weekday() < 5:
                days.append(cursor)
            cursor += timedelta(days=1)
        return days


def load_plant(plant_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    folder = Path(plant_dir or paths.PLANT)
    return {n: pd.read_csv(folder / f"{n}.csv", encoding="utf-8-sig")
            for n in ("machines", "operators", "tools", "setup_times")}


def build_operations(order_id: str, family: str, quantity: int, area_norm: float, first_index: int) -> list[dict]:
    rows = []
    for seq, step in enumerate(ROUTES[family], start=1):
        rows.append({
            "operation_id": f"OPR{first_index + seq - 1:04d}",
            "order_id": order_id,
            "sequence": seq,
            "required_machine_type": step,
            "processing_time_minutes": op_minutes(step, quantity, area_norm),
            "required_tool_id": TOOL_OF_TYPE[step],
            "precedence": "aucune" if seq == 1 else "precedente",
        })
    return rows


def build_scenario(plates: pd.DataFrame, *, start: date | None = None, n_orders: int = 30,
                   horizon_days: int = 15, plant_dir: Path | None = None) -> Scenario:
    """Construit le scénario à partir d'un DataFrame de plaques réelles.

    Colonnes requises : Steel_Plate_Thickness, Pixels_Areas, TypeOfSteel_A300.
    """
    need = {"Steel_Plate_Thickness", "Pixels_Areas", "TypeOfSteel_A300"}
    if not need.issubset(plates.columns):
        raise ValueError(f"Colonnes de plaques manquantes : {sorted(need - set(plates.columns))}")
    plates = plates.reset_index(drop=True)
    start = start or next_monday()
    days = workdays(start, horizon_days)
    due_cap = min(horizon_days - 1, 11)

    area_pct = plates["Pixels_Areas"].rank(pct=True)
    thick_pct = plates["Steel_Plate_Thickness"].rank(pct=True)

    counts = [PLATES_PER_ORDER[i % len(PLATES_PER_ORDER)] for i in range(n_orders)]
    total = sum(counts)
    positions = np.linspace(0, len(plates) - 1, total).round().astype(int)

    plant = load_plant(plant_dir)
    orders, operations = [], []
    cursor, op_index = 0, 1
    for i, qty in enumerate(counts):
        pos = positions[cursor:cursor + qty]
        cursor += qty
        mean_thick = float(thick_pct.iloc[pos].mean())
        family = FAMILIES[0] if mean_thick < 1 / 3 else FAMILIES[1] if mean_thick < 2 / 3 else FAMILIES[2]
        area_norm = float(area_pct.iloc[pos].mean())
        a300 = float(plates["TypeOfSteel_A300"].iloc[pos].mean()) >= 0.5
        priority = PRIORITY_CYCLE[i % len(PRIORITY_CYCLE)]
        release_idx = min(i // 5, due_cap - 1)
        due_idx = min(release_idx + LEAD_WORKDAYS[priority], due_cap)
        order_id = f"OF{i + 1:03d}"
        orders.append({
            "order_id": order_id, "product_family": family, "quantity": int(qty),
            "release_date": days[release_idx].isoformat(), "due_date": days[due_idx].isoformat(),
            "priority": priority, "material": "acier_A300" if a300 else "acier_A400",
            "variant": "renforcee" if mean_thick >= 0.5 else "standard",
            "plate_ids": ";".join(str(int(p)) for p in pos),
        })
        ops = build_operations(order_id, family, int(qty), area_norm, op_index)
        op_index += len(ops)
        operations.extend(ops)

    machines = plant["machines"].copy()
    machines["availability_start"] = days[0].isoformat()
    machines["availability_end"] = days[-1].isoformat()
    machines = machines[["machine_id", "machine_type", "machine_name", "available_minutes_per_day",
                         "availability_start", "availability_end", "tool_id"]]
    operators = plant["operators"].copy()
    operators["availability_start"] = days[0].isoformat()
    operators["availability_end"] = days[-1].isoformat()
    operators = operators[["operator_id", "operator_name", "skills", "availability_start",
                           "availability_end", "shift_start", "shift_end"]]
    meta = {
        "start": days[0].isoformat(), "end": days[-1].isoformat(), "n_orders": n_orders,
        "n_plates": int(total), "rules": "ordres dérivés des plaques réelles (voir docs/DATASET_CARD.md)",
    }
    return Scenario({
        "orders": pd.DataFrame(orders), "operations": pd.DataFrame(operations),
        "machines": machines, "operators": operators, "tools": plant["tools"],
        "setup_times": plant["setup_times"], "disruptions": pd.DataFrame(columns=DISRUPTION_COLUMNS),
    }, meta)
