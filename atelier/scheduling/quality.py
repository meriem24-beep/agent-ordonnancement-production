"""Passerelle ML → ordonnancement.

Le classifieur prédit le TYPE DE DÉFAUT de chaque plaque réelle d'un ordre
(dataset Steel Plates Faults : chaque plaque du fichier est défectueuse). Le type
prédit détermine l'action corrective et sa durée ; l'ordonnanceur planifie ensuite
une opération « contrôle et retouche » (machine de type `controle`) en fin de gamme.
Les durées de retouche par type sont des PARAMÈTRES D'ATELIER (hypothèses documentées),
pas des mesures issues du dataset.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from atelier.scheduling.scenario import OP_MAX, OP_MIN, TOOL_OF_TYPE, Scenario

REWORK_MINUTES_PER_PLATE = {"Pastry": 3, "Z_Scratch": 4, "K_Scatch": 5, "Stains": 2, "Dirtiness": 2,
                            "Bumps": 6, "Other_Faults": 5}
ACTIONS = {
    "Pastry": "Contrôle visuel de la finition",
    "Z_Scratch": "Ponçage localisé des rayures en Z",
    "K_Scatch": "Ponçage et reprise des rayures en K",
    "Stains": "Nettoyage des taches",
    "Dirtiness": "Dégraissage et nettoyage",
    "Bumps": "Planage des bosses",
    "Other_Faults": "Inspection manuelle approfondie",
}
BASE_MINUTES = 10
ABSTAIN_EXTRA_MINUTES = 4


def rework_minutes(predictions: list[dict]) -> int:
    total = BASE_MINUTES
    for p in predictions:
        total += REWORK_MINUTES_PER_PLATE.get(p["label"], 5)
        if p.get("abstain"):
            total += ABSTAIN_EXTRA_MINUTES
    return int(min(OP_MAX, max(OP_MIN, total)))


def add_quality_operations(scn: Scenario, plates: pd.DataFrame,
                           predict_fn: Callable[[list[dict]], list[dict]]) -> tuple[Scenario, list[dict]]:
    """Prédit les défauts des plaques de chaque ordre et ajoute l'opération de retouche."""
    new = scn.copy()
    ops = new.t["operations"]
    next_id = int(ops["operation_id"].str.extract(r"(\d+)")[0].astype(int).max()) + 1
    summaries, added = [], []
    for order in new.t["orders"].itertuples(index=False):
        ids = [int(x) for x in str(order.plate_ids).split(";") if x != ""]
        if not ids:
            continue
        rows = plates.iloc[ids].to_dict("records")
        preds = predict_fn(rows)
        minutes = rework_minutes(preds)
        seq = int(ops[ops.order_id == order.order_id]["sequence"].max()) + 1
        added.append({"operation_id": f"OPR{next_id:04d}", "order_id": order.order_id, "sequence": seq,
                      "required_machine_type": "controle", "processing_time_minutes": minutes,
                      "required_tool_id": TOOL_OF_TYPE["controle"], "precedence": "precedente"})
        next_id += 1
        counts: dict[str, int] = {}
        for p in preds:
            counts[p["label"]] = counts.get(p["label"], 0) + 1
        summaries.append({"order_id": order.order_id, "plates": len(preds), "defects": counts,
                          "abstentions": int(sum(1 for p in preds if p.get("abstain"))),
                          "rework_minutes": minutes,
                          "mean_confidence": round(sum(p["confidence"] for p in preds) / len(preds), 3)})
    new.t["operations"] = pd.concat([ops, pd.DataFrame(added)], ignore_index=True)
    return new, summaries
