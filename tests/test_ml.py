"""Pipeline ML : protocole sans fuite, artefacts, inférence, entrées invalides.

Les tableaux utilisés ici sont des fixtures de test (voir tests/helpers.py), pas le dataset du projet.
"""
import json
import tempfile
from pathlib import Path

from atelier.ml.dataset import FAULTS, FEATURES, load_faults
from atelier.ml.predict import DefectModel, InvalidInput
from atelier.ml.train import choose_threshold, train
from tests.helpers import fake_plates

import numpy as np


def _frame():
    df = fake_plates(300)
    df["fault"] = df[FAULTS].astype(int).idxmax(axis=1)
    return df


def test_training_produces_artifacts_and_valid_metrics():
    with tempfile.TemporaryDirectory() as tmp:
        m = train(_frame(), Path(tmp), quick=True)
        assert (Path(tmp) / "defect_classifier.joblib").exists()
        saved = json.loads((Path(tmp) / "ml_metrics.json").read_text(encoding="utf-8"))
        assert saved["protocol"]["n_train"] + saved["protocol"]["n_test"] == 300
        assert 0 <= m["test"]["f1_macro"] <= 1
        assert "dummy_most_frequent" in [c["model"] for c in m["comparison"]]
        assert m["best_model"] != "dummy_most_frequent"
        cm = np.array(m["test"]["confusion_matrix"])
        assert cm.sum() == m["protocol"]["n_test"]


def test_prediction_contract():
    with tempfile.TemporaryDirectory() as tmp:
        train(_frame(), Path(tmp), quick=True)
        model = DefectModel.load(Path(tmp))
        rows = _frame().head(3)[FEATURES].to_dict("records")
        preds = model.predict_rows(rows)
        assert len(preds) == 3
        for p in preds:
            assert p["label"] in FAULTS and 0 < p["confidence"] <= 1
            assert abs(sum(p["probabilities"].values()) - 1) < 1e-2
            assert p["abstain"] == (p["confidence"] < model.threshold)
            assert len(p["factors"]) == 5


def test_invalid_inputs_are_refused():
    with tempfile.TemporaryDirectory() as tmp:
        train(_frame(), Path(tmp), quick=True)
        model = DefectModel.load(Path(tmp))
        for bad in ([], [{"X_Minimum": 1.0}], [{**_frame().iloc[0][FEATURES].to_dict(), "Pixels_Areas": "abc"}]):
            try:
                model.predict_rows(bad)
            except InvalidInput:
                continue
            raise AssertionError(f"entrée invalide acceptée : {str(bad)[:40]}")


def test_threshold_selection_uses_given_probabilities_only():
    classes = np.array(["a", "b"])
    proba = np.array([[0.95, 0.05], [0.9, 0.1], [0.55, 0.45], [0.52, 0.48]])
    y = np.array(["a", "a", "b", "a"])
    r = choose_threshold(proba, classes, y, target=0.99)
    assert 0.3 <= r["threshold"] <= 0.95 and r["table"][0]["coverage"] == 1.0


def test_loader_refuses_missing_file_instead_of_inventing_data():
    try:
        load_faults(Path("/nonexistent/faults.csv"))
    except Exception as exc:  # DatasetUnavailable
        assert "introuvable" in str(exc)
    else:
        raise AssertionError("le chargeur ne doit jamais fabriquer de données")
