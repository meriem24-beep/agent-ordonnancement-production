"""Entraînement et évaluation du classifieur de défauts (sans fuite de données).

Protocole :
1. séparation stratifiée apprentissage (80 %) / test (20 %), graine fixe ;
2. comparaison de modèles par validation croisée stratifiée SUR L'APPRENTISSAGE UNIQUEMENT
   (la mise à l'échelle est dans le Pipeline, donc apprise dans chaque pli) ;
3. le meilleur modèle (F1 macro en validation croisée) est réentraîné sur tout l'apprentissage ;
4. le jeu de test n'est utilisé qu'UNE fois, pour les métriques finales ;
5. le seuil d'abstention est choisi sur les prédictions hors-pli de l'apprentissage, jamais sur le test.
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from atelier import paths
from atelier.ml.dataset import FEATURES, META, load_faults, quality_report

SEED = 42
TARGET_RETAINED_ACCURACY = 0.85
MODEL_FILE = "defect_classifier.joblib"
METRICS_FILE = "ml_metrics.json"


def candidates(seed: int = SEED, quick: bool = False) -> dict[str, Pipeline]:
    trees = 60 if quick else 400
    return {
        "dummy_most_frequent": Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        "logistic_regression": Pipeline([("scale", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
        "random_forest": Pipeline([("clf", RandomForestClassifier(
            n_estimators=trees, class_weight="balanced_subsample", n_jobs=-1, random_state=seed))]),
        "hist_gradient_boosting": Pipeline([("clf", HistGradientBoostingClassifier(
            max_iter=60 if quick else 250, learning_rate=0.08, class_weight="balanced", random_state=seed))]),
    }


def choose_threshold(oof_proba: np.ndarray, classes: np.ndarray, y_true: np.ndarray,
                     target: float = TARGET_RETAINED_ACCURACY) -> dict:
    conf = oof_proba.max(axis=1)
    pred = classes[oof_proba.argmax(axis=1)]
    grid = np.round(np.arange(0.30, 0.96, 0.05), 2)
    table = []
    for t in grid:
        keep = conf >= t
        table.append({"threshold": float(t), "coverage": float(keep.mean()),
                      "accuracy_retained": float((pred[keep] == y_true[keep]).mean()) if keep.any() else 0.0})
    ok = [r for r in table if r["accuracy_retained"] >= target and r["coverage"] >= 0.5]
    chosen = ok[0]["threshold"] if ok else 0.6
    return {"threshold": chosen, "target_accuracy": target, "table": table, "rule": (
        "plus petit seuil dont l'exactitude hors-pli (apprentissage) atteint la cible avec ≥ 50 % de couverture ; "
        "0,60 par défaut si la cible est inatteignable")}


def train(df: pd.DataFrame, out_dir: Path | None = None, *, seed: int = SEED, cv_splits: int = 5,
          quick: bool = False, data_info: dict | None = None) -> dict:
    out = Path(out_dir or paths.MODELS)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, y = df[FEATURES], df["fault"].astype(str)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    n_splits = max(2, min(cv_splits, int(y_tr.value_counts().min())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    comparison = []
    models = candidates(seed, quick)
    for name, pipe in models.items():
        cv = cross_validate(pipe, X_tr, y_tr, cv=skf, scoring=["f1_macro", "balanced_accuracy", "accuracy"],
                            n_jobs=1)
        comparison.append({"model": name, "cv_f1_macro": float(cv["test_f1_macro"].mean()),
                           "cv_f1_macro_std": float(cv["test_f1_macro"].std()),
                           "cv_balanced_accuracy": float(cv["test_balanced_accuracy"].mean()),
                           "cv_accuracy": float(cv["test_accuracy"].mean())})
    real = [c for c in comparison if c["model"] != "dummy_most_frequent"]
    best_name = max(real, key=lambda c: c["cv_f1_macro"])["model"]

    best = candidates(seed, quick)[best_name]
    best.fit(X_tr, y_tr)
    classes = best.named_steps["clf"].classes_
    oof = cross_val_predict(candidates(seed, quick)[best_name], X_tr, y_tr, cv=skf, method="predict_proba")
    thr = choose_threshold(oof, classes, y_tr.to_numpy())

    # --- jeu de test, utilisé une seule fois ---
    proba = best.predict_proba(X_te)
    pred = classes[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    keep = conf >= thr["threshold"]
    dummy = candidates(seed, quick)["dummy_most_frequent"].fit(X_tr, y_tr)
    labels = list(classes)
    report = classification_report(y_te, pred, labels=labels, output_dict=True, zero_division=0)
    test = {
        "n_test": int(len(y_te)), "accuracy": float(accuracy_score(y_te, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_te, pred)),
        "f1_macro": float(f1_score(y_te, pred, average="macro")),
        "f1_weighted": float(f1_score(y_te, pred, average="weighted")),
        "baseline_dummy_f1_macro": float(f1_score(y_te, dummy.predict(X_te), average="macro")),
        "baseline_dummy_accuracy": float(accuracy_score(y_te, dummy.predict(X_te))),
        "per_class": {k: {m: float(v) for m, v in report[k].items()} for k in labels},
        "confusion_matrix": confusion_matrix(y_te, pred, labels=labels).tolist(), "labels": labels,
        "abstention": {"threshold": thr["threshold"], "coverage": float(keep.mean()),
                       "accuracy_retained": float((pred[keep] == y_te.to_numpy()[keep]).mean()) if keep.any() else 0.0,
                       "n_abstained": int((~keep).sum())},
    }
    imp = permutation_importance(best, X_te, y_te, scoring="f1_macro", n_repeats=5 if quick else 10,
                                 random_state=seed, n_jobs=1)
    order = np.argsort(imp.importances_mean)[::-1][:15]
    importance = [{"feature": FEATURES[i], "importance": float(imp.importances_mean[i]),
                   "std": float(imp.importances_std[i])} for i in order]
    stats = {c: {"median": float(X_tr[c].median()), "std": float(X_tr[c].std() or 1.0),
                 "min": float(X_tr[c].min()), "max": float(X_tr[c].max())} for c in FEATURES}

    joblib.dump({"pipeline": best, "features": FEATURES, "classes": labels, "threshold": thr["threshold"],
                 "feature_stats": stats, "importance": importance, "seed": seed}, out / MODEL_FILE)
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(), "seconds": round(time.time() - t0, 1),
        "dataset": {k: META[k] for k in ("name", "kaggle_url", "uci_url", "doi", "license", "authors")},
        "data_info": data_info or {}, "quality": quality_report(df),
        "protocol": {"seed": seed, "test_size": 0.2, "stratified": True, "cv_splits": n_splits,
                     "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
                     "leakage_control": "mise à l'échelle dans le Pipeline ; test utilisé une seule fois ; "
                                        "seuil choisi hors-pli sur l'apprentissage"},
        "comparison": comparison, "best_model": best_name, "test": test, "abstention_selection": thr,
        "feature_importance": importance, "feature_stats": stats,
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    (out / METRICS_FILE).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="moins d'arbres (tests rapides)")
    args = ap.parse_args()
    from atelier.ml.dataset import source_info
    df = load_faults()
    m = train(df, quick=args.quick, data_info=source_info())
    t = m["test"]
    print(f"Meilleur modèle : {m['best_model']}")
    print(f"Test : F1 macro={t['f1_macro']:.3f}  exactitude équilibrée={t['balanced_accuracy']:.3f}  "
          f"(référence Dummy F1 macro={t['baseline_dummy_f1_macro']:.3f})")
    print(f"Abstention au seuil {t['abstention']['threshold']:.2f} : couverture={t['abstention']['coverage']:.2f}, "
          f"exactitude conservée={t['abstention']['accuracy_retained']:.2f}")
    print(f"Modèle : {paths.MODELS / MODEL_FILE}")


if __name__ == "__main__":
    main()
