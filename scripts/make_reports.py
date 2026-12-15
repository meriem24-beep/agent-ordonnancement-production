"""Génère docs/ML_REPORT.md et docs/rapport/resultats.tex à partir des mesures réelles (models/*.json)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atelier import paths  # noqa: E402


def load(name):
    p = paths.MODELS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def tex(v) -> str:
    return str(v).replace("_", r"\_").replace("%", r"\%")


def main() -> None:
    ml, llm = load("ml_metrics.json"), load("minillm_report.json")
    lines = ["# Rapport d'IA — classification des défauts de plaques", ""]
    macros = []
    if ml:
        t = ml["test"]
        lines += [
            f"Dataset : {ml['dataset']['name']} — {ml['dataset']['kaggle_url']} ({ml['dataset']['license']}).", "",
            f"Protocole : {ml['protocol']['n_train']} plaques d'apprentissage, {ml['protocol']['n_test']} de test, "
            f"validation croisée à {ml['protocol']['cv_splits']} plis. {ml['protocol']['leakage_control']}.", "",
            "## Comparaison des modèles (validation croisée, apprentissage seul)", "",
            "| Modèle | F1 macro | écart-type | exactitude équilibrée |", "| --- | --- | --- | --- |",
        ]
        for c in ml["comparison"]:
            lines.append(f"| {c['model']} | {c['cv_f1_macro']:.3f} | {c['cv_f1_macro_std']:.3f} | {c['cv_balanced_accuracy']:.3f} |")
        lines += ["", f"Modèle retenu : **{ml['best_model']}**.", "", "## Résultats sur le jeu de test (utilisé une seule fois)", "",
                  f"- F1 macro : **{t['f1_macro']:.3f}** (référence naïve : {t['baseline_dummy_f1_macro']:.3f})",
                  f"- Exactitude équilibrée : {t['balanced_accuracy']:.3f} ; exactitude : {t['accuracy']:.3f}",
                  f"- Abstention (seuil {t['abstention']['threshold']:.2f}, choisi hors-pli) : couverture {t['abstention']['coverage']:.2f}, "
                  f"exactitude conservée {t['abstention']['accuracy_retained']:.2f}", "",
                  "| Classe | précision | rappel | F1 | support |", "| --- | --- | --- | --- | --- |"]
        for k in t["labels"]:
            c = t["per_class"][k]
            lines.append(f"| {k} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1-score']:.3f} | {int(c['support'])} |")
        lines += ["", "## Variables les plus importantes (permutation sur le test)", ""]
        lines += [f"- {f['feature']} : {f['importance']:.4f}" for f in ml["feature_importance"][:10]]
        macros += [("MLBest", ml["best_model"]), ("MLFone", f"{t['f1_macro']:.3f}"), ("MLBase", f"{t['baseline_dummy_f1_macro']:.3f}"),
                   ("MLBal", f"{t['balanced_accuracy']:.3f}"), ("MLNtrain", ml["protocol"]["n_train"]), ("MLNtest", ml["protocol"]["n_test"]),
                   ("MLThr", f"{t['abstention']['threshold']:.2f}"), ("MLCov", f"{t['abstention']['coverage']:.2f}"),
                   ("MLAccKept", f"{t['abstention']['accuracy_retained']:.2f}")]
    else:
        lines.append("Classifieur non entraîné : lancer `python -m atelier.ml.train`.")
    if llm:
        lines += ["", "# Mini-LLM", "", f"- Paramètres : {llm['parameters']:,}", f"- Perplexité de validation : {llm['val_perplexity']}",
                  f"- Questions inédites ({llm['heldout_eval']['n']}) : F1 mots {llm['heldout_eval']['token_f1']}, appui sur les sources {llm['heldout_eval']['grounding']}"]
        macros += [("LLMParams", f"{llm['parameters']:,}".replace(",", r"\,")), ("LLMPpl", llm["val_perplexity"]),
                   ("LLMFone", llm["heldout_eval"]["token_f1"]), ("LLMGround", llm["heldout_eval"]["grounding"]),
                   ("LLMSteps", llm["steps"]), ("LLMSeconds", llm["seconds"])]
    (paths.DOCS / "ML_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = paths.DOCS / "rapport" / "resultats.tex"
    out.write_text("% Généré par scripts/make_reports.py à partir de models/*.json : ne pas modifier à la main.\n" +
                   "".join(f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{tex(v)}}}\n" for k, v in macros), encoding="utf-8")
    print(f"Écrit : {paths.DOCS / 'ML_REPORT.md'} et {out}")


if __name__ == "__main__":
    main()
