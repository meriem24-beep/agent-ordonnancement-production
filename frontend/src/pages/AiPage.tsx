import { useState } from "react";
import { api, ApiError, useLoad } from "../api";
import { BarList, ConfusionMatrix } from "../components/Charts";
import { Badge, Card, ErrorBox, Loading, Page, Stat, colorOf, num, pct } from "../components/Ui";
import type { PlateRow, Prediction } from "../types";

function Predictor({ importantFeatures }: { importantFeatures: string[] }) {
  const sample = useLoad(() => api.datasetSample(10), []);
  const [selected, setSelected] = useState<PlateRow | null>(null);
  const [edit, setEdit] = useState<Record<string, number>>({});
  const [pred, setPred] = useState<Prediction | null>(null);
  const [err, setErr] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);

  const pick = (r: PlateRow) => { setSelected(r); setEdit({}); setPred(null); setErr(null); };
  const run = async () => {
    if (!selected) return;
    const row: Record<string, number> = {};
    for (const [k, v] of Object.entries(selected)) if (k !== "plate_id" && k !== "fault") row[k] = Number(v);
    Object.assign(row, edit);
    setBusy(true); setErr(null);
    try { setPred((await api.predict([row])).predictions[0]); }
    catch (e) { setErr(e instanceof ApiError ? e : new ApiError(0, "ERREUR", String(e))); }
    finally { setBusy(false); }
  };
  const edited = Object.keys(edit).length > 0;
  return (
    <Card title="Essayer le classifieur sur une plaque réelle" wide
      right={<button className="ghost" onClick={sample.reload}>Tirer d'autres plaques</button>}>
      {sample.error && <ErrorBox error={sample.error} />}
      {sample.loading && <Loading />}
      {sample.data && (
        <div className="chips" style={{ marginBottom: 12 }}>
          {sample.data.rows.map((r) => (
            <button key={r.plate_id} className={selected?.plate_id === r.plate_id ? "" : "chip"} onClick={() => pick(r)}>
              plaque #{r.plate_id}
            </button>
          ))}
        </div>
      )}
      {selected && (
        <>
          <p className="muted small">Vérité terrain du dataset : <Badge tone="info">{String(selected.fault)}</Badge> — modifiez une mesure pour voir la sensibilité du modèle (les autres restent celles de la plaque).</p>
          <div className="toolbar">
            {importantFeatures.slice(0, 6).map((f) => (
              <label key={f}>{f}
                <input type="number" step="any" value={edit[f] ?? Number(selected[f])} style={{ width: 140 }}
                  onChange={(e) => setEdit({ ...edit, [f]: Number(e.target.value) })} />
              </label>
            ))}
            <button onClick={run} disabled={busy}>{busy ? "Calcul…" : "Prédire"}</button>
          </div>
        </>
      )}
      {err && <ErrorBox error={err} />}
      {pred && (
        <div className="grid">
          <div>
            <h3>Résultat {pred.abstain ? <Badge tone="warn">abstention (confiance faible)</Badge> : <Badge tone="ok">décision</Badge>}</h3>
            <p style={{ fontSize: "1.3rem", margin: "6px 0" }}><strong>{pred.label}</strong> <span className="muted">· confiance {pct(pred.confidence, 0)}</span></p>
            {pred.truth && <p>{pred.truth === pred.label && !edited ? <Badge tone="ok">conforme à la vérité terrain</Badge> : <Badge tone="muted">vérité terrain : {pred.truth}{edited ? " (mesures modifiées)" : ""}</Badge>}</p>}
            <p className="muted">Action corrective associée : <strong>{pred.action}</strong>{pred.abstain ? " + inspection manuelle supplémentaire" : ""}.</p>
            <h4>Variables déterminantes</h4>
            <table className="tbl"><thead><tr><th>Variable</th><th>Valeur</th><th>Médiane</th><th>Écart (σ)</th></tr></thead>
              <tbody>{pred.factors.map((f) => <tr key={f.feature}><td>{f.feature}</td><td>{num(f.value, 2)}</td><td>{num(f.median, 2)}</td><td>{f.z > 0 ? "+" : ""}{f.z}</td></tr>)}</tbody></table>
          </div>
          <div>
            <h3>Probabilités par classe</h3>
            <BarList max={1} format={(v) => pct(v, 1)} items={Object.entries(pred.probabilities).sort((a, b) => b[1] - a[1]).map(([label, value]) => ({ label, value }))} />
          </div>
        </div>
      )}
    </Card>
  );
}

export default function AiPage() {
  const { data: m, error, loading } = useLoad(api.mlMetrics);
  return (
    <Page title="IA : classification des défauts de plaques" subtitle="Classification multiclasse entraînée sur le dataset réel Steel Plates Faults. Les résultats ci-dessous sont lus dans models/ml_metrics.json, produit par l'entraînement.">
      {loading && <Loading />}
      {error && <ErrorBox error={error} />}
      {m && (
        <>
          <div className="grid stats">
            <Stat label="F1 macro (test)" value={num(m.test.f1_macro)} hint={`référence naïve ${num(m.test.baseline_dummy_f1_macro)}`} tone={m.test.f1_macro > m.test.baseline_dummy_f1_macro ? "ok" : "bad"} />
            <Stat label="Exactitude équilibrée" value={pct(m.test.balanced_accuracy)} />
            <Stat label="Exactitude" value={pct(m.test.accuracy)} hint="trompeuse si classes déséquilibrées" />
            <Stat label="Couverture (abstention)" value={pct(m.test.abstention.coverage, 0)} hint={`seuil ${m.test.abstention.threshold.toFixed(2)}, exactitude conservée ${pct(m.test.abstention.accuracy_retained, 0)}`} />
          </div>
          <div className="grid">
            <Card title="Comparaison des modèles (validation croisée, apprentissage seul)">
              <table className="tbl"><thead><tr><th>Modèle</th><th>F1 macro</th><th>± σ</th><th>Exactitude équil.</th></tr></thead>
                <tbody>{m.comparison.map((c) => (
                  <tr key={c.model}><td>{c.model} {c.model === m.best_model && <Badge tone="ok">retenu</Badge>}</td><td>{num(c.cv_f1_macro)}</td><td>{num(c.cv_f1_macro_std)}</td><td>{num(c.cv_balanced_accuracy)}</td></tr>
                ))}</tbody></table>
              <p className="muted small">Protocole : {m.protocol.n_train} plaques d'apprentissage, {m.protocol.n_test} de test, {m.protocol.cv_splits} plis. {m.protocol.leakage_control}.</p>
            </Card>
            <Card title="Variables les plus importantes (permutation, test)">
              <BarList items={m.feature_importance.slice(0, 10).map((f) => ({ label: f.feature, value: Math.max(0, f.importance) }))} format={(v) => v.toFixed(3)} />
            </Card>
          </div>
          <Card title="Matrice de confusion (jeu de test)" wide><ConfusionMatrix labels={m.test.labels} matrix={m.test.confusion_matrix} /></Card>
          <Card title="Qualité par classe" wide>
            <table className="tbl"><thead><tr><th>Classe</th><th>Précision</th><th>Rappel</th><th>F1</th><th>Support</th></tr></thead>
              <tbody>{m.test.labels.map((l) => {
                const c = m.test.per_class[l];
                return <tr key={l}><td><span style={{ color: colorOf(l) }}>●</span> {l}</td><td>{num(c.precision)}</td><td>{num(c.recall)}</td><td>{num(c["f1-score"])}</td><td>{c.support}</td></tr>;
              })}</tbody></table>
          </Card>
          <Predictor importantFeatures={m.feature_importance.map((f) => f.feature)} />
        </>
      )}
    </Page>
  );
}
