import { api, useLoad } from "../api";
import { Badge, Card, ErrorBox, Loading, Page, Stat, fmtDate, num, pct } from "../components/Ui";

export default function Dashboard() {
  const health = useLoad(api.health);
  const ml = useLoad(api.mlMetrics);
  const sched = useLoad(api.schedule);
  const audit = useLoad(() => api.audit(12));
  const h = health.data;
  return (
    <Page title="Tableau de bord" subtitle="Un atelier de tôlerie piloté par un solveur d'optimisation, un classifieur de défauts entraîné sur des plaques d'acier réelles et un mini-LLM construit par l'équipe.">
      {health.error && <ErrorBox error={health.error} />}
      {h && (
        <div className="grid stats">
          <Stat label="Dataset réel" value={h.dataset_ready ? "Prêt" : "Absent"} tone={h.dataset_ready ? "ok" : "bad"} hint="Kaggle / UCI Steel Plates Faults" />
          <Stat label="Classifieur" value={h.model_ready ? "Entraîné" : "Absent"} tone={h.model_ready ? "ok" : "warn"} />
          <Stat label="Mini-LLM" value={h.llm_ready ? "Entraîné" : "Absent"} tone={h.llm_ready ? "ok" : "warn"} />
          <Stat label="OR-Tools CP-SAT" value={h.ortools ? "Disponible" : "Absent"} tone={h.ortools ? "ok" : "warn"} hint="repli : heuristique" />
        </div>
      )}
      {h && !h.dataset_ready && (
        <div className="alert warn">
          <strong>Dataset à télécharger.</strong> Lancez <code>python scripts/download_data.py</code> (ou <code>docker compose up</code>, qui le fait seul), puis redémarrez le serveur.
        </div>
      )}
      <div className="grid">
        <Card title="Planning courant" right={sched.data && <Badge tone={sched.data.validation.status === "PASS" ? "ok" : "bad"}>validation {sched.data.validation.status}</Badge>}>
          {sched.loading && <Loading />}
          {sched.error && (sched.error.code === "AUCUN_PLANNING" ? <p className="muted">Aucun planning calculé. Ouvrez la page <a href="#/planning">Planning</a> et lancez la résolution.</p> : <ErrorBox error={sched.error} />)}
          {sched.data && (
            <dl className="kv">
              <dt>Méthode</dt><dd>{sched.data.method}</dd>
              <dt>Ordres / opérations</dt><dd>{sched.data.kpis.orders} / {sched.data.kpis.operations}</dd>
              <dt>Makespan</dt><dd>{sched.data.kpis.makespan_minutes} min ouvrées</dd>
              <dt>Ordres en retard</dt><dd>{sched.data.kpis.late_orders}</dd>
              <dt>Fin du planning</dt><dd>{fmtDate(sched.data.kpis.last_end)}</dd>
            </dl>
          )}
        </Card>
        <Card title="Classifieur de défauts">
          {ml.loading && <Loading />}
          {ml.error && <ErrorBox error={ml.error} />}
          {ml.data && (
            <dl className="kv">
              <dt>Modèle retenu</dt><dd>{ml.data.best_model}</dd>
              <dt>F1 macro (test)</dt><dd>{num(ml.data.test.f1_macro)} <span className="muted">(référence naïve {num(ml.data.test.baseline_dummy_f1_macro)})</span></dd>
              <dt>Exactitude équilibrée</dt><dd>{pct(ml.data.test.balanced_accuracy)}</dd>
              <dt>Abstention</dt><dd>seuil {ml.data.test.abstention.threshold.toFixed(2)}, couverture {pct(ml.data.test.abstention.coverage, 0)}</dd>
            </dl>
          )}
        </Card>
      </div>
      <Card title="Comment l'IA agit sur le planning">
        <ol className="muted">
          <li>Des plaques d'acier <strong>réelles</strong> (Kaggle / UCI) forment les ordres de fabrication.</li>
          <li>Le classifieur prédit le <strong>type de défaut</strong> de chaque plaque, avec une confiance, et s'abstient quand il doute.</li>
          <li>Le défaut prédit fixe l'action corrective et la <strong>durée d'une opération de contrôle et retouche</strong>.</li>
          <li>Le solveur planifie l'ensemble ; un validateur indépendant contrôle chaque contrainte.</li>
          <li>En cas de panne, d'absence ou de commande urgente, la replanification est <strong>proposée, expliquée puis validée</strong> par le chef d'atelier.</li>
        </ol>
      </Card>
      <Card title="Journal d'audit (dernières actions)">
        {audit.error && <ErrorBox error={audit.error} />}
        {audit.data && (audit.data.events.length === 0 ? <p className="muted">Aucune action enregistrée.</p> : (
          <div className="scroll-x"><table className="tbl"><tbody>
            {audit.data.events.map((e, i) => (
              <tr key={i}><td className="muted">{fmtDate(e.ts)}</td><td><code>{e.action}</code></td>
                <td className="muted">{Object.entries(e).filter(([k]) => k !== "ts" && k !== "action").map(([k, v]) => `${k}=${String(v)}`).join("  ")}</td></tr>
            ))}
          </tbody></table></div>
        ))}
      </Card>
    </Page>
  );
}
