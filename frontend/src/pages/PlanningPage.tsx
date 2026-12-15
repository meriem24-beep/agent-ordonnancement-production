import { useState } from "react";
import { api, ApiError, useLoad } from "../api";
import { BarList } from "../components/Charts";
import { Badge, Card, ErrorBox, Loading, Page, Stat, fmtDate, pct } from "../components/Ui";
import type { SchedulePayload } from "../types";

export default function PlanningPage() {
  const scn = useLoad(api.scenario);
  const sched = useLoad(api.schedule);
  const [method, setMethod] = useState("heuristic");
  const [limit, setLimit] = useState(60);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<ApiError | null>(null);
  const [fresh, setFresh] = useState<SchedulePayload | null>(null);
  const cur = fresh ?? sched.data;

  const solve = async () => {
    setBusy(true); setErr(null);
    try { setFresh(await api.solve(method, limit)); }
    catch (e) { setErr(e instanceof ApiError ? e : new ApiError(0, "ERREUR", String(e))); }
    finally { setBusy(false); }
  };
  const quality = new Map((scn.data?.quality ?? []).map((q) => [q.order_id, q]));
  const metrics = new Map((cur?.order_metrics ?? []).map((m) => [m.order_id, m]));
  return (
    <Page title="Planning de production" subtitle="Les ordres sont construits à partir des plaques réelles ; le classifieur ajoute à chacun une opération de contrôle et retouche dont la durée dépend des défauts prédits.">
      {scn.error && <ErrorBox error={scn.error} />}
      <Card title="Résolution">
        <div className="toolbar">
          <label>Méthode
            <select value={method} onChange={(e) => setMethod(e.target.value)}>
              <option value="heuristic">Heuristique (rapide)</option>
              <option value="cpsat">OR-Tools CP-SAT (repli heuristique)</option>
              <option value="compare">Comparer CP-SAT et heuristique</option>
            </select>
          </label>
          <label>Limite CP-SAT (s)
            <input type="number" min={1} max={600} value={limit} onChange={(e) => setLimit(Number(e.target.value))} style={{ width: 90 }} />
          </label>
          <button onClick={solve} disabled={busy || !!scn.error}>{busy ? "Résolution en cours…" : "Calculer le planning"}</button>
        </div>
        {err && <ErrorBox error={err} />}
        {cur?.notes.map((n, i) => <div className="alert warn" key={i}>{n}</div>)}
      </Card>
      {cur && (
        <>
          <div className="grid stats">
            <Stat label="Validation indépendante" value={cur.validation.status} tone={cur.validation.status === "PASS" ? "ok" : "bad"} hint={`${cur.validation.scheduled_operations} opérations contrôlées`} />
            <Stat label="Méthode" value={cur.method} hint={cur.status} />
            <Stat label="Makespan" value={`${cur.kpis.makespan_minutes} min`} />
            <Stat label="Ordres en retard" value={cur.kpis.late_orders} tone={cur.kpis.late_orders === 0 ? "ok" : "warn"} hint={`retard pondéré ${cur.kpis.weighted_tardiness}`} />
          </div>
          {cur.validation.errors.length > 0 && <div className="alert bad"><strong>Violations détectées</strong><ul>{cur.validation.errors.slice(0, 8).map((e, i) => <li key={i}>{e}</li>)}</ul></div>}
          {Object.keys(cur.comparison).length > 0 && (
            <Card title="Comparaison des méthodes">
              <table className="tbl"><thead><tr><th>Méthode</th><th>Statut</th><th>Objectif</th><th>Temps (s)</th></tr></thead>
                <tbody>{Object.entries(cur.comparison).map(([k, v]) => <tr key={k}><td>{k}</td><td>{v.status}</td><td>{v.objective ?? "—"}</td><td>{v.seconds}</td></tr>)}</tbody></table>
              <p className="muted small">Objectif = 100 × retard pondéré + makespan (plus petit = meilleur).</p>
            </Card>
          )}
          <div className="grid">
            <Card title="Charge des machines"><BarList max={1} format={(v) => pct(v, 0)} items={cur.kpis.machine_load.map((l) => ({ label: `${l.machine_id}`, value: l.utilization }))} /></Card>
            <Card title="Fenêtre du planning"><dl className="kv"><dt>Début</dt><dd>{fmtDate(cur.kpis.first_start)}</dd><dt>Fin</dt><dd>{fmtDate(cur.kpis.last_end)}</dd><dt>Opérations</dt><dd>{cur.kpis.operations}</dd></dl></Card>
          </div>
        </>
      )}
      {scn.loading && <Loading />}
      {scn.data && (
        <Card title={`Ordres de fabrication (${scn.data.orders.length})`} wide right={!scn.data.quality_enabled ? <Badge tone="warn">classifieur absent : pas d'opération de retouche</Badge> : <Badge tone="ok">retouche pilotée par l'IA</Badge>}>
          <div className="scroll-x"><table className="tbl">
            <thead><tr><th>Ordre</th><th>Famille</th><th>Qté</th><th>Priorité</th><th>Échéance</th><th>Défauts prédits (plaques)</th><th>Retouche</th><th>Abst.</th><th>Fin</th><th>Retard (j)</th></tr></thead>
            <tbody>{scn.data.orders.map((o) => {
              const q = quality.get(o.order_id), m = metrics.get(o.order_id);
              return (
                <tr key={o.order_id}>
                  <td>{o.order_id}</td><td>{o.product_family}</td><td>{o.quantity}</td>
                  <td><Badge tone={o.priority === "haute" ? "bad" : o.priority === "basse" ? "muted" : "info"}>{o.priority}</Badge></td>
                  <td>{o.due_date}</td>
                  <td>{q ? Object.entries(q.defects).map(([k, v]) => `${k}×${v}`).join(", ") : "—"}</td>
                  <td>{q ? `${q.rework_minutes} min` : "—"}</td><td>{q ? q.abstentions : "—"}</td>
                  <td>{m ? fmtDate(m.completion) : "—"}</td>
                  <td>{m ? (m.tardiness_days > 0 ? <Badge tone="bad">{m.tardiness_days}</Badge> : <Badge tone="ok">0</Badge>) : "—"}</td>
                </tr>
              );
            })}</tbody>
          </table></div>
        </Card>
      )}
    </Page>
  );
}
