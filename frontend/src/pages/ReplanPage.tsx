import { useState } from "react";
import { api, ApiError, useLoad } from "../api";
import { Gantt } from "../components/Gantt";
import { Badge, Card, ErrorBox, Loading, Page, Stat } from "../components/Ui";
import type { EventDraft, Proposal } from "../types";

const KINDS: { value: EventDraft["type"]; label: string }[] = [
  { value: "panne_machine", label: "Panne de machine" },
  { value: "absence_operateur", label: "Absence d'opérateur" },
  { value: "commande_urgente", label: "Commande urgente" },
];
const FAMILIES = ["coffret_industriel", "armoire_electrique", "caisson_machine"];

export default function ReplanPage() {
  const sched = useLoad(api.schedule);
  const scn = useLoad(api.scenario);
  const [kind, setKind] = useState<EventDraft["type"]>("panne_machine");
  const [at, setAt] = useState("");
  const [ev, setEv] = useState<EventDraft>({ type: "panne_machine" });
  const [prop, setProp] = useState<Proposal | null>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);

  const guard = async (fn: () => Promise<void>) => {
    setBusy(true); setErr(null); setMsg(null);
    try { await fn(); } catch (e) { setErr(e instanceof ApiError ? e : new ApiError(0, "ERREUR", String(e))); } finally { setBusy(false); }
  };
  const suggest = (k: EventDraft["type"]) => guard(async () => {
    const r = await api.suggest(k, at || undefined);
    setAt(r.replan_at); setEv(r.event); setProp(null);
  });
  const propose = () => guard(async () => { setProp(await api.propose(at, ev)); });
  const approve = () => guard(async () => {
    if (!prop) return;
    await api.approve(prop.proposal_id);
    setMsg("Replanification appliquée au planning courant. Elle est enregistrée dans le journal d'audit.");
    setProp(null); sched.reload(); scn.reload();
  });
  const reject = () => guard(async () => {
    if (!prop) return;
    await api.reject(prop.proposal_id);
    setMsg("Proposition rejetée : le planning courant est inchangé."); setProp(null);
  });

  const machines = scn.data?.machines ?? [];
  const operators = scn.data?.operators ?? [];
  const moved = prop?.comparison.filter((c) => c.status === "déplacée" || c.status === "nouvelle") ?? [];
  const changedIds = new Set(moved.map((c) => c.operation_id));
  return (
    <Page title="Replanification sur aléa" subtitle="Une panne, une absence ou une commande urgente recalcule les opérations futures. Les opérations déjà commencées sont gelées. Rien n'est appliqué sans votre validation.">
      {sched.loading && <Loading />}
      {sched.error && (sched.error.code === "AUCUN_PLANNING" ? <div className="alert warn">Calculez d'abord un planning dans la page <a href="#/planning">Planning</a>.</div> : <ErrorBox error={sched.error} />)}
      {sched.data && (
        <>
          <Card title="1. Décrire l'événement">
            <div className="toolbar">
              <label>Type d'événement
                <select value={kind} onChange={(e) => { const k = e.target.value as EventDraft["type"]; setKind(k); setEv({ type: k }); setProp(null); }}>
                  {KINDS.map((k) => <option key={k.value} value={k.value}>{k.label}</option>)}
                </select>
              </label>
              <label>Instant de replanification (AAAA-MM-JJ HH:MM)
                <input value={at} placeholder={sched.data.suggested_replan_at} onChange={(e) => setAt(e.target.value)} style={{ width: 190 }} />
              </label>
              <button className="ghost" onClick={() => suggest(kind)} disabled={busy}>Proposer un événement sans conflit</button>
            </div>
            {kind !== "commande_urgente" && (
              <div className="toolbar">
                <label>{kind === "panne_machine" ? "Machine" : "Opérateur"}
                  <select value={ev.target ?? ""} onChange={(e) => setEv({ ...ev, target: e.target.value })}>
                    <option value="">— choisir —</option>
                    {(kind === "panne_machine" ? machines.map((m) => ({ id: m.machine_id, l: `${m.machine_id} — ${m.machine_name}` })) : operators.map((o) => ({ id: o.operator_id, l: `${o.operator_id} — ${o.operator_name}` }))).map((x) => <option key={x.id} value={x.id}>{x.l}</option>)}
                  </select>
                </label>
                <label>Début
                  <input value={ev.start ?? ""} placeholder="2026-12-16 11:00" onChange={(e) => setEv({ ...ev, start: e.target.value })} style={{ width: 170 }} />
                </label>
                <label>Durée (min)
                  <input type="number" min={15} max={480} value={ev.duration_minutes ?? 120} onChange={(e) => setEv({ ...ev, duration_minutes: Number(e.target.value) })} style={{ width: 90 }} />
                </label>
              </div>
            )}
            {kind === "commande_urgente" && (
              <div className="toolbar">
                <label>Famille
                  <select value={ev.family ?? FAMILIES[0]} onChange={(e) => setEv({ ...ev, family: e.target.value })}>{FAMILIES.map((f) => <option key={f}>{f}</option>)}</select>
                </label>
                <label>Quantité
                  <input type="number" min={1} max={60} value={ev.quantity ?? 10} onChange={(e) => setEv({ ...ev, quantity: Number(e.target.value) })} style={{ width: 90 }} />
                </label>
              </div>
            )}
            <button onClick={propose} disabled={busy || !at}>{busy ? "Calcul…" : "2. Calculer une proposition"}</button>
          </Card>
          {err && <ErrorBox error={err} />}
          {msg && <div className="alert ok">{msg}</div>}
          {prop && (
            <>
              <Card title="3. Comparaison et décision" right={<Badge tone={prop.validation.status === "PASS" ? "ok" : "bad"}>validation indépendante {prop.validation.status}</Badge>}>
                <div className="grid stats">
                  <Stat label="Opérations gelées" value={prop.frozen} />
                  <Stat label="Opérations déplacées" value={prop.comparison.filter((c) => c.status === "déplacée").length} tone="warn" />
                  <Stat label="Opérations nouvelles" value={prop.comparison.filter((c) => c.status === "nouvelle").length} />
                  <Stat label="Ordres plus en retard" value={prop.delayed_orders.length} tone={prop.delayed_orders.length ? "bad" : "ok"} />
                  <Stat label="Retard pondéré" value={`${prop.kpis_before.weighted_tardiness} → ${prop.kpis_after.weighted_tardiness}`} />
                </div>
                <ul>{prop.explanation.map((l, i) => <li key={i}>{l}</li>)}</ul>
                {prop.validation.errors.length > 0 && <div className="alert bad"><ul>{prop.validation.errors.slice(0, 6).map((e, i) => <li key={i}>{e}</li>)}</ul></div>}
                <div className="toolbar">
                  <button onClick={approve} disabled={busy || prop.validation.status !== "PASS"}>Valider et appliquer</button>
                  <button className="danger" onClick={reject} disabled={busy}>Rejeter</button>
                </div>
              </Card>
              <Card title="Opérations modifiées">
                {moved.length === 0 ? <p className="muted">Aucune opération future n'est modifiée.</p> : (
                  <div className="scroll-x"><table className="tbl"><thead><tr><th>Opération</th><th>Ordre</th><th>Statut</th><th>Avant</th><th>Après</th></tr></thead>
                    <tbody>{moved.slice(0, 60).map((c) => (
                      <tr key={c.operation_id}><td>{c.operation_id}</td><td>{c.order_id}</td>
                        <td className={c.status === "nouvelle" ? "status-new" : "status-moved"}>{c.status}</td>
                        <td>{c.old_start ? `${c.old_machine} · ${c.old_start.slice(5, 16)}` : "—"}</td><td>{c.new_machine} · {c.new_start.slice(5, 16)}</td></tr>
                    ))}</tbody></table></div>
                )}
              </Card>
              <Card title="Gantt proposé (opérations modifiées en couleur, les autres estompées)" wide>
                <Gantt rows={prop.schedule} by="machine_id" highlight={changedIds} />
              </Card>
            </>
          )}
        </>
      )}
    </Page>
  );
}
