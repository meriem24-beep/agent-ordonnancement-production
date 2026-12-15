import { useState } from "react";
import { api, ApiError, useLoad } from "../api";
import { LineChart } from "../components/Charts";
import { Badge, Card, ErrorBox, Page, Stat } from "../components/Ui";
import type { AskResult } from "../types";

const SUGGESTIONS = [
  "Qu'est-ce que le makespan ?",
  "Que signifie le statut UNKNOWN ?",
  "Comment l'intelligence artificielle influence-t-elle le planning ?",
  "Où trouver le dataset ?",
  "Que veut dire une opération gelée ?",
  "Quels sont les résultats du classifieur ?",
];

export default function AssistantPage() {
  const status = useLoad(api.assistantStatus);
  const report = useLoad(api.llmReport);
  const [q, setQ] = useState("");
  const [log, setLog] = useState<{ q: string; a: AskResult }[]>([]);
  const [err, setErr] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);

  const ask = async (text: string) => {
    if (text.trim().length < 3) return;
    setBusy(true); setErr(null);
    try { const a = await api.ask(text); setLog((l) => [...l, { q: text, a }]); setQ(""); }
    catch (e) { setErr(e instanceof ApiError ? e : new ApiError(0, "ERREUR", String(e))); }
    finally { setBusy(false); }
  };
  const r = report.data;
  return (
    <Page title="Assistant : notre mini-LLM" subtitle="Un petit Transformer construit et entraîné par l'équipe depuis zéro. Il répond à partir de passages retrouvés dans les documents du projet, cités comme sources.">
      {status.data && !status.data.llm_ready && <div className="alert warn"><strong>Mini-LLM non entraîné.</strong> Les réponses sont de simples extraits documentaires. Lancez <code>python -m atelier.llm.train</code>.</div>}
      <div className="grid">
        <Card title="Poser une question">
          <div className="chips" style={{ marginBottom: 12 }}>{SUGGESTIONS.map((s) => <button key={s} className="chip" onClick={() => ask(s)} disabled={busy}>{s}</button>)}</div>
          <div className="toolbar">
            <input style={{ flex: 1, minWidth: 220 }} value={q} maxLength={400} placeholder="Votre question sur le planning, l'IA ou les données…"
              onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") ask(q); }} aria-label="Question" />
            <button onClick={() => ask(q)} disabled={busy}>{busy ? "…" : "Envoyer"}</button>
          </div>
          {err && <ErrorBox error={err} />}
          <div className="chat">
            {log.map((m, i) => (
              <div key={i}>
                <div className="msg q">{m.q}</div>
                <div className="msg a">
                  <div>{m.a.answer}</div>
                  <p className="small muted" style={{ margin: "8px 0 0" }}>
                    <Badge tone="info">{m.a.generated_by}</Badge>{" "}
                    {m.a.grounding !== null && <Badge tone={m.a.grounding >= 0.4 ? "ok" : "warn"}>appui sur les sources {Math.round(m.a.grounding * 100)} %</Badge>}
                  </p>
                  {m.a.warning && <div className="alert warn small">{m.a.warning}</div>}
                  {m.a.sources.map((s, k) => <div className="src" key={k}><strong>{s.source}</strong> (pertinence {s.score}) — {s.text.slice(0, 260)}{s.text.length > 260 ? "…" : ""}</div>)}
                </div>
              </div>
            ))}
          </div>
        </Card>
        <Card title="Fiche du modèle">
          {report.error && <ErrorBox error={report.error} />}
          {r && (
            <>
              <div className="grid stats" style={{ marginBottom: 8 }}>
                <Stat label="Paramètres" value={r.parameters.toLocaleString("fr-FR")} />
                <Stat label="Perplexité (validation)" value={r.val_perplexity} />
                <Stat label="F1 mots, questions inédites" value={r.heldout_eval.token_f1} hint={`${r.heldout_eval.n} questions`} />
              </div>
              <p className="muted small">{r.config.n_layer} couches, {r.config.n_head} têtes, dimension {r.config.n_embd}, contexte {r.config.block_size} tokens, vocabulaire BPE {r.config.vocab_size} ; {r.steps} étapes sur {r.device} en {r.seconds} s. Entraîné depuis une initialisation aléatoire, sans poids préentraînés.</p>
              <LineChart series={[
                { name: "perte train", color: "#1f5eff", points: r.history.map((h) => ({ x: h.step, y: h.train_loss })) },
                { name: "perte validation", color: "#d98a00", points: r.history.map((h) => ({ x: h.step, y: h.val_loss })) },
              ]} />
              <p className="muted small"><strong>Limites :</strong> modèle pédagogique de petite taille, entraîné sur un corpus court. Il peut se tromper ; l'indicateur d'appui sur les sources et les passages cités permettent de vérifier chaque réponse.</p>
            </>
          )}
        </Card>
      </div>
    </Page>
  );
}
