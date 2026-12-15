import type { ReactNode } from "react";
import { ApiError } from "../api";

export const pct = (x: number, d = 1): string => `${(x * 100).toFixed(d)} %`;
export const num = (x: number, d = 3): string => x.toFixed(d);
export const fmtDate = (s: string): string => s.replace("T", " ").slice(0, 16);

export function Card({ title, children, right, wide }: { title?: string; children: ReactNode; right?: ReactNode; wide?: boolean }) {
  return (
    <section className={`card${wide ? " wide" : ""}`}>
      {(title || right) && (
        <header className="card-h">
          {title && <h3>{title}</h3>}
          {right}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, hint, tone }: { label: string; value: ReactNode; hint?: string; tone?: "ok" | "bad" | "warn" }) {
  return (
    <div className={`stat ${tone ?? ""}`}>
      <div className="stat-v">{value}</div>
      <div className="stat-l">{label}</div>
      {hint && <div className="stat-h">{hint}</div>}
    </div>
  );
}

export function Badge({ tone, children }: { tone: "ok" | "bad" | "warn" | "info" | "muted"; children: ReactNode }) {
  return <span className={`badge ${tone}`}>{children}</span>;
}

export function Loading({ text = "Chargement…" }: { text?: string }) {
  return <div className="muted pad">{text}</div>;
}

export function ErrorBox({ error }: { error: ApiError }) {
  const setup = error.code === "DATASET_ABSENT" || error.code === "MODELE_ABSENT" || error.code === "LLM_ABSENT";
  return (
    <div className={`alert ${setup ? "warn" : "bad"}`} role="alert">
      <strong>{setup ? "Étape de préparation requise" : "Erreur"}</strong>
      <div style={{ whiteSpace: "pre-wrap" }}>{error.message}</div>
      <code>{error.code}</code>
    </div>
  );
}

export function Page({ title, subtitle, children }: { title: string; subtitle?: string; children: ReactNode }) {
  return (
    <div className="page">
      <h2>{title}</h2>
      {subtitle && <p className="muted lead">{subtitle}</p>}
      {children}
    </div>
  );
}

export function colorOf(key: string): string {
  let h = 0;
  for (let i = 0; i < key.length; i++) h = (h * 31 + key.charCodeAt(i)) % 360;
  return `hsl(${h} 62% 52%)`;
}
