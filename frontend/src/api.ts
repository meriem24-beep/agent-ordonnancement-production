import { useCallback, useEffect, useState } from "react";
import type {
  AskResult, AuditEvent, DatasetSummary, EventDraft, Health, LlmReport, MlMetrics, PlateRow, Prediction,
  Proposal, ScenarioPayload, SchedulePayload,
} from "./types";

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string) {
    super(message);
  }
}

let apiKey = localStorage.getItem("atelier_api_key") ?? "";
export const getApiKey = (): string => apiKey;
export const setApiKey = (k: string): void => {
  apiKey = k;
  localStorage.setItem("atelier_api_key", k);
};

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKey) headers["X-API-Key"] = apiKey;
  let res: Response;
  try {
    res = await fetch(`/api/v1${path}`, { ...init, headers });
  } catch {
    throw new ApiError(0, "RESEAU", "Impossible de joindre l'API. Le serveur est-il démarré ?");
  }
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const err = (data as { error?: { code?: string; message?: string } } | null)?.error;
    throw new ApiError(res.status, err?.code ?? "ERREUR", err?.message ?? res.statusText);
  }
  return data as T;
}

const post = <T,>(path: string, body?: unknown): Promise<T> =>
  request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  health: () => request<Health>("/health"),
  meta: () => request<{ data_error: string | null; model_error: string | null; rework_minutes: Record<string, number>; actions: Record<string, string>; faults: string[]; features: string[] }>("/meta"),
  datasetSummary: () => request<DatasetSummary>("/dataset/summary"),
  datasetSample: (n = 12, fault?: string) => request<{ rows: PlateRow[] }>(`/dataset/sample?n=${n}${fault ? `&fault=${fault}` : ""}`),
  mlMetrics: () => request<MlMetrics>("/ml/metrics"),
  predict: (rows: Record<string, number>[]) => post<{ predictions: Prediction[]; threshold: number }>("/ml/predict", { rows }),
  predictPlates: (ids: number[]) => post<{ predictions: Prediction[]; threshold: number }>("/ml/predict", { plate_ids: ids }),
  scenario: () => request<ScenarioPayload>("/scenario"),
  rebuild: (n_orders: number) => post<{ ok: boolean }>("/scenario/rebuild", { n_orders }),
  solve: (method: string, time_limit: number) => post<SchedulePayload>("/schedule/solve", { method, time_limit }),
  schedule: () => request<SchedulePayload>("/schedule"),
  suggest: (kind: string, at?: string) => post<{ replan_at: string; event: EventDraft }>(`/replan/suggest?kind=${kind}${at ? `&replan_at=${encodeURIComponent(at)}` : ""}`),
  propose: (replan_at: string, event: EventDraft) => post<Proposal>("/replan/propose", { replan_at, event }),
  approve: (id: string) => post<SchedulePayload>(`/replan/${id}/approve`),
  reject: (id: string) => post<{ ok: boolean }>(`/replan/${id}/reject`),
  ask: (question: string) => post<AskResult>("/assistant/ask", { question }),
  assistantStatus: () => request<{ llm_ready: boolean; error: string | null }>("/assistant/status"),
  llmReport: () => request<LlmReport>("/llm/report"),
  audit: (limit = 30) => request<{ events: AuditEvent[] }>(`/audit?limit=${limit}`),
  docs: () => request<{ docs: string[] }>("/docs"),
  doc: (name: string) => request<{ name: string; markdown: string }>(`/docs/${name}`),
};

export function useLoad<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);
  const [tick, setTick] = useState(0);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const run = useCallback(fn, deps);
  useEffect(() => {
    let alive = true;
    setLoading(true);
    run()
      .then((d) => { if (alive) { setData(d); setError(null); } })
      .catch((e: unknown) => { if (alive) { setData(null); setError(e instanceof ApiError ? e : new ApiError(0, "ERREUR", String(e))); } })
      .finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
  }, [run, tick]);
  return { data, error, loading, reload: () => setTick((t) => t + 1) };
}
