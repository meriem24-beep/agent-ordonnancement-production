import { useMemo, useState } from "react";
import type { ScheduleRow } from "../types";
import { colorOf } from "./Ui";

const DAY = 480; // minutes de travail par jour (8 h → 16 h)
const PX = 1.5; // pixels par minute
const ROW = 26;
const LEFT = 150;

function modelMinute(ts: string, days: string[]): number {
  const d = ts.slice(0, 10);
  const di = days.indexOf(d);
  const h = Number(ts.slice(11, 13)), m = Number(ts.slice(14, 16));
  return di * DAY + (h - 8) * 60 + m;
}

export function Gantt({ rows, by, highlight }: { rows: ScheduleRow[]; by: "machine_id" | "operator_id"; highlight?: Set<string> }) {
  const [sel, setSel] = useState<ScheduleRow | null>(null);
  const [order, setOrder] = useState<string>("");
  const { days, resources } = useMemo(() => {
    const d = Array.from(new Set(rows.map((r) => r.start.slice(0, 10)).concat(rows.map((r) => r.end.slice(0, 10))))).sort();
    const res = Array.from(new Set(rows.map((r) => r[by]))).sort();
    return { days: d, resources: res };
  }, [rows, by]);
  if (!rows.length) return <div className="muted pad">Aucune opération à afficher.</div>;
  const width = LEFT + days.length * DAY * PX + 20;
  const height = 34 + resources.length * ROW;
  const orders = Array.from(new Set(rows.map((r) => r.order_id))).sort();
  return (
    <div>
      <div className="toolbar">
        <label>Mettre en évidence un ordre&nbsp;
          <select value={order} onChange={(e) => setOrder(e.target.value)}>
            <option value="">— aucun —</option>
            {orders.map((o) => <option key={o}>{o}</option>)}
          </select>
        </label>
        {sel && (
          <span className="detail">
            <strong>{sel.operation_id}</strong> · ordre {sel.order_id} · {sel.machine_type} · {sel.machine_id} / {sel.operator_id} · {sel.start.slice(5, 16)} → {sel.end.slice(11, 16)} ({sel.duration_minutes} min)
          </span>
        )}
      </div>
      <div className="scroll-x gantt">
        <svg width={width} height={height} role="img" aria-label="Diagramme de Gantt">
          {days.map((d, i) => (
            <g key={d}>
              <rect x={LEFT + i * DAY * PX} y={0} width={DAY * PX} height={height} className={i % 2 ? "band" : "band2"} />
              <text x={LEFT + i * DAY * PX + 4} y={14} className="tick">{d.slice(5)}</text>
            </g>
          ))}
          {resources.map((res, r) => (
            <g key={res}>
              <text x={6} y={34 + r * ROW + 17} className="rlabel">{res}</text>
              <line x1={0} x2={width} y1={34 + r * ROW + ROW} y2={34 + r * ROW + ROW} className="grid" />
              {rows.filter((x) => x[by] === res).map((x) => {
                const s = modelMinute(x.start, days), e = modelMinute(x.end, days);
                const dim = (order && x.order_id !== order) || (highlight && !highlight.has(x.operation_id) && highlight.size > 0);
                return (
                  <rect key={x.operation_id} x={LEFT + s * PX} y={34 + r * ROW + 3} width={Math.max(2, (e - s) * PX - 1)} height={ROW - 6} rx={3}
                    fill={colorOf(x.order_id)} opacity={dim ? 0.18 : 0.95} stroke={sel?.operation_id === x.operation_id ? "var(--fg)" : "none"} strokeWidth={2}
                    onClick={() => setSel(x)} style={{ cursor: "pointer" }}>
                    <title>{`${x.operation_id} — ${x.order_id}\n${x.start.slice(5, 16)} → ${x.end.slice(11, 16)}`}</title>
                  </rect>
                );
              })}
            </g>
          ))}
        </svg>
      </div>
      <p className="muted small">Les week-ends sont omis : seules les heures ouvrées (8 h → 16 h) sont représentées. Une couleur = un ordre de fabrication.</p>
    </div>
  );
}
