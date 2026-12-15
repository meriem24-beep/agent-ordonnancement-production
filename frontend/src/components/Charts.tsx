import { colorOf } from "./Ui";

export function BarList({ items, max, format }: { items: { label: string; value: number }[]; max?: number; format?: (v: number) => string }) {
  const m = max ?? Math.max(...items.map((i) => i.value), 1e-9);
  return (
    <div className="bars">
      {items.map((i) => (
        <div className="bar-row" key={i.label}>
          <span className="bar-l" title={i.label}>{i.label}</span>
          <div className="bar-t"><div className="bar-f" style={{ width: `${Math.max(1, (i.value / m) * 100)}%`, background: colorOf(i.label) }} /></div>
          <span className="bar-v">{format ? format(i.value) : i.value}</span>
        </div>
      ))}
    </div>
  );
}

export function ConfusionMatrix({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const rowMax = matrix.map((r) => Math.max(1, r.reduce((a, b) => a + b, 0)));
  return (
    <div className="scroll-x">
      <table className="cm">
        <thead>
          <tr><th>vrai \ prédit</th>{labels.map((l) => <th key={l}>{l}</th>)}</tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i]}>
              <th>{labels[i]}</th>
              {row.map((v, j) => {
                const a = v / rowMax[i];
                return (
                  <td key={j} className={i === j ? "diag" : ""} style={{ background: `color-mix(in srgb, ${i === j ? "var(--ok)" : "var(--bad)"} ${Math.round(a * 85)}%, transparent)` }}>
                    {v}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function LineChart({ series, height = 180 }: { series: { name: string; color: string; points: { x: number; y: number }[] }[]; height?: number }) {
  const w = 560;
  const pts = series.flatMap((s) => s.points);
  if (!pts.length) return null;
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (x: number) => 40 + ((x - x0) / Math.max(1e-9, x1 - x0)) * (w - 50);
  const sy = (y: number) => height - 24 - ((y - y0) / Math.max(1e-9, y1 - y0)) * (height - 40);
  return (
    <svg viewBox={`0 0 ${w} ${height}`} className="line" role="img" aria-label="Courbes de perte">
      <line x1="40" y1={height - 24} x2={w - 10} y2={height - 24} className="axis" />
      <line x1="40" y1="8" x2="40" y2={height - 24} className="axis" />
      <text x="4" y="16" className="tick">{y1.toFixed(2)}</text>
      <text x="4" y={height - 26} className="tick">{y0.toFixed(2)}</text>
      <text x="40" y={height - 8} className="tick">{x0}</text>
      <text x={w - 40} y={height - 8} className="tick">{x1}</text>
      {series.map((s) => (
        <polyline key={s.name} fill="none" stroke={s.color} strokeWidth="2" points={s.points.map((p) => `${sx(p.x)},${sy(p.y)}`).join(" ")} />
      ))}
      {series.map((s, i) => (
        <g key={s.name} transform={`translate(${w - 150},${14 + i * 16})`}>
          <rect width="10" height="10" fill={s.color} /><text x="16" y="9" className="tick">{s.name}</text>
        </g>
      ))}
    </svg>
  );
}
