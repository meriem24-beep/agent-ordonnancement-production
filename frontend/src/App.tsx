import { useEffect, useState } from "react";
import { getApiKey, setApiKey } from "./api";
import Dashboard from "./pages/Dashboard";
import DataPage from "./pages/DataPage";
import AiPage from "./pages/AiPage";
import PlanningPage from "./pages/PlanningPage";
import GanttPage from "./pages/GanttPage";
import ReplanPage from "./pages/ReplanPage";
import AssistantPage from "./pages/AssistantPage";
import DocsPage from "./pages/DocsPage";

const ROUTES: { path: string; label: string; icon: string; el: () => JSX.Element }[] = [
  { path: "", label: "Tableau de bord", icon: "▦", el: Dashboard },
  { path: "donnees", label: "Données réelles", icon: "▤", el: DataPage },
  { path: "ia", label: "IA : défauts", icon: "◈", el: AiPage },
  { path: "planning", label: "Planning", icon: "☰", el: PlanningPage },
  { path: "gantt", label: "Gantt", icon: "▬", el: GanttPage },
  { path: "replanification", label: "Replanification", icon: "↻", el: ReplanPage },
  { path: "assistant", label: "Assistant (mini-LLM)", icon: "✦", el: AssistantPage },
  { path: "documents", label: "Documents", icon: "❏", el: DocsPage },
];

function currentPath(): string {
  return window.location.hash.replace(/^#\/?/, "");
}

export default function App() {
  const [path, setPath] = useState(currentPath());
  const [key, setKey] = useState(getApiKey());
  useEffect(() => {
    const on = () => setPath(currentPath());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const route = ROUTES.find((r) => r.path === path) ?? ROUTES[0];
  const View = route.el;
  return (
    <div className="layout">
      <aside className="side">
        <div className="brand">Atelier IA<small>ordonnancement · qualité · mini-LLM</small></div>
        <nav className="nav">
          {ROUTES.map((r) => (
            <a key={r.path} href={`#/${r.path}`} className={r.path === route.path ? "active" : ""}>
              <span aria-hidden>{r.icon}</span>{r.label}
            </a>
          ))}
        </nav>
        <div className="key">
          <label style={{ color: "var(--side-fg)" }}>Clé d'API (si activée)
            <input type="password" value={key} autoComplete="off" onChange={(e) => { setKey(e.target.value); setApiKey(e.target.value); }} />
          </label>
        </div>
      </aside>
      <main key={route.path}><View /></main>
    </div>
  );
}
