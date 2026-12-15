import { useState } from "react";
import { api, useLoad } from "../api";
import { Gantt } from "../components/Gantt";
import { Card, ErrorBox, Loading, Page } from "../components/Ui";

export default function GanttPage() {
  const { data, error, loading } = useLoad(api.schedule);
  const [by, setBy] = useState<"machine_id" | "operator_id">("machine_id");
  return (
    <Page title="Diagramme de Gantt" subtitle="Cliquez sur une opération pour voir ses détails ; choisissez un ordre pour suivre son parcours dans l'atelier.">
      {loading && <Loading />}
      {error && (error.code === "AUCUN_PLANNING" ? <div className="alert warn">Aucun planning calculé. Lancez la résolution depuis la page <a href="#/planning">Planning</a>.</div> : <ErrorBox error={error} />)}
      {data && (
        <Card title={by === "machine_id" ? "Par machine" : "Par opérateur"} right={
          <select value={by} onChange={(e) => setBy(e.target.value as "machine_id" | "operator_id")} aria-label="Regrouper par">
            <option value="machine_id">Regrouper par machine</option>
            <option value="operator_id">Regrouper par opérateur</option>
          </select>}>
          <Gantt rows={data.schedule} by={by} />
        </Card>
      )}
    </Page>
  );
}
