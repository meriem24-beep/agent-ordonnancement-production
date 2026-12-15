import { api, useLoad } from "../api";
import { BarList } from "../components/Charts";
import { Card, ErrorBox, Loading, Page, Stat } from "../components/Ui";

export default function DataPage() {
  const { data, error, loading } = useLoad(api.datasetSummary);
  return (
    <Page title="Données réelles" subtitle="Le projet n'utilise aucune donnée synthétique pour l'IA : le dataset est public, réel et vérifiable à l'adresse indiquée.">
      {loading && <Loading />}
      {error && <ErrorBox error={error} />}
      {data && (
        <>
          <Card title={data.meta.name}>
            <dl className="kv">
              <dt>Source Kaggle</dt><dd><a href={data.meta.kaggle_url} target="_blank" rel="noreferrer">{data.meta.kaggle_url}</a></dd>
              <dt>Source d'origine (UCI)</dt><dd><a href={data.meta.uci_url} target="_blank" rel="noreferrer">{data.meta.uci_url}</a></dd>
              <dt>DOI</dt><dd><a href={data.meta.doi} target="_blank" rel="noreferrer">{data.meta.doi}</a></dd>
              <dt>Auteurs</dt><dd>{data.meta.authors}</dd>
              <dt>Licence</dt><dd>{data.meta.license}</dd>
              <dt>Téléchargé le</dt><dd>{data.source.downloaded_at ?? "—"} <span className="muted">(sha256 {data.source.sha256?.slice(0, 12) ?? "—"}…)</span></dd>
            </dl>
          </Card>
          <div className="grid stats">
            <Stat label="Plaques" value={data.quality.rows} />
            <Stat label="Variables" value={data.quality.columns} />
            <Stat label="Valeurs manquantes" value={data.quality.missing_values} tone={data.quality.missing_values === 0 ? "ok" : "warn"} />
            <Stat label="Lignes dupliquées" value={data.quality.duplicate_rows} />
            <Stat label="Déséquilibre (max/min)" value={`× ${data.quality.imbalance_ratio}`} hint="justifie le F1 macro" />
          </div>
          <div className="grid">
            <Card title="Répartition des défauts (cible)">
              <BarList items={Object.entries(data.quality.class_distribution).map(([label, value]) => ({ label, value }))} />
            </Card>
            <Card title="Contrôles qualité">
              <ul className="muted">
                <li>Lignes écartées (zéro ou plusieurs défauts) : {data.quality.dropped_rows_multiple_or_no_label}</li>
                <li>Variables constantes : {data.quality.constant_features.length ? data.quality.constant_features.join(", ") : "aucune"}</li>
                <li>Aucune valeur n'est modifiée ni imputée : les données restent celles de la source.</li>
              </ul>
            </Card>
          </div>
          <Card title="Statistiques des 27 variables" wide>
            <div className="scroll-x"><table className="tbl">
              <thead><tr><th>Variable</th><th>Moyenne</th><th>Écart-type</th><th>Min</th><th>Médiane</th><th>Max</th></tr></thead>
              <tbody>{data.features.map((f) => (
                <tr key={f.feature}><td>{f.feature}</td><td>{f.mean}</td><td>{f.std}</td><td>{f.min}</td><td>{f["50%"]}</td><td>{f.max}</td></tr>
              ))}</tbody>
            </table></div>
          </Card>
          <Card title="Citation"><p className="muted">{data.meta.citation}</p></Card>
        </>
      )}
    </Page>
  );
}
