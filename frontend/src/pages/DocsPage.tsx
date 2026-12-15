import { useState } from "react";
import { api, useLoad } from "../api";
import { Markdown } from "../components/Markdown";
import { Card, ErrorBox, Loading, Page } from "../components/Ui";

export default function DocsPage() {
  const list = useLoad(api.docs);
  const [name, setName] = useState<string>("README.md");
  const doc = useLoad(() => api.doc(name), [name]);
  return (
    <Page title="Documents du projet" subtitle="README, architecture, fiche du dataset, rapport d'IA et fiche du mini-LLM, servis par l'API.">
      {list.error && <ErrorBox error={list.error} />}
      <div className="toolbar">
        {list.data?.docs.map((d) => <button key={d} className={d === name ? "" : "ghost"} onClick={() => setName(d)}>{d.replace(".md", "")}</button>)}
      </div>
      <Card>
        {doc.loading && <Loading />}
        {doc.error && <ErrorBox error={doc.error} />}
        {doc.data && <Markdown source={doc.data.markdown} />}
      </Card>
    </Page>
  );
}
