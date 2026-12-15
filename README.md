# Atelier IA — ordonnancement de production piloté par IA

Projet n°23 (« Système intelligent d'aide à la décision pour l'ordonnancement et la replanification de la production industrielle »).
Un atelier de tôlerie est planifié par un solveur d'optimisation ; **un classifieur entraîné sur un dataset réel** prédit les défauts de plaques d'acier et fixe la durée des opérations de contrôle et retouche ; **un mini-LLM construit par l'équipe** répond aux questions en citant ses sources ; l'interface est une **application React + TypeScript** servie par une **API FastAPI**.

## Ce qui répond aux exigences de l'enseignant

| Exigence | Réalisation |
| --- | --- |
| Vraie partie IA (prédiction / classification) | Classification multiclasse du type de défaut (7 classes), 4 modèles comparés, protocole sans fuite, abstention sur faible confiance — `atelier/ml/` |
| Vrai dataset Kaggle, **aucune donnée synthétique** | **Steel Plates Faults** : https://www.kaggle.com/datasets/uciml/faulty-steel-plates (origine UCI : https://archive.ics.uci.edu/dataset/198/steel+plates+faults, DOI 10.24432/C5J88N, CC BY 4.0). 1941 plaques réelles, téléchargées par `scripts/download_data.py`, jamais générées |
| Mini-LLM créé par l'équipe | Transformer causal écrit en PyTorch, tokenizer BPE écrit à la main, entraîné depuis zéro sur le corpus du projet, utilisé en RAG avec sources citées — `atelier/llm/` |
| Vrai frontend | React 18 + TypeScript + Vite : tableau de bord, données, IA, planning, Gantt, replanification, assistant, documents — `frontend/` |

## Lancer le projet (une commande)

```bash
docker compose up --build
```

Au premier démarrage le conteneur télécharge le dataset réel, entraîne le classifieur (quelques secondes) puis le mini-LLM (quelques minutes sur CPU, `LLM_STEPS` dans `.env`), et sert l'application sur http://localhost:8000.
L'état est conservé dans `data/raw/`, `models/` et `logs/` : les démarrages suivants sont immédiats.

Sans Docker : `./run.sh` (Linux/macOS) ou `.\run.ps1` (Windows PowerShell).

Si le téléchargement automatique échoue (réseau, Kaggle) : télécharger `faults.csv` depuis la page Kaggle ci-dessus et le placer dans `data/raw/faults.csv`. **Le projet refuse de démarrer l'IA sans données réelles : il ne fabrique jamais de données.**

## Commandes utiles

```bash
pip install -r requirements-dev.txt        # outils de développement
python scripts/download_data.py            # dataset réel + contrôle qualité
python -m atelier.ml.train                 # classifieur de défauts (écrit models/ml_metrics.json)
python -m atelier.llm.train                # mini-LLM (écrit models/minillm_report.json)
python scripts/make_reports.py             # docs/ML_REPORT.md et résultats du rapport LaTeX
pytest --cov=atelier                       # tests
cd frontend && npm install && npm run dev  # frontend en développement (proxy vers :8000)
```

## Architecture

Voir [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) : parcours d'une requête, composants, décisions et limites.
Autres documents : [fiche du dataset](docs/DATASET_CARD.md), [mini-LLM](docs/MINI_LLM.md), [sécurité](docs/SECURITY.md), [rapport d'IA](docs/ML_REPORT.md).

## Structure du dépôt

```
atelier/ml/          dataset réel, entraînement, inférence
atelier/scheduling/  scénario, heuristique, CP-SAT, replanification, validateur indépendant
atelier/llm/         tokenizer BPE, MiniGPT, entraînement, recherche documentaire, assistant
atelier/api/         API FastAPI v1 (clé d'API, audit, format d'erreur unique)
frontend/            application React + TypeScript
corpus/              corpus du mini-LLM (rédigé par l'équipe)
data/plant/          configuration d'atelier (machines, opérateurs, outillages, réglages)
tests/               tests unitaires, d'intégration et d'API
docs/                documentation et modèle de rapport LaTeX
```

## Limites assumées

- Le dataset ne contient **que des plaques défectueuses** : le modèle classe le *type* de défaut, il ne prédit pas « défaut ou non ».
- Les ordres de fabrication sont **dérivés** des plaques réelles par des règles documentées ; les machines, opérateurs et durées de retouche sont des paramètres d'atelier, pas des mesures. Les résultats d'ordonnancement valent pour ce modèle d'atelier.
- Le mini-LLM est un modèle pédagogique de petite taille : fiable uniquement grâce aux sources qu'il reçoit ; l'application affiche son taux d'appui sur les sources et refuse de répondre sans source pertinente.
- OR-Tools CP-SAT peut renvoyer `UNKNOWN` sur les grandes instances ; l'application bascule alors sur l'heuristique et le signale. Le planning affiché est toujours contrôlé par le validateur indépendant.
