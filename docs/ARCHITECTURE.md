# Architecture

## Vue d'ensemble

```mermaid
flowchart LR
    K[(Kaggle / UCI<br/>Steel Plates Faults)] -->|download_data.py| RAW[data/raw/faults.csv]
    RAW --> ML[Entraînement ML<br/>4 modèles, CV, test unique]
    ML --> MODEL[(defect_classifier.joblib<br/>ml_metrics.json)]
    RAW --> SCN[Scénario<br/>ordres dérivés des plaques]
    PLANT[data/plant<br/>machines, opérateurs] --> SCN
    MODEL -->|défauts prédits| Q[Passerelle qualité<br/>durée contrôle et retouche]
    SCN --> Q --> SOLVE[Ordonnancement<br/>CP-SAT ou heuristique]
    SOLVE --> VAL[Validateur indépendant]
    VAL --> API[API FastAPI /api/v1]
    CORPUS[corpus + docs] --> LLM[(Mini-LLM + tokenizer BPE)]
    CORPUS --> RAG[Recherche TF-IDF]
    RAG --> LLM --> API
    API --> UI[Frontend React + TypeScript]
    UI -->|aléa| REPLAN[Replanification<br/>gel des opérations commencées]
    REPLAN --> VAL
    API --> AUDIT[(logs/audit.jsonl)]
```

## Parcours d'une requête

1. **Prédiction** : l'interface envoie une plaque (ou des identifiants) à `POST /api/v1/ml/predict`. L'API valide l'entrée, le pipeline complet (mise à l'échelle + classifieur) calcule les probabilités, l'abstention est décidée si la confiance est sous le seuil, l'action corrective est associée.
2. **Planification** : `POST /api/v1/schedule/solve`. Le scénario (ordres dérivés des plaques réelles + opération de retouche dont la durée vient des défauts prédits) est résolu par CP-SAT, avec repli sur l'heuristique. Le planning est contrôlé par le validateur indépendant avant d'être renvoyé.
3. **Aléa** : `POST /api/v1/replan/propose` calcule une proposition (opérations commencées gelées), l'explique et la valide ; seule `POST /api/v1/replan/{id}/approve` l'applique, et uniquement si la validation est `PASS`.
4. **Assistant** : `POST /api/v1/assistant/ask` retrouve les passages pertinents (TF-IDF), les donne au mini-LLM, renvoie la réponse, ses sources et son taux d'appui sur les sources.

## Décisions techniques et alternatives écartées

| Choix | Pourquoi | Alternative écartée |
| --- | --- | --- |
| scikit-learn (régression logistique, forêt, gradient boosting) | Données tabulaires de 1941 lignes : les modèles classiques sont adaptés, rapides et explicables | Réseau de neurones profond : peu de données, gain improbable, moins explicable |
| F1 macro + exactitude équilibrée | Classes déséquilibrées | Exactitude seule : favorise les classes fréquentes |
| Abstention par seuil hors-pli | Éviter de décider quand le modèle doute, sans toucher au jeu de test | Seuil réglé sur le test : évaluation faussée |
| OR-Tools CP-SAT + heuristique | CP-SAT exprime toutes les contraintes ; l'heuristique donne un secours et une référence | MILP : modélisation plus lourde des réglages dépendants de la séquence |
| Validateur indépendant | Ne pas croire le statut du solveur | Confiance dans le solveur seul |
| Mini-LLM PyTorch maison + RAG | Exigence d'un LLM créé par l'équipe ; le RAG compense la petite taille | API d'un grand modèle : interdit par l'exigence ; Ollama : modèle non créé par l'équipe |
| FastAPI + React/TypeScript | API typée et testable ; interface réelle | Streamlit : insuffisant pour l'exigence de frontend |

## Données et durées : ce qui est réel, ce qui est un paramètre

- **Réel** : les 1941 plaques, leurs 27 mesures et leur type de défaut (Kaggle / UCI).
- **Dérivé par règle déterministe** : regroupement des plaques en ordres, famille (épaisseur), durées (quantité × surface), priorités et échéances.
- **Paramètres d'atelier** : machines, opérateurs, horaires, temps de réglage, durée de retouche par type de défaut.

## Limites

Voir le README. Les résultats chiffrés (F1, perplexité, indicateurs de planning) sont lus dans `models/*.json` et affichés par l'application ; ils ne sont jamais écrits à la main.
