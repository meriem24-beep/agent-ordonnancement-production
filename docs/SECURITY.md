# Sécurité et garde-fous

| Risque | Parade | Où |
| --- | --- | --- |
| Accès non autorisé à l'API | Clé `X-API-Key` (variable `ATELIER_API_KEYS`), comparée avec `secrets.compare_digest`, jamais renvoyée ni journalisée ; 401 avec code stable `NON_AUTHENTIFIE` | `atelier/api/security.py` |
| Replanification automatique risquée | Une proposition n'est appliquée qu'après validation explicite ET si le validateur indépendant renvoie `PASS` ; elle peut être rejetée | `atelier/api/app.py` |
| Planning invalide | Validation indépendante de chaque planning (calendriers, compétences, précédences, conflits, réglages, gel) | `atelier/scheduling/validator.py` |
| Entrées invalides | Schémas Pydantic, bornes de taille, erreurs au format unique `{error:{code,message}}` ; messages d'erreur du modèle neutres | `atelier/api/app.py` |
| Lecture de fichiers arbitraires | Documents servis par liste blanche | `docs_get` |
| Fuite de données dans les journaux | Journal d'audit : actions, tailles et statuts uniquement (ni valeurs saisies, ni texte des questions, ni clés) | `audit()` |
| Hallucination de l'assistant | Réponse ancrée sur des sources citées, refus sans source, indicateur d'appui | `atelier/llm/assistant.py` |
| Chargement d'un modèle piégé (joblib/pickle exécutent du code) | On ne charge que les fichiers produits localement par l'entraînement ; le mini-LLM est chargé avec `weights_only=True` | `atelier/ml/predict.py`, `atelier/llm/assistant.py` |
| Secrets dans le dépôt | `.env` ignoré par Git, `.env.example` fourni | `.gitignore` |
| Données et licences | Dataset réel CC BY 4.0, aucune donnée personnelle, source et empreinte consignées | `docs/DATASET_CARD.md` |

Journal d'audit : `logs/audit.jsonl`, consultable dans le tableau de bord.
