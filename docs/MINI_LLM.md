# Mini-LLM du projet

Le LLM du projet est **créé et entraîné par l'équipe** : aucun poids préentraîné, aucun service externe, pas d'Ollama.

## Composants

| Composant | Fichier | Rôle |
| --- | --- | --- |
| Tokenizer BPE sur octets | `atelier/llm/tokenizer.py` | Apprend des fusions sur le corpus ; aucun texte n'est « inconnu » (base : 256 octets UTF-8) |
| Transformer causal `MiniGPT` | `atelier/llm/model.py` | Plongements de tokens et de positions, 4 blocs d'attention multi-têtes causale + MLP, poids liés |
| Corpus | `corpus/connaissances.txt`, `docs/*.md`, `data/plant/*.csv` | Faits et paires question-réponse rédigés par l'équipe |
| Entraînement | `atelier/llm/train.py` | Prédiction du token suivant, AdamW, échauffement + décroissance cosinus, validation |
| Recherche documentaire | `atelier/llm/retrieval.py` | TF-IDF (stop words français) sur les passages |
| Assistant RAG | `atelier/llm/assistant.py` | Contexte retrouvé → mini-LLM → réponse + sources + taux d'appui |

## Entraînement et évaluation

- Le texte d'entraînement mélange des paragraphes bruts et des exemples au format `Contexte / Question / Réponse`, pour apprendre à répondre **à partir du contexte fourni**.
- Une paire question-réponse sur cinq est **mise de côté** (retirée de l'entraînement et des passages) : l'évaluation finale porte sur des questions jamais vues, avec le contexte retrouvé (F1 sur les mots et taux d'appui sur les sources). Les chiffres sont écrits dans `models/minillm_report.json` et affichés par l'application.
- Perte d'entraînement et de validation, perplexité, nombre de paramètres et durée sont enregistrés.

## Garde-fous

- Sans passage pertinent, l'assistant répond « Je ne sais pas » au lieu d'inventer.
- Chaque réponse affiche ses sources et un indicateur d'appui ; en dessous de 40 %, un avertissement invite à vérifier.
- Si le modèle n'est pas entraîné, l'assistant le dit et ne renvoie que des extraits documentaires, étiquetés comme tels.

## Limites

Modèle de petite taille entraîné sur un corpus court : il n'a aucune culture générale, peut mal reformuler et se tromper ; il est utile uniquement parce qu'il est ancré sur des sources vérifiables. Une amélioration naturelle serait d'agrandir le corpus et de mesurer l'effet de la taille du contexte et du nombre de passages.
