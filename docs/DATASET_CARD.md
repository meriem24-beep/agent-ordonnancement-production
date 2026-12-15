# Fiche du dataset — Steel Plates Faults

| Rubrique | Réponse |
| --- | --- |
| Nom | Steel Plates Faults (Kaggle : « Faulty Steel Plates ») |
| Source Kaggle | https://www.kaggle.com/datasets/uciml/faulty-steel-plates |
| Source d'origine | https://archive.ics.uci.edu/dataset/198/steel+plates+faults (DOI 10.24432/C5J88N) |
| Producteur | Semeion, Research Center of Sciences of Communication, Rome — M. Buscema, S. Terzi, W. Tastle (don 2010) |
| Nature | Données **réelles** : mesures extraites d'images de plaques d'acier inspectées |
| Volume | 1941 plaques, 27 variables, 7 types de défaut |
| Format | Tableau (CSV) ; valeurs numériques, aucune valeur manquante |
| Licence | Creative Commons Attribution 4.0 International (usage libre avec citation) |
| Données personnelles | Aucune |
| Emplacement des données complètes | `data/raw/faults.csv` (hors Git, téléchargé par `scripts/download_data.py`) ; empreinte SHA-256 dans `data/raw/SOURCE.json` |

## Variables

27 variables : `X_Minimum`, `X_Maximum`, `Y_Minimum`, `Y_Maximum`, `Pixels_Areas`, `X_Perimeter`, `Y_Perimeter`, `Sum_of_Luminosity`, `Minimum_of_Luminosity`, `Maximum_of_Luminosity`, `Length_of_Conveyer`, `TypeOfSteel_A300`, `TypeOfSteel_A400`, `Steel_Plate_Thickness`, `Edges_Index`, `Empty_Index`, `Square_Index`, `Outside_X_Index`, `Edges_X_Index`, `Edges_Y_Index`, `Outside_Global_Index`, `LogOfAreas`, `Log_X_Index`, `Log_Y_Index`, `Orientation_Index`, `Luminosity_Index`, `SigmoidOfAreas`.

Cible : `Pastry`, `Z_Scratch`, `K_Scatch`, `Stains`, `Dirtiness`, `Bumps`, `Other_Faults`.

## Qualité

Les contrôles (valeurs manquantes, doublons, variables constantes, lignes sans ou avec plusieurs défauts, déséquilibre des classes) sont calculés sur le fichier téléchargé par `atelier.ml.dataset.quality_report` et affichés dans la page « Données réelles ». Aucune valeur n'est modifiée ni imputée.

## Particularité à connaître

Chaque plaque du fichier présente **un** défaut : le dataset sert à **classer le type de défaut**, pas à prédire « défaut ou non ».

## Utilisation dans le projet

1. **Classifieur** : apprentissage et test sur les plaques (séparation stratifiée 80/20, graine 42).
2. **Scénario d'atelier** : chaque ordre regroupe des plaques réelles, échantillonnées régulièrement dans le fichier. La famille de produit dépend du rang centile de l'épaisseur moyenne, la durée de chaque opération de la quantité et de la surface (`Pixels_Areas`) des plaques. Aucun tirage aléatoire : le même fichier donne le même scénario.
3. **Retouche** : le type de défaut prédit détermine l'action corrective et sa durée (ponçage, nettoyage, planage…). Ces durées sont des paramètres d'atelier documentés dans `atelier/scheduling/quality.py`.

## Alternative de repli

Si Kaggle est inaccessible, le même jeu est téléchargé depuis UCI (`https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip`). Si les deux sont inaccessibles, placer manuellement `faults.csv` dans `data/raw/`. Il n'existe volontairement aucun jeu de substitution généré.

## Citation

Buscema, M., Terzi, S., & Tastle, W. (2010). Steel Plates Faults [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5J88N
