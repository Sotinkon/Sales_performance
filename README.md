# Sales Performance — facteurs de performance commerciale

Projet pédagogique d'analyse bivariée avec Python (projet 3 du parcours
*12 projets pour devenir Data Analyst*). À partir de données de ventes au
format Superstore, il mesure les liens entre produits, régions, segments,
remises et marges afin de repérer les facteurs les plus associés au profit.

Trois familles de relations sont étudiées :

| Relation | Exemple | Mesures |
|---|---|---|
| quanti-quanti | Remise ↔ taux de marge | Corrélations de Pearson et de Spearman, nuages de points |
| quali-quali | Région ↔ catégorie | Tableau croisé, V de Cramér |
| quali-quanti | Sous-catégorie ↔ profit | Comparaison des moyennes, η² (rapport de corrélation), boîtes à moustaches |

## Installation

Python 3.12 ou supérieur est recommandé.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Utilisation

Depuis le dossier du projet :

```bash
# Générer les données de démonstration et tous les résultats dans ./results
python projet3_facteurs_ventes.py --output-dir results

# Analyser le fichier Superstore de Kaggle (souvent encodé en Windows-1252)
python projet3_facteurs_ventes.py --data "Sample - Superstore.csv" --encoding cp1252 --output-dir results

# Lire un export séparé par des points-virgules
python projet3_facteurs_ventes.py --data mon_export.csv --delimiter ';' --output-dir results

# Afficher l'aide
python projet3_facteurs_ventes.py --help
```

Sans `--data`, le script génère 2 000 commandes fictives avec une graine fixe :
les mêmes données sont recréées à chaque exécution et enregistrées sous
`superstore_demo.csv` dans le dossier de sortie. Sans `--output-dir`, les
fichiers sont écrits dans le dossier courant.

## Format du CSV d'entrée

Les noms de colonnes sont ceux du [Superstore Dataset](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)
et sont sensibles à la casse. Colonnes obligatoires :

| Colonne | Contenu attendu |
|---|---|
| `Region` | Région renseignée |
| `Category` | Catégorie de produit renseignée |
| `Segment` | Segment de clientèle renseigné |
| `Sales` | Montant des ventes, strictement positif |
| `Quantity` | Quantité, strictement positive |
| `Discount` | Remise entre 0 et 1 (0,2 = 20 %) |
| `Profit` | Profit, positif ou négatif |

`Sub-Category` et `Ship Mode` sont facultatives et ajoutées à l'analyse si
elles sont présentes. Les autres colonnes du fichier Kaggle sont ignorées.
Les lignes sans région, catégorie ou segment, avec une valeur numérique
manquante ou invalide, avec des ventes ou une quantité nulles ou négatives, ou
avec une remise hors de [0, 1] sont exclues ; le terminal indique combien de
lignes ont été écartées pour chaque motif.

Le script calcule deux colonnes :

- `Margin` : taux de marge de la ligne, `Profit / Sales` ;
- `DiscountBand` : tranche de remise (0 %, ]0-10 %], ]10-20 %], ]20-30 %],
  ]30-50 %], > 50 %).

Un [modèle CSV fictif](examples/superstore_template.csv) est fourni.

## Résultats

| Fichier | Contenu |
|---|---|
| `superstore_demo.csv` | Données de démonstration, uniquement sans `--data` |
| `correlations_pearson.csv`, `correlations_spearman.csv` | Matrices de corrélation des variables quantitatives |
| `cramer_v.csv` | V de Cramér entre toutes les variables qualitatives |
| `tableau_croise_region_categorie.csv` | Effectifs et parts en ligne région × catégorie |
| `eta_carre.csv` | η² de chaque variable qualitative pour chaque variable quantitative |
| `statistiques_groupes.csv` | Ventes, profit, marge globale et remise moyenne par modalité |
| `facteurs_cles.csv` | Classement des facteurs les plus liés au profit et au taux de marge |
| `rapport_synthese.md` | Résumé : chiffres clés, principaux facteurs, marge par tranche de remise, modalités en perte |
| `correlation_matrix.png`, `cramer_v.png` | Cartes thermiques des corrélations et des V de Cramér |
| `scatter_sales_profit.png`, `scatter_discount_margin.png` | Nuages de points |
| `margin_by_category.png`, `margin_by_region.png` | Boîtes à moustaches du taux de marge |
| `profit_region_category.png` | Profit total par région et catégorie |
| `margin_by_discount_band.png` | Marge globale par tranche de remise |

## Méthodes et limites

Le classement des facteurs place sur une même échelle de 0 à 1 la valeur
absolue du ρ de Spearman (facteurs quantitatifs) et η, la racine de η²
(facteurs qualitatifs). La tranche de remise n'y figure pas, car elle répète
l'information de la remise. Les calculs sont détaillés dans le
[guide méthodologique](docs/METHODOLOGY.md).

Les données de démonstration sont fictives : leurs relations ont été
construites pour l'exercice (les remises dégradent la marge, les tables et les
machines sont plus souvent remisées) et ne décrivent aucune entreprise. Une
analyse bivariée examine les variables deux à deux : elle ne démontre pas de
causalité et peut confondre deux effets liés, par exemple une sous-catégorie
peu rentable parce qu'elle est plus souvent remisée. Les tests de
significativité font l'objet du projet 4.

## Tests

```bash
python -m unittest discover -s tests -v
```
