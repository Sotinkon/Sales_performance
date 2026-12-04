# Méthodes d'analyse

## Variables

| Type | Variables |
|---|---|
| Quantitatives | `Sales`, `Quantity`, `Discount`, `Profit`, `Margin` (= `Profit / Sales`) |
| Qualitatives | `Region`, `Category`, `Segment`, `Sub-Category` et `Ship Mode` si présentes, `DiscountBand` |

Le taux de marge d'une ligne (`Margin`) sert aux corrélations et aux boîtes à
moustaches. Pour un groupe, la **marge globale** est le profit total divisé
par les ventes totales : contrairement à la moyenne des taux, elle donne plus
de poids aux grosses commandes, comme dans un compte de résultat.

## Quanti-quanti : corrélations

- **Pearson** mesure une relation linéaire. Il est sensible aux valeurs
  extrêmes, fréquentes dans les ventes et les profits.
- **Spearman** applique Pearson aux rangs. Il mesure une relation monotone et
  résiste mieux aux valeurs extrêmes ; c'est lui qui alimente le classement
  des facteurs.

Les deux vont de -1 à 1. Un coefficient proche de 0 n'exclut pas une relation
non monotone : regarder aussi les nuages de points.

## Quali-quali : V de Cramér

À partir du tableau croisé observé O et du tableau attendu sous
l'indépendance E (produit des totaux de ligne et de colonne divisé par
l'effectif n) :

```
χ² = Σ (O - E)² / E
V  = √( χ² / (n × (min(lignes, colonnes) - 1)) )
```

V va de 0 (indépendance) à 1 (une modalité détermine l'autre). Il vaut 1 entre
`Category` et `Sub-Category`, car chaque sous-catégorie appartient à une seule
catégorie. Il n'est pas défini si l'une des variables n'a qu'une modalité.
Avec beaucoup de modalités et peu de lignes, V est biaisé vers le haut.

## Quali-quanti : η²

η² (rapport de corrélation) est la part de la variance d'une variable
quantitative expliquée par les groupes d'une variable qualitative :

```
η² = Σ nₖ (moyenneₖ - moyenne)² / Σ (valeur - moyenne)²
```

Il va de 0 (mêmes moyennes dans tous les groupes) à 1 (aucune variation à
l'intérieur des groupes). η² augmente mécaniquement avec le nombre de
modalités : comparer `Category` et `Sub-Category` avec prudence.

## Classement des facteurs

Pour chaque cible (`Profit` et `Margin`), `facteurs_cles.csv` range les
facteurs selon :

- |ρ de Spearman| pour les facteurs quantitatifs ;
- η = √η² pour les facteurs qualitatifs.

Les deux mesures vont de 0 à 1, mais elles ne sont pas strictement
équivalentes : η capte n'importe quelle différence entre groupes, ρ seulement
une tendance monotone. Le classement indique où regarder en premier ; il ne
remplace ni les graphiques ni un modèle multivarié. `DiscountBand` est exclue
du classement, car elle découpe simplement `Discount`.

## Limites

- Les relations sont examinées deux à deux : un facteur peut sembler important
  uniquement parce qu'il est lié à un autre (effet de confusion).
- Aucune p-valeur n'est calculée : sur de gros volumes, de très petites
  associations seraient « significatives » sans être utiles. Les tests
  statistiques sont l'objet du projet 4.
- Les données de démonstration ont des relations construites pour l'exercice.
