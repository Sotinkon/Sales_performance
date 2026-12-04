"""Identify the factors linked to sales performance with bivariate analysis.

Without ``--data``, the script creates a reproducible synthetic dataset that
follows the Superstore column names. With ``--data``, it analyses a CSV export
using those same column names.
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402


sns.set_theme(style="whitegrid")

REQUIRED_COLUMNS = [
    "Region",
    "Category",
    "Segment",
    "Sales",
    "Quantity",
    "Discount",
    "Profit",
]
OPTIONAL_CATEGORICAL = ["Sub-Category", "Ship Mode"]
NUMERIC_COLUMNS = ["Sales", "Quantity", "Discount", "Profit"]
QUANTITATIVE = ["Sales", "Quantity", "Discount", "Profit", "Margin"]
TARGETS = ["Profit", "Margin"]
DISCOUNT_BINS = [-0.001, 0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
DISCOUNT_LABELS = ["0 %", "]0-10 %]", "]10-20 %]", "]20-30 %]", "]30-50 %]", "> 50 %"]

SUB_CATEGORIES = {
    "Furniture": {"Chairs": 0.16, "Tables": 0.04, "Bookcases": 0.10, "Furnishings": 0.24},
    "Office Supplies": {"Binders": 0.30, "Paper": 0.40, "Storage": 0.18, "Art": 0.30},
    "Technology": {"Phones": 0.22, "Machines": 0.12, "Accessories": 0.30, "Copiers": 0.36},
}
BASE_PRICE = {
    "Chairs": 180, "Tables": 320, "Bookcases": 250, "Furnishings": 45,
    "Binders": 18, "Paper": 15, "Storage": 90, "Art": 12,
    "Phones": 220, "Machines": 600, "Accessories": 70, "Copiers": 1200,
}


def parse_delimiter(value):
    """Validate a one-character CSV delimiter for argparse."""
    if len(value) != 1:
        raise argparse.ArgumentTypeError("le séparateur doit être un seul caractère")
    return value


def parse_args(argv=None):
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description="Analyse bivariée des facteurs de performance commerciale."
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="chemin du fichier CSV à analyser (sinon : données de démonstration)",
    )
    parser.add_argument(
        "--delimiter",
        type=parse_delimiter,
        default=",",
        help="séparateur du CSV d'entrée (défaut : virgule)",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8-sig",
        help="encodage du CSV d'entrée (défaut : utf-8-sig)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="dossier de destination des résultats (défaut : dossier courant)",
    )
    return parser.parse_args(argv)


def add_derived_columns(data):
    """Return a copy with the margin rate and the discount band."""
    data = data.copy()
    data["Margin"] = data["Profit"] / data["Sales"]
    data["DiscountBand"] = pd.cut(
        data["Discount"], bins=DISCOUNT_BINS, labels=DISCOUNT_LABELS
    )
    return data


def load_sales_data(path, delimiter=",", encoding="utf-8-sig"):
    """Load and validate a CSV, reporting how many unusable rows were removed."""
    try:
        data = pd.read_csv(path, sep=delimiter, encoding=encoding)
    except FileNotFoundError as error:
        raise ValueError(f"Fichier introuvable : {path}") from error
    except (
        OSError,
        UnicodeDecodeError,
        LookupError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as error:
        raise ValueError(f"Impossible de lire le fichier {path} : {error}") from error

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes dans {path} : {', '.join(missing_columns)}. "
            f"Colonnes obligatoires : {', '.join(REQUIRED_COLUMNS)}"
        )

    data = data.copy()
    categorical = [
        column
        for column in ["Region", "Category", "Segment", *OPTIONAL_CATEGORICAL]
        if column in data.columns
    ]
    for column in categorical:
        data[column] = data[column].astype("string").str.strip().replace("", pd.NA)
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    missing_label = data[["Region", "Category", "Segment"]].isna().any(axis=1)
    invalid_numeric = ~np.isfinite(data[NUMERIC_COLUMNS]).all(axis=1)
    invalid_numeric &= ~missing_label
    out_of_range = (
        data["Sales"].le(0)
        | data["Quantity"].le(0)
        | ~data["Discount"].between(0, 1)
    )
    out_of_range &= ~(missing_label | invalid_numeric)
    valid_rows = ~(missing_label | invalid_numeric | out_of_range)
    discarded = int((~valid_rows).sum())
    data = data.loc[valid_rows].reset_index(drop=True)

    if discarded:
        print(
            f"{discarded} ligne(s) écartée(s) : "
            f"région/catégorie/segment manquant(s) : {int(missing_label.sum())}, "
            f"valeur numérique invalide/non finie : {int(invalid_numeric.sum())}, "
            "ventes ou quantité <= 0, ou remise hors [0, 1] : "
            f"{int(out_of_range.sum())}."
        )
    if data.empty:
        raise ValueError("Aucune ligne exploitable dans le fichier.")
    return add_derived_columns(data)


def generate_demo_data(n_orders=2000):
    """Create the reproducible synthetic Superstore-like dataset."""
    rng = np.random.default_rng(42)
    regions = ["West", "East", "Central", "South"]
    region = rng.choice(regions, size=n_orders, p=[0.32, 0.29, 0.23, 0.16])
    category = rng.choice(
        list(SUB_CATEGORIES), size=n_orders, p=[0.21, 0.60, 0.19]
    )
    sub_category = np.array(
        [rng.choice(list(SUB_CATEGORIES[name])) for name in category]
    )
    segment = rng.choice(
        ["Consumer", "Corporate", "Home Office"], size=n_orders, p=[0.52, 0.30, 0.18]
    )
    ship_mode = rng.choice(
        ["Standard Class", "Second Class", "First Class", "Same Day"],
        size=n_orders,
        p=[0.60, 0.19, 0.16, 0.05],
    )

    quantity = rng.integers(1, 15, size=n_orders)
    unit_price = np.array([BASE_PRICE[name] for name in sub_category])
    unit_price = unit_price * rng.lognormal(mean=0.0, sigma=0.35, size=n_orders)

    # Some regions and sub-categories discount more often and more deeply.
    discount_rate = (
        np.select([region == "Central", region == "South"], [0.35, 0.25], 0.15)
        + np.isin(sub_category, ["Tables", "Binders", "Machines"]) * 0.25
    )
    has_discount = rng.random(n_orders) < discount_rate
    discount = np.where(
        has_discount,
        rng.choice([0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8], size=n_orders,
                   p=[0.15, 0.35, 0.15, 0.12, 0.08, 0.10, 0.05]),
        0.0,
    )

    sales = np.round(quantity * unit_price * (1 - discount), 2)
    base_margin = np.array(
        [SUB_CATEGORIES[cat][sub] for cat, sub in zip(category, sub_category)]
    )
    margin = base_margin - 0.9 * discount + rng.normal(0, 0.06, size=n_orders)
    profit = np.round(sales * margin, 2)

    return pd.DataFrame(
        {
            "Order ID": [f"DEMO-{index:05d}" for index in range(1, n_orders + 1)],
            "Ship Mode": ship_mode,
            "Segment": segment,
            "Region": region,
            "Category": category,
            "Sub-Category": sub_category,
            "Sales": sales,
            "Quantity": quantity,
            "Discount": discount,
            "Profit": profit,
        }
    )


def cramers_v(first, second):
    """Return Cramér's V between two categorical series (NaN if undefined)."""
    table = pd.crosstab(first, second).to_numpy(dtype=float)
    total = table.sum()
    smallest_side = min(table.shape) - 1
    if total == 0 or smallest_side < 1:
        return float("nan")
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / total
    chi_square = ((table - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi_square / (total * smallest_side)))


def eta_squared(groups, values):
    """Return the correlation ratio η²: share of variance explained by groups."""
    frame = pd.DataFrame({"group": groups, "value": values}).dropna()
    total_variance = ((frame["value"] - frame["value"].mean()) ** 2).sum()
    if frame.empty or total_variance == 0:
        return float("nan")
    group_stats = frame.groupby("group", observed=True)["value"].agg(["count", "mean"])
    between = (
        group_stats["count"] * (group_stats["mean"] - frame["value"].mean()) ** 2
    ).sum()
    return float(between / total_variance)


def categorical_columns(data):
    """Return the categorical columns available for the analysis."""
    columns = ["Region", "Category", "Segment", *OPTIONAL_CATEGORICAL, "DiscountBand"]
    return [column for column in columns if column in data.columns]


def cramers_v_matrix(data, columns):
    """Return the symmetric Cramér's V matrix for categorical columns."""
    matrix = pd.DataFrame(1.0, index=columns, columns=columns)
    for first, second in combinations(columns, 2):
        value = cramers_v(data[first], data[second])
        matrix.loc[first, second] = matrix.loc[second, first] = value
    matrix.index.name = "Variable"
    return matrix


def eta_squared_table(data, columns):
    """Return η² for every categorical × quantitative pair."""
    table = pd.DataFrame(
        {
            target: [eta_squared(data[column], data[target]) for column in columns]
            for target in QUANTITATIVE
        },
        index=columns,
    )
    table.index.name = "Variable"
    return table


def group_statistics(data, columns):
    """Return sales indicators for every modality of each categorical column."""
    frames = []
    for column in columns:
        grouped = data.groupby(column, observed=True)
        stats = pd.DataFrame(
            {
                "Lignes": grouped.size(),
                "VentesTotales": grouped["Sales"].sum(),
                "ProfitTotal": grouped["Profit"].sum(),
                "RemiseMoyenne": grouped["Discount"].mean(),
                "ProfitMedian": grouped["Profit"].median(),
            }
        )
        stats["MargeGlobale"] = stats["ProfitTotal"] / stats["VentesTotales"]
        stats.index = stats.index.astype(str)
        stats.index.name = "Modalite"
        stats.insert(0, "Variable", column)
        frames.append(stats.reset_index())
    return pd.concat(frames, ignore_index=True)


def key_factors(spearman, eta_table):
    """Rank every factor by the strength of its association with each target.

    Quantitative factors use |Spearman ρ| and categorical factors use η (the
    square root of η²), so both measures range from 0 to 1. DiscountBand is
    left out because it is derived from Discount and would repeat it.
    """
    rows = []
    for target in TARGETS:
        for factor in spearman.index:
            if factor in TARGETS:
                continue
            rows.append(
                (target, factor, "quantitative", "|rho de Spearman|",
                 abs(spearman.loc[factor, target]))
            )
        for factor in eta_table.index.drop("DiscountBand", errors="ignore"):
            rows.append(
                (target, factor, "qualitative", "eta",
                 np.sqrt(eta_table.loc[factor, target]))
            )
    factors = pd.DataFrame(
        rows, columns=["Cible", "Facteur", "Type", "Mesure", "Intensite"]
    )
    factors = factors.sort_values(
        ["Cible", "Intensite"], ascending=[True, False], kind="stable"
    )
    factors.insert(2, "Rang", factors.groupby("Cible").cumcount() + 1)
    return factors.reset_index(drop=True)


def save_figure(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_visualizations(data, pearson, cramer, output_dir):
    """Write the analysis charts into the selected output directory."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(pearson, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
    plt.title("Corrélations de Pearson (quanti-quanti)")
    save_figure(output_dir / "correlation_matrix.png")

    plt.figure(figsize=(8, 6))
    sns.heatmap(cramer, annot=True, cmap="Blues", fmt=".2f", vmin=0, vmax=1)
    plt.title("V de Cramér (quali-quali)")
    save_figure(output_dir / "cramer_v.png")

    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=data, x="Sales", y="Profit", hue="Category", alpha=0.5, s=20)
    plt.axhline(0, color="grey", linewidth=1)
    plt.xscale("log")
    plt.title("Ventes et profit par commande")
    plt.xlabel("Ventes (échelle logarithmique)")
    save_figure(output_dir / "scatter_sales_profit.png")

    plt.figure(figsize=(10, 6))
    sns.stripplot(data=data, x="Discount", y="Margin", alpha=0.35, size=3,
                  native_scale=True, color="#4c72b0")
    plt.axhline(0, color="grey", linewidth=1)
    plt.title("Remise et taux de marge")
    plt.xlabel("Remise")
    plt.ylabel("Taux de marge (profit / ventes)")
    save_figure(output_dir / "scatter_discount_margin.png")

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=data, x="Category", y="Margin", color="#8db7d5")
    plt.axhline(0, color="grey", linewidth=1)
    plt.title("Taux de marge par catégorie")
    plt.xlabel("Catégorie")
    plt.ylabel("Taux de marge")
    save_figure(output_dir / "margin_by_category.png")

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=data, x="Region", y="Margin", color="#9dc9a3")
    plt.axhline(0, color="grey", linewidth=1)
    plt.title("Taux de marge par région")
    plt.xlabel("Région")
    plt.ylabel("Taux de marge")
    save_figure(output_dir / "margin_by_region.png")

    profit_matrix = data.pivot_table(
        index="Region", columns="Category", values="Profit", aggfunc="sum"
    )
    plt.figure(figsize=(9, 5))
    sns.heatmap(profit_matrix, annot=True, fmt=",.0f", cmap="RdYlGn", center=0)
    plt.title("Profit total par région et catégorie")
    save_figure(output_dir / "profit_region_category.png")

    band = data.groupby("DiscountBand", observed=True)[["Profit", "Sales"]].sum()
    band_margin = band["Profit"] / band["Sales"]
    plt.figure(figsize=(9, 5))
    colors = ["#c44e52" if value < 0 else "#55a868" for value in band_margin]
    plt.bar(band_margin.index.astype(str), band_margin.values, color=colors)
    plt.axhline(0, color="grey", linewidth=1)
    plt.title("Marge globale par tranche de remise")
    plt.xlabel("Tranche de remise")
    plt.ylabel("Profit total / ventes totales")
    save_figure(output_dir / "margin_by_discount_band.png")


def format_percent(value):
    return f"{100 * value:.1f} %"


def write_summary_report(data, factors, group_stats, output_dir):
    """Write an aggregate Markdown report of the main findings."""
    total_sales = data["Sales"].sum()
    total_profit = data["Profit"].sum()
    margin_factors = factors[factors["Cible"] == "Margin"].head(3)
    detail_column = "Sub-Category" if "Sub-Category" in data.columns else "Category"
    detail = group_stats[group_stats["Variable"] == detail_column]
    losses = detail[detail["ProfitTotal"] < 0].sort_values("ProfitTotal")
    bands = group_stats[group_stats["Variable"] == "DiscountBand"]

    report = [
        "# Résumé de l'analyse des facteurs de performance commerciale",
        "",
        "## Périmètre",
        "",
        f"- Lignes analysées : {len(data)}",
        f"- Ventes totales : {total_sales:,.2f}",
        f"- Profit total : {total_profit:,.2f}",
        f"- Marge globale : {format_percent(total_profit / total_sales)}",
        "",
        "## Facteurs les plus liés au taux de marge",
        "",
        *[
            f"{row.Rang}. {row.Facteur} ({row.Type}, {row.Mesure} = {row.Intensite:.2f})"
            for row in margin_factors.itertuples()
        ],
        "",
        "## Marge globale par tranche de remise",
        "",
        "| Tranche | Lignes | Marge globale |",
        "|---|---:|---:|",
        *[
            f"| {row.Modalite} | {row.Lignes} | {format_percent(row.MargeGlobale)} |"
            for row in bands.itertuples()
        ],
        "",
        f"## {detail_column} en perte",
        "",
    ]
    if losses.empty:
        report.append("Aucune modalité n'a un profit total négatif.")
    else:
        report.extend(
            f"- {row.Modalite} : profit {row.ProfitTotal:,.2f}, "
            f"remise moyenne {format_percent(row.RemiseMoyenne)}"
            for row in losses.itertuples()
        )
    report.extend(
        [
            "",
            "## Limites",
            "",
            "Ces mesures décrivent des associations entre deux variables à la fois. "
            "Elles ne démontrent pas de causalité et ne tiennent pas compte des "
            "effets croisés (par exemple une catégorie plus souvent remisée). "
            "Les tests de significativité relèvent du projet 4.",
            "",
        ]
    )
    (output_dir / "rapport_synthese.md").write_text("\n".join(report), encoding="utf-8")


def run_analysis(data, output_dir):
    """Print bivariate results and write all generated files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = categorical_columns(data)

    print("--- Aperçu du jeu de données ---")
    print(data.head())

    pearson = data[QUANTITATIVE].corr(method="pearson")
    spearman = data[QUANTITATIVE].corr(method="spearman")
    for matrix in (pearson, spearman):
        matrix.index.name = "Variable"
    pearson.to_csv(output_dir / "correlations_pearson.csv")
    spearman.to_csv(output_dir / "correlations_spearman.csv")
    print("\n--- Quanti-quanti : corrélations de Spearman ---")
    print(spearman.round(2))

    cramer = cramers_v_matrix(data, columns)
    cramer.to_csv(output_dir / "cramer_v.csv")
    print("\n--- Quali-quali : V de Cramér ---")
    print(cramer.round(2))

    crosstab = pd.crosstab(data["Region"], data["Category"])
    shares = pd.crosstab(data["Region"], data["Category"], normalize="index")
    crosstab_report = pd.concat(
        {"Effectif": crosstab, "PartLigne": shares.round(4)}, axis=1
    )
    crosstab_report.to_csv(output_dir / "tableau_croise_region_categorie.csv")
    print("\n--- Tableau croisé région × catégorie (part de la ligne) ---")
    print(shares.round(3))

    eta_table = eta_squared_table(data, columns)
    eta_table.to_csv(output_dir / "eta_carre.csv")
    print("\n--- Quali-quanti : η² (part de variance expliquée) ---")
    print(eta_table.round(3))

    group_stats = group_statistics(data, columns)
    group_stats.to_csv(output_dir / "statistiques_groupes.csv", index=False)

    factors = key_factors(spearman, eta_table)
    factors.to_csv(output_dir / "facteurs_cles.csv", index=False)
    print("\n--- Facteurs les plus liés au taux de marge ---")
    print(
        factors[factors["Cible"] == "Margin"]
        .head(5)
        .round(3)
        .to_string(index=False)
    )

    save_visualizations(data, pearson, cramer, output_dir)
    write_summary_report(data, factors, group_stats, output_dir)
    print(f"\nRésultats écrits dans {output_dir.resolve()}")


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.data:
            sales_data = load_sales_data(
                args.data, delimiter=args.delimiter, encoding=args.encoding
            )
        else:
            raw = generate_demo_data()
            args.output_dir.mkdir(parents=True, exist_ok=True)
            raw.to_csv(args.output_dir / "superstore_demo.csv", index=False)
            print(
                "Jeu de données de démonstration sauvegardé dans "
                f"{args.output_dir / 'superstore_demo.csv'}"
            )
            sales_data = add_derived_columns(raw)
        run_analysis(sales_data, args.output_dir)
    except ValueError as error:
        print(f"Erreur : {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"Erreur d'accès aux fichiers : {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
