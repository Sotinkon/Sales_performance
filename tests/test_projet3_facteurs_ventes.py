import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from projet3_facteurs_ventes import (  # noqa: E402
    add_derived_columns,
    cramers_v,
    eta_squared,
    generate_demo_data,
    key_factors,
    load_sales_data,
    parse_args,
)

SCRIPT = PROJECT_ROOT / "projet3_facteurs_ventes.py"
TEMPLATE = PROJECT_ROOT / "examples" / "superstore_template.csv"
COLUMNS = ["Region", "Category", "Segment", "Sales", "Quantity", "Discount", "Profit"]
EXPECTED_OUTPUTS = {
    "correlations_pearson.csv",
    "correlations_spearman.csv",
    "cramer_v.csv",
    "eta_carre.csv",
    "statistiques_groupes.csv",
    "tableau_croise_region_categorie.csv",
    "facteurs_cles.csv",
    "rapport_synthese.md",
    "correlation_matrix.png",
    "cramer_v.png",
    "scatter_sales_profit.png",
    "scatter_discount_margin.png",
    "margin_by_category.png",
    "margin_by_region.png",
    "profit_region_category.png",
    "margin_by_discount_band.png",
}


class MeasureTests(unittest.TestCase):
    def test_cramers_v_is_one_for_perfect_association_and_zero_for_independence(self):
        first = pd.Series(["a", "a", "b", "b"] * 25)
        self.assertAlmostEqual(cramers_v(first, first.map({"a": "x", "b": "y"})), 1.0)

        independent = pd.Series(["x", "y"] * 50)
        self.assertAlmostEqual(cramers_v(first, independent), 0.0)

    def test_cramers_v_is_undefined_with_a_single_modality(self):
        self.assertTrue(np.isnan(cramers_v(pd.Series(["a"] * 4), pd.Series(list("xyxy")))))

    def test_eta_squared_matches_hand_computation(self):
        groups = ["a", "a", "b", "b"]
        values = [1.0, 3.0, 5.0, 7.0]
        # Grand mean 4; between = 2*(2-4)^2 + 2*(6-4)^2 = 16; total = 20.
        self.assertAlmostEqual(eta_squared(groups, values), 0.8)
        self.assertTrue(np.isnan(eta_squared(groups, [2.0] * 4)))

    def test_key_factors_rank_strongest_first_and_skip_derived_band(self):
        spearman = pd.DataFrame(
            [[1.0, 0.1, -0.2], [0.1, 1.0, -0.7], [-0.2, -0.7, 1.0]],
            index=["Sales", "Profit", "Discount"],
            columns=["Sales", "Profit", "Discount"],
        )
        spearman["Margin"] = [0.05, 0.6, -0.8]
        spearman.loc["Margin"] = [0.05, 0.6, -0.8, 1.0]
        eta = pd.DataFrame(
            {"Profit": [0.25, 0.9], "Margin": [0.36, 0.95]},
            index=["Category", "DiscountBand"],
        )

        factors = key_factors(spearman, eta)
        margin = factors[factors["Cible"] == "Margin"]

        self.assertEqual(list(margin["Facteur"]), ["Discount", "Category", "Sales"])
        self.assertEqual(list(margin["Rang"]), [1, 2, 3])
        self.assertAlmostEqual(margin.iloc[1]["Intensite"], 0.6)
        self.assertNotIn("DiscountBand", set(factors["Facteur"]))


class DataTests(unittest.TestCase):
    def test_demo_data_is_reproducible_and_discount_hurts_margin(self):
        first = generate_demo_data()
        pd.testing.assert_frame_equal(first, generate_demo_data())
        self.assertEqual(len(first), 2000)

        data = add_derived_columns(first)
        self.assertLess(data[["Discount", "Margin"]].corr(method="spearman").iloc[0, 1], -0.5)

    def test_loader_discards_invalid_rows_with_disjoint_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sales.csv"
            pd.DataFrame(
                [
                    [" West ", "Technology", "Consumer", "100", "2", "0", "20"],
                    ["", "Technology", "Consumer", "abc", "2", "0", "20"],
                    ["East", "Furniture", "Corporate", "abc", "2", "0", "20"],
                    ["South", "Furniture", "Corporate", "0", "2", "0", "20"],
                    ["South", "Furniture", "Corporate", "50", "1", "1.5", "5"],
                ],
                columns=COLUMNS,
            ).to_csv(path, index=False)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                loaded = load_sales_data(path)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded.loc[0, "Region"], "West")
        self.assertAlmostEqual(loaded.loc[0, "Margin"], 0.2)
        self.assertEqual(loaded.loc[0, "DiscountBand"], "0 %")
        self.assertIn(
            "4 ligne(s) écartée(s) : région/catégorie/segment manquant(s) : 1, "
            "valeur numérique invalide/non finie : 1, ventes ou quantité <= 0, "
            "ou remise hors [0, 1] : 2.",
            output.getvalue(),
        )

    def test_loader_reports_missing_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sales.csv"
            pd.DataFrame({"Region": ["West"], "Sales": [10]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Colonnes manquantes.*Category"):
                load_sales_data(path)

    def test_loader_reads_semicolon_cp1252_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sales.csv"
            path.write_bytes(
                "Region;Category;Segment;Sales;Quantity;Discount;Profit\n"
                "Île-de-France;Fournitures;Particulier;80;1;0.1;8\n".encode("cp1252")
            )
            loaded = load_sales_data(path, delimiter=";", encoding="cp1252")
        self.assertEqual(loaded.loc[0, "Region"], "Île-de-France")

    def test_delimiter_must_be_one_character(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--delimiter", ";;"])


class CommandLineTests(unittest.TestCase):
    def run_script(self, *arguments):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *arguments],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_demo_run_writes_every_output_to_requested_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_script("--output-dir", directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            produced = {path.name for path in Path(directory).iterdir()}
            report = (Path(directory) / "rapport_synthese.md").read_text(encoding="utf-8")
            factors = pd.read_csv(Path(directory) / "facteurs_cles.csv")

        self.assertEqual(produced, EXPECTED_OUTPUTS | {"superstore_demo.csv"})
        self.assertIn("1. Discount", report)
        self.assertIn("Tables", report)
        top_margin = factors[factors["Cible"] == "Margin"].iloc[0]
        self.assertEqual(top_margin["Facteur"], "Discount")

    def test_template_run_uses_input_and_skips_demo_data(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_script("--data", str(TEMPLATE), "--output-dir", directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            produced = {path.name for path in Path(directory).iterdir()}
        self.assertEqual(produced, EXPECTED_OUTPUTS)

    def test_missing_file_returns_error_code(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_script("--data", str(Path(directory) / "absent.csv"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("Fichier introuvable", result.stderr)


if __name__ == "__main__":
    unittest.main()
