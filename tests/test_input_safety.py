"""Fictional input safety tests. No public dataset download."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

import pandas as pd

import call_list
from src import evaluate
from src.csv_safety import safe_csv_text


class InputSafetyTests(unittest.TestCase):
    def test_formula_like_id(self):
        for value in ("=1+1", "+3", "-3", "@SUM(A1)", " =1", "\ttext"):
            self.assertTrue(safe_csv_text(value).startswith("'"))
        self.assertEqual(safe_csv_text("0001"), "0001")

    def test_negative_call_count_is_rejected_before_training(self):
        with patch.object(call_list, "load", side_effect=AssertionError("unexpected training")):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                call_list.main("does-not-exist.csv", -4, "out.csv")

    def test_invalid_fraction_is_rejected_before_loading_dataset(self):
        for value in ("-0.1", "0", "1.1", "nan"):
            with patch.object(sys, "argv", ["evaluate", "--budget", value]), patch.object(evaluate, "load", side_effect=AssertionError("unexpected training")):
                with self.assertRaises(SystemExit) as exc:
                    evaluate.main()
                self.assertEqual(exc.exception.code, 2)

    def test_output_preserves_leading_zero_and_escapes_formula_id(self):
        sample = pd.read_csv(Path(__file__).resolve().parent.parent / "examples" / "synthetic_customers.csv")
        training = sample.copy()
        training["Churn"] = ["Yes" if i % 2 == 0 else "No" for i in range(len(training))]
        sample = sample.iloc[:2].copy()
        sample["customerID"] = ["0001", "=1+1"]
        with TemporaryDirectory() as folder:
            path = Path(folder)
            inp, out = path / "customers.csv", path / "calls.csv"
            sample.to_csv(inp, index=False)
            with patch.object(call_list, "load", return_value=training):
                call_list.main(str(inp), 2, str(out))
            result = pd.read_csv(out, dtype={"customerID": str})
            self.assertEqual(set(result["customerID"]), {"0001", "'=1+1"})


if __name__ == "__main__":
    unittest.main()
