"""Synthetic event and missing-history checks for stochastic research output."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.accuracy_harness import _check_stochastic_cross
from app.services.research import strategy_stochastic


class StochasticCrossoverTests(unittest.TestCase):
    def setUp(self) -> None:
        blocked = patch("httpx.get", side_effect=AssertionError("network"))
        blocked.start()
        self.addCleanup(blocked.stop)

    @staticmethod
    def _bars(tail: list[float], base: float = 50.0, bars: int = 20) -> dict:
        values = [base] * (bars - len(tail)) + tail
        index = pd.bdate_range("2024-01-01", periods=len(values))
        return {"high": pd.Series(100.0, index=index), "low": pd.Series(0.0, index=index),
                "close": pd.Series(values, index=index, dtype=float)}

    def test_persistent_alignment_is_not_a_new_crossover(self) -> None:
        values = np.concatenate([np.linspace(80.0, 140.0, 30), np.linspace(140.0, 150.0, 10)])
        for prices, signal in ((values, "SELL"), (200.0 - values, "BUY")):
            with self.subTest(signal=signal):
                close = pd.Series(prices)
                high, low = close + 1.0, close - 1.0
                highest, lowest = high.rolling(14).max(), low.rolling(14).min()
                k = 100.0 * (close - lowest) / (highest - lowest)
                d = k.rolling(3).mean()
                self.assertEqual(np.sign(k.iloc[-1] - d.iloc[-1]),
                                 np.sign(k.iloc[-2] - d.iloc[-2]))
                result = strategy_stochastic({"high": high, "low": low, "close": close})
                self.assertEqual(result["signal"], signal)
                self.assertEqual(result["metrics"]["Crossover"], "None")
                self.assertNotIn("has crossed", result["reasoning"])

    def test_real_crosses_keep_existing_extreme_zone_signals(self) -> None:
        for tail, cross, signal, phrase in (
            ([10.0, 8.0, 12.0], "Bullish", "BUY", "has crossed above"),
            ([90.0, 92.0, 88.0], "Bearish", "SELL", "has crossed below"),
        ):
            with self.subTest(cross=cross):
                result = strategy_stochastic(self._bars(tail))
                self.assertEqual(result["signal"], signal)
                self.assertEqual(result["metrics"]["Crossover"], cross)
                self.assertIn(phrase, result["reasoning"])
                self.assertEqual(result["confidence"], 63.0)

    def test_cross_is_not_repeated_on_the_following_bar(self) -> None:
        for tail in ([10.0, 8.0, 12.0, 13.0], [90.0, 92.0, 88.0, 87.0]):
            with self.subTest(tail=tail):
                result = strategy_stochastic(self._bars(tail))
                self.assertEqual(result["metrics"]["Crossover"], "None")
                self.assertNotIn("has crossed", result["reasoning"])

    def test_equal_current_values_are_not_a_cross(self) -> None:
        for tail in ([10.0, 20.0, 15.0], [90.0, 80.0, 85.0], [50.0, 50.0, 50.0]):
            with self.subTest(tail=tail):
                result = strategy_stochastic(self._bars(tail))
                self.assertEqual(result["metrics"]["%K (14)"], result["metrics"]["%D (3)"])
                self.assertEqual(result["metrics"]["Crossover"], "None")
                self.assertNotIn("has crossed", result["reasoning"])

    def test_previous_equality_can_start_a_new_cross(self) -> None:
        for base, last, cross in ((10.0, 12.0, "Bullish"), (90.0, 88.0, "Bearish")):
            with self.subTest(cross=cross):
                result = strategy_stochastic(self._bars([last], base=base))
                self.assertEqual(result["metrics"]["Crossover"], cross)

    def test_missing_or_degenerate_readings_stay_unavailable(self) -> None:
        cases = [(f"warmup-{bars}", self._bars([], bars=bars)) for bars in (0, 13, 14, 15)]
        flat = self._bars([], base=100.0)
        flat["low"][:] = 100.0
        cases.append(("zero-range", flat))
        for field, offset in (("close", -1), ("close", -2), ("high", -1), ("low", -1)):
            missing = self._bars([10.0, 8.0, 12.0])
            missing[field].iloc[offset] = np.nan
            cases.append((f"missing-{field}-{offset}", missing))
        for name, bars in cases:
            with self.subTest(case=name):
                result = strategy_stochastic(bars)
                self.assertEqual(result["signal"], "NEUTRAL")
                self.assertEqual(result["confidence"], 0.0)
                self.assertEqual(result["metrics"]["Crossover"], "Unavailable")
                self.assertEqual(result["metrics"]["Zone"], "Unavailable")
                self.assertNotIn("has crossed", result["reasoning"])

    def test_first_complete_reading_cannot_invent_a_previous_cross(self) -> None:
        result = strategy_stochastic(self._bars([10.0, 8.0, 12.0], bars=16))
        self.assertEqual(result["metrics"]["%K (14)"], "12.0")
        self.assertEqual(result["metrics"]["%D (3)"], "10.0")
        self.assertEqual(result["signal"], "BUY")
        self.assertEqual(result["metrics"]["Crossover"], "Unavailable")
        self.assertNotIn("has crossed", result["reasoning"])

    def test_original_accuracy_check_no_longer_reports_a_false_cross(self) -> None:
        self.assertIsNone(_check_stochastic_cross())


if __name__ == "__main__":
    unittest.main()
