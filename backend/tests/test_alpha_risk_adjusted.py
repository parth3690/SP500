"""Keep the risk-adjusted signal and its history on the same composite score."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.accuracy_harness import _check_risk_adjusted_label
from app.models import Constituent
from app.services.alpha import _backtest_alpha_signal, _candidate_signals, compute_alpha_candidates


class AlphaRiskAdjustedTests(unittest.TestCase):
    def setUp(self) -> None:
        blocked = patch("httpx.get", side_effect=AssertionError("network"))
        blocked.start()
        self.addCleanup(blocked.stop)

    @staticmethod
    def _row(adjusted: float) -> dict:
        return {
            "momentumScore": 50.0, "momentum20d": 0.0, "momentum63d": 0.0,
            "relativeStrengthScore": 50.0, "rsVsSpy20d": 0.0, "rsVsSector20d": 0.0,
            "trendScore": 50.0, "trendState": "flat", "technicalScore": 50.0,
            "riskScore": 90.0, "riskAdjustedScore": adjusted, "volatility20d": 10.0,
            "betaVsSpy": 1.0, "factorScore": 50.0, "factorExposure": "balanced beta",
            "regimeScore": 50.0, "regimeFit": "neutral",
        }

    @staticmethod
    def _signal(row: dict) -> dict:
        return next(signal for signal in _candidate_signals(row)
                    if signal["id"] == "risk_adjusted")

    @staticmethod
    def _frame(bars: int) -> pd.DataFrame:
        index = pd.bdate_range("2022-01-03", periods=bars)
        return pd.DataFrame({"AAA": np.linspace(100.0, 80.0, bars),
                             "SPY": 100.0, "XLK": 100.0}, index=index)

    def test_current_state_contribution_and_detail_use_adjusted_score(self) -> None:
        cases = ((10.0, "bearish"), (45.0, "bearish"), (45.01, "neutral"),
                 (61.99, "neutral"), (62.0, "bullish"), (80.0, "bullish"))
        for adjusted, state in cases:
            with self.subTest(adjusted=adjusted):
                signal = self._signal(self._row(adjusted))
                self.assertEqual(signal["state"], state)
                self.assertEqual(signal["contribution"], round(adjusted - 50.0, 2))
                self.assertIn(f"Score {adjusted:.1f}", signal["detail"])

    def test_full_candidate_does_not_call_low_volatility_decline_bullish(self) -> None:
        constituent = Constituent(ticker="AAA", yahooTicker="AAA", companyName="Synthetic",
                                  sector="Information Technology")
        report = compute_alpha_candidates([constituent], self._frame(230),
                                          min_score=0, enrich_top=0)
        self.assertEqual(len(report["candidates"]), 1)
        row = report["candidates"][0]
        self.assertGreater(row["riskScore"], 62.0)
        self.assertGreater(row["riskAdjustedScore"], 45.0)
        self.assertLess(row["riskAdjustedScore"], 62.0)
        signal = next(item for item in row["signals"] if item["id"] == "risk_adjusted")
        self.assertEqual(signal["state"], "neutral")
        self.assertEqual(signal["contribution"], round(row["riskAdjustedScore"] - 50.0, 2))

    def test_backtest_uses_adjusted_score_at_the_same_unmodified_thresholds(self) -> None:
        frame = self._frame(310)
        for adjusted in (10.0, 45.0, 45.01, 61.99, 62.0, 80.0):
            for direction in ("bullish", "bearish"):
                with self.subTest(adjusted=adjusted, direction=direction), patch(
                    "app.services.alpha._score_core", return_value=self._row(adjusted)
                ):
                    result = _backtest_alpha_signal(
                        frame["AAA"], frame["SPY"], frame["XLK"], risk_mode="balanced",
                        regime_override="neutral", signal_directions={"risk_adjusted": direction},
                    )
                    triggered = adjusted >= 62.0 if direction == "bullish" else adjusted <= 45.0
                    if triggered:
                        self.assertEqual({row["horizonDays"]: row["sampleSize"] for row in result},
                                         {20: 3, 60: 1})
                        self.assertTrue(all(row["signal"] == "risk_adjusted" for row in result))
                    else:
                        self.assertEqual(result, [])

    def test_other_signal_families_are_unchanged(self) -> None:
        before = {signal["id"]: signal for signal in _candidate_signals(self._row(80.0))}
        after = {signal["id"]: signal for signal in _candidate_signals(self._row(10.0))}
        for signal_id in before.keys() - {"risk_adjusted"}:
            self.assertEqual(before[signal_id], after[signal_id])

    def test_original_accuracy_check_no_longer_reports_the_wrong_score(self) -> None:
        self.assertIsNone(_check_risk_adjusted_label())


if __name__ == "__main__":
    unittest.main()
