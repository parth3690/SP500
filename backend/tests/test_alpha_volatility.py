"""Synthetic boundary checks for Alpha's labeled 20-session volatility."""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.accuracy_harness import _check_volatility_window
from app.models import Constituent
from app.services.alpha import _backtest_alpha_signal, _score_core, compute_alpha_candidates


class AlphaVolatilityTests(unittest.TestCase):
    def setUp(self) -> None:
        blocked = patch("httpx.get", side_effect=AssertionError("network"))
        blocked.start()
        self.addCleanup(blocked.stop)

    @staticmethod
    def _series(bars: int = 230) -> pd.Series:
        return pd.Series(100.0, index=pd.bdate_range("2022-01-03", periods=bars))

    @staticmethod
    def _expected(close: pd.Series, end: int) -> float:
        returns = close.pct_change().iloc[end - 19:end + 1].to_numpy()
        assert len(returns) == 20
        return float(np.std(returns, ddof=1) * math.sqrt(252.0) * 100.0)

    def _current_volatility(self, close: pd.Series) -> float:
        frame = pd.DataFrame({"AAA": close, "SPY": 100.0, "XLK": 100.0}, index=close.index)
        constituent = Constituent(ticker="AAA", yahooTicker="AAA", companyName="Synthetic",
                                  sector="Information Technology")
        report = compute_alpha_candidates([constituent], frame, min_score=0, enrich_top=0)
        self.assertEqual(len(report["candidates"]), 1)
        return report["candidates"][0]["volatility20d"]

    def test_current_volatility_excludes_the_twenty_first_return(self) -> None:
        close = self._series()
        close.iloc[-22] = 50.0
        self.assertEqual(self._current_volatility(close), 0.0)

    def test_current_volatility_includes_the_twentieth_return(self) -> None:
        close = self._series()
        close.iloc[-21] = 50.0
        expected = self._expected(close, len(close) - 1)
        self.assertGreater(expected, 0.0)
        self.assertEqual(self._current_volatility(close), round(expected, 2))

    def test_historical_volatility_uses_twenty_returns_without_future_prices(self) -> None:
        for shock_index in (179, 180):
            with self.subTest(shock_index=shock_index):
                close = self._series(310)
                close.iloc[shock_index] = 50.0
                market = self._series(310)
                with patch("app.services.alpha._score_core", wraps=_score_core) as score:
                    _backtest_alpha_signal(close, market, market, risk_mode="balanced",
                                           regime_override="neutral",
                                           signal_directions={"risk_adjusted": "bullish"})
                decisions = list(range(200, len(close) - 61, 5))
                self.assertEqual(len(score.call_args_list), len(decisions))
                for end, call in zip(decisions, score.call_args_list):
                    self.assertAlmostEqual(call.kwargs["volatility20"], self._expected(close, end))
                first_volatility = score.call_args_list[0].kwargs["volatility20"]
                changed = close.copy()
                changed.iloc[201:] *= 0.5
                with patch("app.services.alpha._score_core", wraps=_score_core) as future_score:
                    _backtest_alpha_signal(changed, market, market, risk_mode="balanced",
                                           regime_override="neutral",
                                           signal_directions={"risk_adjusted": "bullish"})
                self.assertEqual(future_score.call_args_list[0].kwargs["volatility20"], first_volatility)

    def test_accuracy_audit_no_longer_reports_the_volatility_window(self) -> None:
        self.assertIsNone(_check_volatility_window())


if __name__ == "__main__":
    unittest.main()
