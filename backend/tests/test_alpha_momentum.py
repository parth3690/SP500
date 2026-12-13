"""Synthetic horizon and zero-return checks for Alpha momentum features."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.accuracy_harness import _check_momentum_window
from app.models import Constituent
from app.services.alpha import _backtest_alpha_signal, _score_core, compute_alpha_candidates


class AlphaMomentumTests(unittest.TestCase):
    def setUp(self) -> None:
        blocked = patch("httpx.get", side_effect=AssertionError("network"))
        blocked.start()
        self.addCleanup(blocked.stop)

    @staticmethod
    def _frame(bars: int = 230) -> pd.DataFrame:
        return pd.DataFrame(100.0, index=pd.bdate_range("2022-01-03", periods=bars),
                            columns=["AAA", "SPY", "XLK"])

    @staticmethod
    def _return(close: pd.Series, end: int, sessions: int = 20) -> float:
        return (float(close.iloc[end]) / float(close.iloc[end - sessions]) - 1.0) * 100.0

    def _candidate(self, frame: pd.DataFrame) -> dict:
        constituent = Constituent(ticker="AAA", yahooTicker="AAA", companyName="Synthetic",
                                  sector="Information Technology")
        report = compute_alpha_candidates([constituent], frame, min_score=0, enrich_top=0)
        self.assertEqual(len(report["candidates"]), 1)
        return report["candidates"][0]

    def _assert_current_returns(self, frame: pd.DataFrame) -> None:
        row = self._candidate(frame)
        end = len(frame) - 1
        stock, market, sector = [self._return(frame[column], end) for column in frame.columns]
        expected = {
            "momentum20d": stock,
            "momentum63d": self._return(frame["AAA"], end, 63),
            "rsVsSpy20d": stock - market,
            "rsVsSector20d": stock - sector,
            "sectorStrength20d": sector - market,
        }
        for field, value in expected.items():
            self.assertEqual(row[field], round(value, 2), field)

    def test_current_windows_exclude_the_twenty_first_session(self) -> None:
        for column in ("AAA", "SPY", "XLK"):
            with self.subTest(column=column):
                frame = self._frame()
                frame.loc[frame.index[-22], column] = 50.0
                self._assert_current_returns(frame)

    def test_current_windows_include_the_twentieth_session(self) -> None:
        frame = self._frame()
        frame.iloc[-21] = [80.0, 90.0, 95.0]
        self._assert_current_returns(frame)

    def test_zero_sector_return_is_not_replaced_by_spy(self) -> None:
        frame = self._frame()
        frame.iloc[-1] = [110.0, 105.0, 100.0]
        self._assert_current_returns(frame)

    def test_historical_features_use_twenty_sessions_without_future_prices(self) -> None:
        frame = self._frame(310)
        for column, end in (("AAA", 150.0), ("SPY", 120.0), ("XLK", 110.0)):
            frame[column] = np.linspace(100.0, end, len(frame))
        frame.iloc[179] = [50.0, 70.0, 80.0]
        with patch("app.services.alpha._score_core", wraps=_score_core) as score:
            _backtest_alpha_signal(frame["AAA"], frame["SPY"], frame["XLK"],
                                   risk_mode="balanced", regime_override="neutral",
                                   signal_directions={"momentum": "bullish"})
        decisions = list(range(200, len(frame) - 61, 5))
        self.assertEqual(len(score.call_args_list), len(decisions))
        fields = ("momentum20", "momentum63", "rs_spy20", "rs_sector20", "sector_strength20")
        for end, call in zip(decisions, score.call_args_list):
            stock, market, sector = [self._return(frame[column], end) for column in frame.columns]
            values = (stock, self._return(frame["AAA"], end, 63), stock - market,
                      stock - sector, sector - market)
            for field, expected in zip(fields, values):
                self.assertAlmostEqual(call.kwargs[field], expected, msg=field)
        changed = frame.copy()
        changed.iloc[201:] *= 0.5
        with patch("app.services.alpha._score_core", wraps=_score_core) as future_score:
            _backtest_alpha_signal(changed["AAA"], changed["SPY"], changed["XLK"],
                                   risk_mode="balanced", regime_override="neutral",
                                   signal_directions={"momentum": "bullish"})
        for field in fields:
            self.assertEqual(future_score.call_args_list[0].kwargs[field],
                             score.call_args_list[0].kwargs[field])

    def test_accuracy_audit_no_longer_reports_the_momentum_window(self) -> None:
        self.assertIsNone(_check_momentum_window())


if __name__ == "__main__":
    unittest.main()
