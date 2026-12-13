"""Stress direction and cost regressions using synthetic historical edges."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from app.accuracy_harness import _check_bear_stress
from app.services.institutional_scanner import _run_simulation_validation


class InstitutionalStressTests(unittest.TestCase):
    def setUp(self) -> None:
        blocked = patch("httpx.get", side_effect=AssertionError("network"))
        blocked.start()
        self.addCleanup(blocked.stop)

    @staticmethod
    def _simulate(alpha: float, std: float = 0.01) -> dict:
        backtest = {
            "valid": True, "sampleSize": 30, "alphaAvgReturn": alpha,
            "alphaStd": std, "winRate": 40.0, "avgReturn": alpha,
        }
        return _run_simulation_validation(
            pd.Series(dtype=float), pd.Series(dtype=float), None, backtest,
            risk_mode="balanced", regime="neutral",
        )

    def test_headwinds_never_improve_a_losing_drift(self) -> None:
        for alpha in (-10.0, -4.0, -0.01):
            with self.subTest(alpha=alpha), patch(
                "app.services.institutional_scanner.np.random.RandomState"
            ) as random_state:
                random_state.return_value.normal.side_effect = (
                    lambda mean, std, size: np.full(size, mean)
                )
                result = self._simulate(alpha, std=2.0)
                means = {
                    name: call.args[0]
                    for name, call in zip(
                        result["scenarios"], random_state.return_value.normal.call_args_list
                    )
                }
                self.assertLess(means["bear"], means["base"])
                self.assertLess(means["high_vol"], means["base"])
                self.assertGreater(means["bull"], means["base"])
                self.assertLess(means["bull"], 0.0)

    def test_positive_edge_scenarios_keep_existing_drift_volatility_and_costs(self) -> None:
        with patch("app.services.institutional_scanner.np.random.RandomState") as random_state:
            random_state.return_value.normal.side_effect = (
                lambda mean, std, size: np.full(size, mean)
            )
            result = self._simulate(4.0, std=2.0)
        random_state.assert_called_once_with(42)
        expected = {"bull": (6.0, 1.8), "base": (4.0, 2.0),
                    "bear": (-2.0, 2.6), "high_vol": (2.0, 4.0)}
        calls = random_state.return_value.normal.call_args_list
        self.assertEqual(len(calls), 4)
        for (name, (mean, std)), call in zip(expected.items(), calls):
            self.assertEqual(call.args, (mean, std, 1000))
            self.assertEqual(result["scenarios"][name]["avgReturn"], mean - 0.25)

    def test_zero_edge_is_not_given_a_positive_drift(self) -> None:
        with patch("app.services.institutional_scanner.np.random.RandomState") as random_state:
            random_state.return_value.normal.side_effect = (
                lambda mean, std, size: np.full(size, mean)
            )
            result = self._simulate(0.0)
        for call in random_state.return_value.normal.call_args_list:
            self.assertEqual(call.args[0], 0.0)
        for scenario in result["scenarios"].values():
            self.assertEqual(scenario["avgReturn"], -0.25)
        self.assertFalse(result["scenarios"]["base"]["survives"])
        self.assertFalse(result["allScenariosSurvive"])

    def test_base_survival_still_requires_more_than_fifty_bps_after_costs(self) -> None:
        for alpha, survives in ((0.74, False), (0.75, False), (0.76, True)):
            with self.subTest(alpha=alpha), patch(
                "app.services.institutional_scanner.np.random.RandomState"
            ) as random_state:
                random_state.return_value.normal.side_effect = (
                    lambda mean, std, size: np.full(size, mean)
                )
                base = self._simulate(alpha)["scenarios"]["base"]
                self.assertEqual(base["avgReturn"], round(alpha - 0.25, 2))
                self.assertEqual(base["survives"], survives)

    def test_losing_edge_remains_a_loss_in_seeded_stress_results(self) -> None:
        result = self._simulate(-4.0)
        self.assertEqual(result, self._simulate(-4.0))
        expected = {"bull": -2.25, "base": -4.25, "bear": -10.25, "high_vol": -6.25}
        for name, net_return in expected.items():
            self.assertEqual(result["scenarios"][name]["avgReturn"], net_return)
        self.assertFalse(result["scenarios"]["bear"]["survives"])
        self.assertFalse(result["scenarios"]["high_vol"]["survives"])
        self.assertFalse(result["allScenariosSurvive"])

    def test_original_accuracy_check_no_longer_reports_the_sign_error(self) -> None:
        self.assertIsNone(_check_bear_stress())


if __name__ == "__main__":
    unittest.main()
