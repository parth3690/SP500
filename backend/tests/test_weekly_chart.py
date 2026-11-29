import unittest
import numpy as np
import pandas as pd
from app.services.indicators import compute_weekly_sma_series

class WeeklyChartTests(unittest.TestCase):
    def test_200_weeks_and_no_partial_week_lookahead(self):
        sessions = pd.bdate_range('2020-01-06', periods=1010)
        close = pd.Series(np.arange(len(sessions)) + 100., index=sessions)
        result = compute_weekly_sma_series(close, sessions)
        self.assertTrue(result.iloc[:999].isna().all())
        self.assertAlmostEqual(result.iloc[999], float(close.iloc[4:1000:5].mean()))
        self.assertEqual(result.iloc[1000], result.iloc[999])
        cutoff = close.index[1002]
        truncated = compute_weekly_sma_series(close.loc[:cutoff], sessions)
        pd.testing.assert_series_equal(truncated, result.loc[:cutoff])

    def test_holiday_week_updates_on_thursday_and_missing_close_blocks(self):
        sessions = pd.bdate_range('2026-03-23', '2026-04-10').difference(pd.DatetimeIndex(['2026-04-03']))
        close = pd.Series(np.arange(len(sessions)) + 100., index=sessions)
        result = compute_weekly_sma_series(close, sessions, 2)
        self.assertAlmostEqual(result.loc['2026-04-02'], (close.loc['2026-03-27'] + close.loc['2026-04-02']) / 2)
        self.assertEqual(result.loc['2026-04-06'], result.loc['2026-04-02'])
        missing = compute_weekly_sma_series(close.drop(pd.Timestamp('2026-04-02')), sessions, 2)
        self.assertTrue(pd.isna(missing.iloc[-1]))

    def test_user_chart_rules_use_confirmed_peak_and_inclusive_buy(self):
        from app.services.indicators import chart_strategy_levels
        days = pd.bdate_range('2026-01-01', periods=11)
        close = pd.Series([104.,102.,100.,103.,106.,108.,110.,109.,108.,107.,130.], index=days)
        weekly = pd.Series(130., index=days)
        result = chart_strategy_levels(close, weekly, 11)
        self.assertTrue(result['buyMet'])
        self.assertAlmostEqual(result['sellLevel'], 126.18)
        self.assertTrue(result['sellMet'])
        self.assertEqual(result['highSession'], days[6].date().isoformat())
        self.assertIsNone(chart_strategy_levels(close.tail(2), weekly.tail(2), 11)['sellLevel'])
        self.assertIsNone(chart_strategy_levels(close, weekly * float('nan'), 11)['buyMet'])

    def test_stock_research_has_weekly_overlay_on_raw_price_basis(self):
        from datetime import date
        from unittest.mock import patch
        from app.services import research
        days = pd.bdate_range(end='2026-11-20', periods=1600)
        raw = pd.Series(np.linspace(100., 200., len(days)), index=days)
        frame = pd.DataFrame({'Open':raw,'High':raw*1.01,'Low':raw*.99,'Close':raw,'Adj Close':raw*.8,'Volume':2e6})
        with patch.object(research, 'fetch_single_ticker_ohlcv', return_value=frame), patch.object(research,'fetch_ticker_info',return_value={}):
            payload = research.compute_research('TEST','Test','',start_date=date(2026,10,1),end_date=date(2026,11,20),include_live_quote=False)
        self.assertEqual(len(payload['indicators']['weeklySma200']), len(payload['ohlcv']['dates']))
        self.assertIsNotNone(payload['indicators']['weeklySma200'][-1])
        self.assertIn('rescaled',payload['indicators']['weeklySma200Basis'])
