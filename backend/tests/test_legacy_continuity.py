import os
import unittest
from unittest.mock import patch
import httpx
from fastapi.testclient import TestClient
from app.main import app
from app.services import move_finder

class LegacyContinuityTests(unittest.TestCase):
    def test_historical_endpoint_inventory_is_preserved(self):
        routes = {r.path for r in app.routes}
        for path in ("/api/constituents", "/api/movers", "/api/movers.csv", "/api/crossovers", "/api/weekly-ma-watch", "/api/rsi-oversold", "/api/rsi-overbought", "/api/rsi-daily-oversold", "/api/rsi-daily-overbought", "/api/research/{ticker}", "/api/move-finder", "/api/alpha-candidates", "/api/alpha-watchlist", "/api/institutional-scanner", "/api/nyse-smid-agent", "/api/agent-bot/run", "/api/multibagger/{ticker}", "/api/market-conditions/fetch", "/api/funds", "/api/funds/{cik}", "/api/funds/{cik}/refresh", "/api/funds/{cik}/import"):
            self.assertIn(path, routes)

    def test_missing_key_returns_explicit_safe_error(self):
        with patch.dict(os.environ, {"FMP_API_KEY": ""}), patch("app.main.cache_get", return_value=None), TestClient(app) as client:
            result = client.get("/api/move-finder")
        self.assertEqual(result.status_code, 422)
        self.assertIn("requires FMP_API_KEY", result.json()["detail"])

    def test_provider_entitlement_error_does_not_expose_key(self):
        request = httpx.Request("GET", "https://provider.test?apikey=synthetic-secret")
        response = httpx.Response(403, request=request)
        with patch.dict(os.environ, {"FMP_API_KEY": "synthetic-secret"}), patch.object(move_finder.httpx, "get", return_value=response):
            with self.assertRaisesRegex(ValueError, "HTTP 403") as result:
                move_finder._fetch_fmp_biggest_gainers()
        self.assertNotIn("synthetic-secret", str(result.exception))
