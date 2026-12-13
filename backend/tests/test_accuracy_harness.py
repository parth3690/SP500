"""Attached harness for the accuracy review agent.

The suite stays green while the catalog matches the live code. ``--strict``
on the review module exits nonzero for the same open findings. Update
``EXPECTED_IDS`` only after a check no longer reproduces its inaccuracy.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from app.accuracy_harness import EXPECTED_IDS, review


class AccuracyHarnessTests(unittest.TestCase):
    def test_review_agent_detects_the_open_catalog(self) -> None:
        with patch("httpx.get", side_effect=AssertionError("accuracy review called the network")):
            findings = review()

        self.assertEqual(tuple(finding.id for finding in findings), EXPECTED_IDS)
        for finding in findings:
            self.assertEqual(finding.status, "inaccurate")
            self.assertIn(finding.severity, {"high", "medium"})
            self.assertGreater(len(finding.evidence), 40)
            self.assertTrue(finding.claim)

    def test_review_is_repeatable(self) -> None:
        with patch("httpx.get", side_effect=AssertionError("accuracy review called the network")):
            first = review()
            second = review()
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
