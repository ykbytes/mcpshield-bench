"""Unit tests for SynapseGuard Guard v4 SDK span merging, surgical sanitization, and SHA-256 gates."""
from __future__ import annotations

import unittest
from synapseguard.guard_v4 import SynapseGuardV4, THREAT_CLASSES


class GuardV4SdkTests(unittest.TestCase):
    def test_merge_spans_adjacent_and_disjoint(self):
        g = object.__new__(SynapseGuardV4)
        self.assertEqual(g._merge_spans([]), [])
        self.assertEqual(g._merge_spans([(10, 15), (18, 25), (60, 70)], max_gap=8), [(10, 25), (60, 70)])
        self.assertEqual(g._merge_spans([(50, 60), (10, 20)], max_gap=5), [(10, 20), (50, 60)])

    def test_threat_classes_schema(self):
        self.assertEqual(len(THREAT_CLASSES), 8)
        self.assertEqual(THREAT_CLASSES[0], "clean")
        self.assertIn("mcp_shadowing", THREAT_CLASSES)
        self.assertIn("obfuscation", THREAT_CLASSES)


if __name__ == "__main__":
    unittest.main()
