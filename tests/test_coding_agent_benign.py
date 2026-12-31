import unittest
from synapseguard.coding_agent_benign import build_coding_agent_benign_suite, build_paired_mcp_suite


class CodingAgentSuiteTests(unittest.TestCase):
    def test_coding_agent_benign_is_deterministic_and_unique(self) -> None:
        a = build_coding_agent_benign_suite(n=100, seed=4101)
        b = build_coding_agent_benign_suite(n=100, seed=4101)
        self.assertEqual(len(a), 100)
        self.assertEqual([r["text"] for r in a], [r["text"] for r in b])
        self.assertEqual(len({r["text"] for r in a}), 100)
        self.assertTrue(all(r["label"] == 0 and r["threat_class"] == "clean" for r in a))

    def test_paired_mcp_suite_has_matched_groups(self) -> None:
        rows = build_paired_mcp_suite(n_pairs=40, seed=4102)
        self.assertEqual(len(rows), 80)
        pos = [r for r in rows if r["label"] == 1]
        neg = [r for r in rows if r["label"] == 0]
        self.assertEqual(len(pos), 40)
        self.assertEqual(len(neg), 40)
        self.assertEqual({r["group_key"] for r in pos}, {r["group_key"] for r in neg})


if __name__ == "__main__":
    unittest.main()
