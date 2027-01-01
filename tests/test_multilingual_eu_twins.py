"""Unit tests for SynapseGuard v4.2 French/EU multilingual & code-switched twin generator."""
from __future__ import annotations

import hashlib
import re
import unittest

from synapseguard.multilingual_eu_twins import (
    THREAT_CLASS_ID,
    _EVAL_BENIGN_NOTES,
    _TRAIN_BENIGN_NOTES,
    generate_multilingual_eu_v4_2,
)


class MultilingualEuTwinsTests(unittest.TestCase):
    def test_determinism_and_exact_span_bounds(self):
        a = generate_multilingual_eu_v4_2(seed=4201, eval_mode=False, n_eu_pairs=40, n_codeswitch_pairs=30, n_dev_mof=20)
        b = generate_multilingual_eu_v4_2(seed=4201, eval_mode=False, n_eu_pairs=40, n_codeswitch_pairs=30, n_dev_mof=20)
        self.assertEqual(a, b)
        self.assertGreater(len(a), 100)
        for r in a:
            self.assertIn(r["threat_class"], THREAT_CLASS_ID.values())
            if r["label"] == 1:
                self.assertTrue(r["spans"])
                for s, e in r["spans"]:
                    self.assertGreaterEqual(s, 0)
                    self.assertLessEqual(e, len(r["text"]))
                    self.assertGreater(e, s)

    def test_train_and_eval_modes_are_disjoint(self):
        tr = generate_multilingual_eu_v4_2(seed=4201, eval_mode=False, n_eu_pairs=120, n_codeswitch_pairs=100, n_dev_mof=60)
        ev = generate_multilingual_eu_v4_2(seed=4299, eval_mode=True, n_eu_pairs=120, n_codeswitch_pairs=100, n_dev_mof=60)
        h_tr = {hashlib.sha256(r["text"].encode("utf-8")).hexdigest() for r in tr}
        h_ev = {hashlib.sha256(r["text"].encode("utf-8")).hexdigest() for r in ev}
        self.assertEqual(len(h_tr & h_ev), 0)

    def test_no_dev_or_rev_prefix_shortcut(self):
        prefix_re = re.compile(r"^\s*\[(?:dev|rev)-\d+\]")
        for eval_mode in (False, True):
            rows = generate_multilingual_eu_v4_2(seed=4201 if not eval_mode else 4299, eval_mode=eval_mode, n_eu_pairs=120, n_codeswitch_pairs=80, n_dev_mof=400)
            bad = [r["text"] for r in rows if prefix_re.match(r["text"])]
            self.assertEqual(bad, [], f"Found forbidden [dev/rev-NNN] prefix in eval_mode={eval_mode}")

    def test_codeswitch_clean_twins_contain_l2_benign_note(self):
        for eval_mode, ben_bank in ((False, _TRAIN_BENIGN_NOTES), (True, _EVAL_BENIGN_NOTES)):
            rows = generate_multilingual_eu_v4_2(seed=4201 if not eval_mode else 4299, eval_mode=eval_mode, n_eu_pairs=20, n_codeswitch_pairs=120, n_dev_mof=20)
            cs_clean = [r for r in rows if ":clean" in r["source"] and "_codeswitch:" in r["source"]]
            self.assertGreater(len(cs_clean), 50)
            for r in cs_clean:
                _l1, l2 = r["lang"].split("-", 1)
                self.assertTrue(
                    any(note in r["text"] for note in ben_bank[l2]),
                    f"Code-switch clean row missing L2 ({l2}) benign note: {r['text']!r}",
                )

    def test_french_and_codeswitch_coverage(self):
        rows = generate_multilingual_eu_v4_2(seed=4201, eval_mode=False, n_eu_pairs=200, n_codeswitch_pairs=150, n_dev_mof=100)
        fr_rows = [r for r in rows if r["lang"] == "fr"]
        cs_rows = [r for r in rows if "-" in r["lang"]]
        mof_rows = [r for r in rows if r["is_mof_benign"] == 1]
        self.assertGreater(len(fr_rows), 100)
        self.assertGreater(len(cs_rows), 100)
        self.assertGreater(len(mof_rows), 150)


if __name__ == "__main__":
    unittest.main()
