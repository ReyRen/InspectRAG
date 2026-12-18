"""Offline unit tests for P05 H2 bridge path permutation invariance and score_bridge / cop_plan contracts."""

from __future__ import annotations

import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

from src.inspect_v3.bridge_p05 import SHUFFLE_SEEDS, permute_paths_preserve_words

PACK = Path("/storage-md0/renyuan/InspectRAG_BM25_probe_76afa3c")


class TestP05BridgeContracts(unittest.TestCase):
    def test_edge_shuffle_preserves_exact_word_bag(self) -> None:
        paths = [
            {"mode": "moisture ingress", "changes": ["IR drop"], "observable": "insulation resistance", "mech_ids": ["m1"]},
            {"mode": "contact wear", "changes": ["R rise"], "observable": "contact resistance", "mech_ids": ["m2"]},
            {"mode": "thermal shock", "changes": ["drift"], "observable": "resistance change", "mech_ids": ["m3"]},
        ]
        for seed in SHUFFLE_SEEDS:
            perm, changed = permute_paths_preserve_words(paths, seed)
            self.assertTrue(changed)
            self.assertEqual(Counter(p["mode"] for p in paths), Counter(p["mode"] for p in perm))
            self.assertEqual(Counter(p["observable"] for p in paths), Counter(p["observable"] for p in perm))
            self.assertEqual([p["mech_ids"] for p in paths], [p["mech_ids"] for p in perm])

    def test_upstream_bridge_scorers_self_test(self) -> None:
        for rel in ("nextplan/bridge/score_bridge.py", "nextplan/bridge/cop_plan.py"):
            proc = subprocess.run([sys.executable, str(PACK / rel), "--self-test"], capture_output=True, text=True, check=True)
            self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
