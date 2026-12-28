import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from explorationbench.scripts import score_table


class ScoreTableTests(unittest.TestCase):
    def test_latest_run_and_deepest_repair_each_appear_once(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            results = root / "logs/code/results"
            results.mkdir(parents=True)

            def save(suffix, day, score):
                path = results / f"eval_results_alien_code_demo_{suffix}.json"
                path.write_text(json.dumps({
                    "timestamp": f"2026-08-{day:02d}",
                    "snapshots": [{"test_correct": score, "test_total": 10}],
                }), encoding="utf-8")

            save("fresh", 3, 8)
            save("fresh_redone", 1, 2)
            save("only_redone", 2, 4)
            save("only_redone_redone", 2, 6)
            with patch.object(score_table, "ROOT", root):
                rows = score_table.runs("code", "")
                recent = score_table.runs("code", "2026-08-03")

        self.assertEqual([r["run"] for r in rows], ["fresh", "only"])
        self.assertEqual([r["scores"][0][1] for r in rows], [8, 6])
        self.assertEqual([r["repaired"] for r in rows], [False, True])
        self.assertEqual(recent, rows[:1])
