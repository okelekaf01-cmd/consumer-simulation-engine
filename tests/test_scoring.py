import asyncio
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from consumer_sim import protocol, runner, scoring, storage
from consumer_sim.provider import Provider

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "optional scoring dependencies missing")
class ScaleTests(unittest.TestCase):
    def test_normalization_missing_and_degenerate(self):
        groups = np.array([np.eye(5), np.eye(5)[::-1]])
        result = scoring.measure(np.eye(5)[0], groups)
        self.assertEqual(result["weights_1_to_5"], [0.5, 0, 0, 0, 0.5])
        self.assertEqual(result["mean_score"], 3)
        self.assertEqual(scoring.measure(np.zeros(5), groups)["review_reason"], "invalid_vector")
        self.assertEqual(scoring.measure(np.ones(5), groups)["review_reason"], "flat_similarity")
        self.assertEqual(
            scoring.rate("I need more information.", np.eye(5)[0], False, groups, "English")[
                "status"
            ],
            "unscorable",
        )

    def test_repeated_scoring_preserves_versions_and_raw_data(self):
        class EncoderFixture:
            identity = {"model": "test-only"}

            def __init__(self, folder):
                pass

            def encode(self, texts):
                n = len(texts)
                return np.array([np.eye(5)[i % 5] for i in range(n)]), [False] * n

        cfg = protocol.read_config(Path(__file__).resolve().parents[1] / "examples/lunchboxes.json")
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(scoring, "Encoder", EncoderFixture),
        ):
            root = Path(temp)
            panel = protocol.sample(cfg, root)
            storage.freeze(root / "run", cfg, panel, protocol.preview(cfg, panel))
            with closing(storage.open_db(root / "run")) as db:
                asyncio.run(
                    runner.execute(db, cfg.execution, Provider(cfg.execution), asyncio.Event())
                )
                original = [tuple(r) for r in db.execute("SELECT attempt_id,answer FROM attempts")]
                first = scoring.score(db, root)
                self.assertEqual(first["new_rows"], 48)
                self.assertEqual(scoring.score(db, root)["new_rows"], 0)
                anchors = json.loads(json.dumps(scoring.ANCHORS))
                anchors["groups"][0][0] = "I would never purchase it."
                path = root / "anchors.json"
                path.write_text(json.dumps(anchors))
                second = scoring.score(db, root, path)
                self.assertNotEqual(first["scorer_version"], second["scorer_version"])
                self.assertEqual(second["new_rows"], 48)
                self.assertEqual(db.execute("SELECT count(*) FROM scores").fetchone()[0], 96)
                self.assertEqual(
                    [tuple(r) for r in db.execute("SELECT attempt_id,answer FROM attempts")],
                    original,
                )
