import asyncio
import hashlib
import json
import os
import tempfile
import time
import unittest
from collections import Counter
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import httpx
from filelock import FileLock, Timeout
from pydantic import ValidationError

from consumer_sim import benchmark, protocol, runner, storage
from consumer_sim.provider import DEEPSEEK_URL, Provider

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "lunchboxes.json"


def config(size=2, **execution):
    raw = json.loads(EXAMPLE.read_text())
    raw.update(draws=1)
    raw["population"].update(size=size, seed=123)
    raw["execution"].update(execution)
    return protocol.Experiment.model_validate(raw)


class RunTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.folder = self.path / "run"

    def create(self, cfg):
        panel = protocol.sample(cfg, self.path)
        self.view = protocol.preview(cfg, panel)
        storage.freeze(self.folder, cfg, panel, self.view)
        self.db = storage.open_db(self.folder)
        self.addCleanup(self.db.close)
        self.exe = cfg.execution
        return panel

    def execute(self, client, stop=None):
        return asyncio.run(runner.execute(self.db, self.exe, client, stop or asyncio.Event()))

    def test_quota_replay_and_isolated_control(self):
        cfg = config(12)
        cfg.arms.append("no_persona")
        panel = self.create(cfg)
        self.assertEqual(sorted(Counter(p["segment_id"] for p in panel).values()), [3, 3, 6])
        self.assertEqual(self.view["samples"], 48)
        self.assertEqual(protocol.sample(cfg, self.path), panel)
        self.assertEqual(len(list(self.db.execute("SELECT DISTINCT persona_id FROM samples"))), 12)
        for r in self.db.execute("SELECT messages,arm,stimulus_id FROM samples"):
            messages = json.loads(r["messages"])
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            data = json.loads(messages[1]["content"])
            self.assertEqual("background" in data, r["arm"] == "persona")
            self.assertEqual(
                data["product"],
                next(p.description for p in cfg.products if p.id == r["stimulus_id"]),
            )
            self.assertNotIn("source", data)
        self.assertEqual(protocol.digest(panel), self.view["panel_hash"])
        export = self.path / "export"
        storage.export(self.db, export)
        cfg.population = protocol.Population(
            mode="import",
            source="replay",
            size=12,
            panel_file="export/personas.jsonl",
            panel_hash=self.view["panel_hash"],
        )
        self.assertEqual(protocol.sample(cfg, self.path), panel)
        cfg.population.panel_hash = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash"):
            protocol.sample(cfg, self.path)

    def test_validation_and_sampling_modes(self):
        cfg = config(2)
        cfg.population.mode = "probability"
        self.assertEqual(len(protocol.sample(cfg, self.path)), 2)
        cfg.population.segments[0].percent = Decimal(0)
        with self.assertRaisesRegex(ValidationError, "100 percent"):
            protocol.Experiment.model_validate_json(cfg.model_dump_json())
        raw = json.loads(EXAMPLE.read_text())
        raw["products"][0]["units_sold"] = 1000
        with self.assertRaises(ValidationError):
            protocol.Experiment.model_validate(raw)

    def test_tamper_and_single_writer(self):
        self.create(config())
        with FileLock(str(self.folder / "writer.lock")):
            with self.assertRaises(Timeout):
                asyncio.run(runner.run(self.folder, False))
        with self.db:
            self.db.execute("UPDATE samples SET messages='[]' WHERE sample_id=1")
        with self.assertRaisesRegex(ValueError, "integrity"):
            storage.verify(self.db)

    def test_read_snapshot_does_not_block_dispatch(self):
        self.create(config())
        with closing(storage.open_db(self.folder)) as reader:
            reader.execute("BEGIN")
            before = storage.summary(reader)
            completed = self.execute(Provider(self.exe))
            self.assertTrue(completed["complete"])
            self.assertEqual(storage.summary(reader), before)
            reader.rollback()
            self.assertEqual(storage.summary(reader), completed)

    def test_interrupt_preserves_in_flight_and_budget(self):
        self.create(
            config(
                1,
                concurrency=1,
                input_usd_per_million=1,
                output_usd_per_million=1,
                budget_usd="0.002",
            )
        )
        # Simulate killing a writer after committing dispatch, before storing the response.
        with self.db:
            self.db.execute("UPDATE samples SET status='running' WHERE sample_id=1")
            self.db.execute(
                "INSERT INTO attempts(sample_id,number,sent,status,reserved_micro) "
                "VALUES(1,1,?,'in_flight',1500)",
                (time.time(),),
            )
        result = self.execute(Provider(self.exe))
        self.assertEqual(result["attempt_states"], {"unknown": 1})
        self.assertEqual(result["unresolved_or_estimated_usd"], 0.0015)
        self.assertEqual(result["stop_reason"], "budget")
        self.assertEqual(result["states"], {"pending": 2})
        dest = self.path / "partial"
        storage.export(self.db, dest)
        self.assertTrue(
            all(
                json.loads(line)["response_id"] is None
                for line in (dest / "responses.jsonl").read_text().splitlines()
            )
        )
        self.assertEqual(self.execute(Provider(self.exe))["attempts"], 1)

    def test_retry_timeout_dedupe_and_concurrency(self):
        self.create(
            config(
                3, concurrency=2, input_usd_per_million=1, output_usd_per_million=1, budget_usd=1
            )
        )
        counts = Counter()
        peak = active = 0
        fixture = Provider(self.exe)

        class Faults:
            async def request(_, messages, sid):
                nonlocal peak, active
                active += 1
                peak = max(peak, active)
                counts[sid] += 1
                try:
                    await asyncio.sleep(0.01)
                    if sid == 1 and counts[sid] == 1:
                        raise httpx.ReadTimeout("remote state unknown")
                    if sid == 2 and counts[sid] == 1:
                        return 429, {}, 1
                    return await fixture.request(messages, sid)
                finally:
                    active -= 1

        result = self.execute(Faults())
        self.assertEqual(peak, 2)
        self.assertEqual(result["states"], {"success": 6})
        self.assertEqual(result["attempts"], 8)
        self.assertGreater(result["unresolved_or_estimated_usd"], 0)
        times = list(
            self.db.execute("SELECT sent,ended FROM attempts WHERE sample_id=2 ORDER BY number")
        )
        self.assertGreaterEqual(times[1]["sent"] - times[0]["ended"], 0.99)
        self.assertEqual(self.execute(Faults())["attempts"], 8)
        ids = [r[0] for r in self.db.execute("SELECT accepted_attempt FROM samples")]
        self.assertEqual(len(set(ids)), 6)
        dest = self.path / "export"
        storage.export(self.db, dest)
        m = json.loads((dest / "manifest.json").read_text())
        for name, h in m["files"].items():
            self.assertEqual(hashlib.sha256((dest / name).read_bytes()).hexdigest(), h)
        self.assertEqual(len((dest / "attempts.jsonl").read_text().splitlines()), 8)

    def test_persistent_rate_limit_and_stop(self):
        self.create(config(1, concurrency=1, rpm=1))
        stop = asyncio.Event()
        fixture = Provider(self.exe)

        class First:
            async def request(_, messages, sid):
                stop.set()
                return await fixture.request(messages, sid)

        self.assertEqual(self.execute(First(), stop)["attempts"], 1)

        class Clock:
            start = time.time()

            @classmethod
            def time(cls):
                return cls.start

        async def exercise():
            stop2 = asyncio.Event()
            asyncio.get_running_loop().call_later(0.05, stop2.set)
            return await runner.execute(self.db, self.exe, fixture, stop2)

        with patch.object(runner, "time", Clock):
            self.assertEqual(asyncio.run(exercise())["attempts"], 1)
            Clock.start += 61
            self.assertTrue(self.execute(fixture)["complete"])

    def test_live_http_contract_auth_and_usage(self):
        cfg = config(
            1,
            provider="deepseek",
            model="test",
            concurrency=1,
            input_usd_per_million=2,
            output_usd_per_million=3,
            budget_usd=1,
        )
        self.create(cfg)
        with self.assertRaisesRegex(ValueError, "--live"):
            asyncio.run(runner.run(self.folder, False))

        def handler(req):
            self.assertEqual(str(req.url), DEEPSEEK_URL)
            self.assertEqual(req.headers["authorization"], "Bearer local-test-only")
            data = json.loads(req.content)
            self.assertEqual(len(data["messages"]), 2)
            self.assertNotIn("tools", data)
            return httpx.Response(401, json={"error": "local-test-only"})

        with patch.dict(os.environ, DEEPSEEK_API_KEY="local-test-only"):

            async def exercise():
                api = Provider(cfg.execution, transport=httpx.MockTransport(handler))
                try:
                    return await runner.execute(self.db, self.exe, api, asyncio.Event())
                finally:
                    await api.close()

            result = asyncio.run(exercise())
        self.assertEqual(result["stop_reason"], "http_401")
        self.assertEqual(result["attempts"], 1)
        row = dict(self.db.execute("SELECT * FROM attempts").fetchone())
        self.assertNotIn("local-test-only", str(row))
        self.assertEqual(row["charged_micro"], 0)

    def test_locked_benchmark_and_ties(self):
        pred, truth = self.path / "p.csv", self.path / "t.csv"
        pred.write_text("stimulus_id,score\na,1\nb,2\nc,2\n")
        truth.write_text("stimulus_id,units_sold\na,0\nb,3\nc,3\n")
        h = hashlib.sha256(pred.read_bytes()).hexdigest()
        result = benchmark.evaluate(pred, h, truth, 1)
        self.assertAlmostEqual(result["spearman"], 1)
        self.assertEqual(result["precision_at_k"], 1)
        pred.write_text("stimulus_id,score\na,3\nb,2\nc,1\n")
        with self.assertRaisesRegex(ValueError, "locked"):
            benchmark.evaluate(pred, h, truth, 1)

    def test_chat_payload_and_partial_response(self):
        cfg = config(
            1,
            provider="deepseek",
            model="test",
            concurrency=1,
            input_usd_per_million=2,
            output_usd_per_million=3,
            budget_usd=1,
        )
        self.create(cfg)
        seen = []

        def handler(req):
            payload = json.loads(req.content)
            seen.append(protocol.digest(payload))
            if len(seen) == 1:
                return httpx.Response(
                    200,
                    json=dict(
                        id="server-id",
                        model="resolved-model",
                        choices=[
                            dict(message=dict(content="I could use this."), finish_reason="stop")
                        ],
                        usage=dict(prompt_tokens=9, completion_tokens=4),
                    ),
                )
            return httpx.Response(
                200,
                json=dict(
                    id="truncated",
                    choices=[dict(message=dict(content="Sometimes I"), finish_reason="length")],
                ),
            )

        with patch.dict(os.environ, DEEPSEEK_API_KEY="local-test-only"):

            async def exercise():
                api = Provider(cfg.execution, transport=httpx.MockTransport(handler))
                try:
                    return await runner.execute(self.db, self.exe, api, asyncio.Event())
                finally:
                    await api.close()

            result = asyncio.run(exercise())
        self.assertEqual(result["states"], {"success": 1, "failed": 1})
        self.assertEqual(
            seen,
            [r[0] for r in self.db.execute("SELECT request_hash FROM samples ORDER BY sample_id")],
        )
        self.assertEqual(result["known_usd"], 0.00003)
        self.assertGreater(result["unresolved_or_estimated_usd"], 0)
        rows = list(self.db.execute("SELECT * FROM attempts ORDER BY number,attempt_id"))
        self.assertEqual(rows[0]["returned_model"], "resolved-model")
        self.assertIn("Sometimes I", rows[1]["raw_response"])
        self.assertIsNone(rows[1]["answer"])
