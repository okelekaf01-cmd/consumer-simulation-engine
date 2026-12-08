import hashlib
import json
import sqlite3
import tempfile
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .protocol import Experiment, SYSTEM, compact, digest, request_body, tasks

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE samples (
 sample_id INTEGER PRIMARY KEY, arm TEXT, stimulus_id TEXT, persona_id TEXT, draw INTEGER,
 messages TEXT NOT NULL, request_hash TEXT NOT NULL, input_bound INTEGER NOT NULL,
 status TEXT NOT NULL DEFAULT 'pending', accepted_attempt INTEGER UNIQUE REFERENCES attempts(attempt_id),
 ready_at REAL DEFAULT 0, UNIQUE(arm, stimulus_id, persona_id, draw)
);
CREATE INDEX dispatch_queue ON samples(status,ready_at,sample_id);
CREATE TABLE attempts (
 attempt_id INTEGER PRIMARY KEY, sample_id INTEGER NOT NULL REFERENCES samples, number INTEGER NOT NULL,
 sent REAL NOT NULL, ended REAL, status TEXT NOT NULL, error TEXT, reserved_micro INTEGER NOT NULL,
 charged_micro INTEGER, input_tokens INTEGER, output_tokens INTEGER, provider_request_id TEXT,
 returned_model TEXT, raw_response TEXT, answer TEXT, UNIQUE(sample_id, number)
);
CREATE INDEX attempts_by_time ON attempts(sent);
CREATE TABLE scores (
 response_id INTEGER REFERENCES attempts, scorer_version TEXT NOT NULL, data TEXT NOT NULL,
 PRIMARY KEY(response_id,scorer_version)
);
CREATE TABLE scorers (version TEXT PRIMARY KEY, spec TEXT NOT NULL);
"""


def now():
    return datetime.now(timezone.utc).isoformat()


def put(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, compact(value)))


def get(db, key):
    return json.loads(db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()[0])


def open_db(folder):
    db = sqlite3.connect((Path(folder) / "run.sqlite").resolve().as_uri() + "?mode=rw", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    return db


def freeze(path, cfg, panel, overview):
    path = Path(path).absolute()
    if path.exists():
        raise ValueError(f"choose a new run directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        staging = Path(scratch) / "run"
        staging.mkdir()
        with closing(sqlite3.connect(staging / "run.sqlite")) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            hashes = hashlib.sha256()
            for i, (arm, product, person, draw, msg, bound) in enumerate(tasks(cfg, panel), 1):
                h = digest(request_body(cfg.execution, msg))
                hashes.update(compact([i, arm, product, person, draw, h, bound]).encode())
                db.execute(
                    "INSERT INTO samples(sample_id,arm,stimulus_id,persona_id,draw,messages,"
                    "request_hash,input_bound) VALUES (?,?,?,?,?,?,?,?)",
                    (i, arm, product, person, draw, compact(msg), h, bound),
                )
            protocol = cfg.model_dump(mode="json")
            manifest = dict(
                schema_version=1,
                run_id=uuid.uuid4().hex,
                created_at=now(),
                protocol=protocol,
                protocol_hash=digest(protocol),
                preview=overview,
                panel_hash=digest(panel),
                messages_hash=hashes.hexdigest(),
                prompt_version="interview-v1",
                system_prompt=SYSTEM,
                currency="USD",
                engine_version="0.1.0",
                request_hash_scope="chat_body",
                generation_parameters={
                    k: v for k, v in request_body(cfg.execution, []).items() if k != "messages"
                },
            )
            put(db, "manifest", manifest)
            put(db, "manifest_hash", digest(manifest))
            put(db, "panel", panel)
            put(db, "cooldown", 0)
            put(db, "stop_reason", "prepared")
        # Claim a new name atomically, including on POSIX if another frozen run exists.
        staging.rename(path)
    return manifest["run_id"]


def verify(db):
    m = get(db, "manifest")
    if digest(m) != get(db, "manifest_hash") or digest(get(db, "panel")) != m["panel_hash"]:
        raise ValueError("frozen manifest/panel integrity check failed")
    hashes = hashlib.sha256()
    cfg = Experiment.model_validate(m["protocol"])
    for row in db.execute("SELECT * FROM samples ORDER BY sample_id"):
        msg = json.loads(row["messages"])
        h = digest(request_body(cfg.execution, msg))
        if h != row["request_hash"]:
            raise ValueError("frozen request integrity check failed")
        hashes.update(
            compact(
                [row[k] for k in ("sample_id", "arm", "stimulus_id", "persona_id", "draw")]
                + [h, row["input_bound"]]
            ).encode()
        )
    if hashes.hexdigest() != m["messages_hash"]:
        raise ValueError("frozen task inventory changed")
    return cfg


def summary(db):
    states = dict(db.execute("SELECT status,count(*) FROM samples GROUP BY status"))
    costs = db.execute(
        "SELECT count(*),coalesce(sum(charged_micro),0),"
        "coalesce(sum(CASE WHEN charged_micro IS NULL THEN reserved_micro ELSE 0 END),0),"
        "coalesce(sum(input_tokens),0),coalesce(sum(output_tokens),0) FROM attempts"
    ).fetchone()
    groups = [
        dict(r)
        for r in db.execute(
            "SELECT arm,stimulus_id,status,count(*) AS n FROM samples "
            "GROUP BY arm,stimulus_id,status"
        )
    ]
    versions = [
        dict(r)
        for r in db.execute(
            "SELECT s.arm,s.stimulus_id,z.scorer_version,"
            "json_extract(z.data,'$.status') AS status,count(*) AS n FROM scores z "
            "JOIN samples s ON s.accepted_attempt=z.response_id GROUP BY 1,2,3,4"
        )
    ]
    budget = float(get(db, "manifest")["protocol"]["execution"]["budget_usd"])
    return dict(
        planned=sum(states.values()),
        complete=states.get("success", 0) == sum(states.values()),
        states=states,
        groups=groups,
        scored_groups=versions,
        attempts=costs[0],
        attempt_states=dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status")),
        known_usd=costs[1] / 1e6,
        unresolved_or_estimated_usd=costs[2] / 1e6,
        budget_usd=budget,
        remaining_budget_usd=round(budget - (costs[1] + costs[2]) / 1e6, 6),
        reported_input_tokens=costs[3],
        reported_output_tokens=costs[4],
        stop_reason=get(db, "stop_reason"),
    )


def export(db, folder):
    dest = Path(folder).absolute()
    if dest.exists():
        raise ValueError("export destination already exists; use a new directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    db.execute("BEGIN")  # A consistent read snapshot, even during sampling.
    try:
        verify(db)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            stage = Path(temp) / "export"
            stage.mkdir()
            files = {}

            def write(name, items):
                h = hashlib.sha256()
                with (stage / name).open("wb") as f:
                    for obj in items:
                        data = (compact(obj) + "\n").encode()
                        h.update(data)
                        f.write(data)
                files[name] = h.hexdigest()

            m = get(db, "manifest")
            sums = summary(db)
            write("summary.json", [sums])
            write("personas.jsonl", get(db, "panel"))
            write("stimuli.jsonl", m["protocol"]["products"])
            write(
                "responses.jsonl",
                (
                    dict(r)
                    for r in db.execute(
                        """
                SELECT s.sample_id,s.arm,s.stimulus_id,s.persona_id,s.draw,s.status,s.request_hash,
                       s.accepted_attempt AS response_id,a.answer AS raw_text
                FROM samples s LEFT JOIN attempts a ON a.attempt_id=s.accepted_attempt ORDER BY s.sample_id
            """
                    )
                ),
            )

            def attempts():
                for row in db.execute(
                    "SELECT a.*,s.request_hash FROM attempts a JOIN samples s "
                    "USING(sample_id) ORDER BY a.attempt_id"
                ):
                    record = dict(row)
                    if record["raw_response"]:
                        record["raw_response"] = json.loads(record["raw_response"])
                    yield record

            write("attempts.jsonl", attempts())
            write(
                "scores.jsonl",
                (
                    json.loads(r[0])
                    for r in db.execute(
                        "SELECT data FROM scores ORDER BY response_id,scorer_version"
                    )
                ),
            )
            manifest = dict(
                m,
                scorers=[
                    json.loads(r[0])
                    for r in db.execute("SELECT spec FROM scorers ORDER BY version")
                ],
                exported_at=now(),
                complete=sums["complete"],
                files=files.copy(),
            )
            write("manifest.json", [manifest])
            stage.rename(dest)
    finally:
        db.rollback()
    return dict(directory=str(dest), files=list(files), **sums)
