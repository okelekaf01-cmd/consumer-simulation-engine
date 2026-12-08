import argparse
import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from filelock import FileLock, Timeout
from pydantic import ValidationError

from . import benchmark, protocol, runner, storage


def parser():
    p = argparse.ArgumentParser(
        prog="consumer-sim", description="Local synthetic consumer research engine"
    )
    sub = p.add_subparsers(dest="command", required=True)
    plan = sub.add_parser(
        "preview", help="validate config, sample panel, optionally freeze the exact preview"
    )
    plan.add_argument("config", type=Path)
    plan.add_argument("--out", type=Path, help="new run directory for the frozen preview")
    for name in ("run", "resume", "status", "score", "export"):
        s = sub.add_parser(name)
        s.add_argument("directory", type=Path)
        if name in ("run", "resume"):
            s.add_argument(
                "--live",
                action="store_true",
                help="send paid requests for the frozen live protocol",
            )
            s.add_argument("--progress", action="store_true", help="periodic JSON status on stderr")
        elif name == "score":
            s.add_argument(
                "--model-dir",
                type=Path,
                required=True,
                help="local MiniLM-compatible ONNX weights and tokenizer",
            )
            s.add_argument("--anchors", type=Path, help="versioned purchase-intent anchors JSON")
        elif name == "export":
            s.add_argument("--out", type=Path, required=True, help="new output directory")
    check = sub.add_parser(
        "check-scale", help="inspect the English intent scale on labeled development examples"
    )
    check.add_argument("corpus", type=Path)
    check.add_argument("--model-dir", type=Path, required=True)
    e = sub.add_parser("evaluate", help="compare locked scores with external sales labels")
    e.add_argument("predictions", type=Path)
    e.add_argument("--sha256", required=True)
    e.add_argument("--truth", type=Path, required=True)
    e.add_argument("--k", type=int, required=True)
    return p


def dispatch(a):
    if a.command == "check-scale":
        from .scoring import check_scale

        return check_scale(a.model_dir, a.corpus), 0
    if a.command == "preview":
        cfg = protocol.read_config(a.config)
        panel = protocol.sample(cfg, a.config.parent)
        view = protocol.preview(cfg, panel)
        if a.out:
            run_id = storage.freeze(a.out, cfg, panel, view)
            return dict(run_id=run_id, directory=str(a.out), frozen=True, **view), 0
        return dict(frozen=False, **view), 0
    if a.command == "evaluate":
        return benchmark.evaluate(a.predictions, a.sha256, a.truth, a.k), 0
    if not (a.directory / "run.sqlite").is_file():
        raise ValueError("run.sqlite missing; freeze the preview first")
    if a.command in ("run", "resume"):
        result = asyncio.run(runner.run(a.directory, a.live, a.progress))
        return result, 0 if result["complete"] else 3
    with closing(storage.open_db(a.directory)) as db:
        if a.command == "status":
            db.execute("BEGIN")
            return storage.summary(db), 0
        if a.command == "score":
            from .scoring import score

            with FileLock(str(a.directory / "writer.lock"), timeout=0):
                storage.verify(db)
                return score(db, a.model_dir, a.anchors), 0
        return storage.export(db, a.out), 0


def main():
    a = parser().parse_args()
    try:
        result, code = dispatch(a)
    except ValidationError as exc:
        result, code = (
            dict(
                error="invalid_protocol",
                details=exc.errors(include_input=False, include_context=False),
            ),
            2,
        )
    except Timeout:
        result, code = dict(error="another process is writing this run"), 2
    except ImportError as exc:
        result, code = dict(error=f"missing optional dependency {exc.name}; install .[score]"), 2
    except (ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
        result, code = dict(error=str(exc)), 2
    print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
    return code
