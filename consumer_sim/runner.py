"""One writer per run. Persist a reservation before starting any network operation."""

import asyncio
import json
import random
import signal
import sys
import time
from collections import deque
from contextlib import closing

import httpx
from filelock import FileLock

from .protocol import compact, micro_cost
from .provider import Provider
from .storage import get, open_db, put, summary, verify


def close_attempt(db, row, state, retry, error=None, delay=0, **fields):
    end = time.time()
    updates = dict(status=state, ended=end, error=error, **fields)
    db.execute(
        "UPDATE attempts SET " + ", ".join(f"{k}=?" for k in updates) + " WHERE attempt_id=?",
        (*updates.values(), row["attempt_id"]),
    )
    success = state == "success"
    status = (
        "success"
        if success
        else ("pending" if retry else ("unknown" if state == "unknown" else "failed"))
    )
    db.execute(
        "UPDATE samples SET status=?,accepted_attempt=?,ready_at=? WHERE sample_id=?",
        (status, row["attempt_id"] if success else None, end + delay, row["sample_id"]),
    )


def recover(db, exe):
    with db:
        for row in db.execute("SELECT * FROM attempts WHERE status='in_flight'").fetchall():
            close_attempt(
                db,
                row,
                "unknown",
                row["number"] <= exe.retries,
                "interrupted; remote outcome unknown",
            )


def unpack(body):
    fields = dict(raw_response=compact(body))
    if not isinstance(body, dict):
        return fields
    for src, dst in (("id", "provider_request_id"), ("model", "returned_model")):
        if isinstance(body.get(src), str):
            fields[dst] = body[src]
    usage = body.get("usage")
    if isinstance(usage, dict):
        for src, dst in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
            n = usage.get(src)
            if type(n) is int and n >= 0:
                fields[dst] = n
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        first = choices[0]
        msg = first.get("message")
        if first.get("finish_reason") == "stop" and isinstance(msg, dict):
            answer = msg.get("content")
            if isinstance(answer, str) and answer.strip():
                fields["answer"] = answer
    return fields


async def execute(db, exe, client, stop, progress=False):
    recover(db, exe)
    if db.execute("SELECT 1 FROM attempts WHERE charged_micro > reserved_micro LIMIT 1").fetchone():
        with db:
            put(db, "stop_reason", "configured_rates_or_token_bound_exceeded")
        return summary(db)
    budget = int(exe.budget_usd * 1000000)
    committed = db.execute(
        "SELECT coalesce(sum(coalesce(charged_micro,reserved_micro)),0) FROM attempts"
    ).fetchone()[0]
    window = deque(
        (r[0], r[1] + exe.max_output_tokens)
        for r in db.execute(
            "SELECT sent,input_bound FROM attempts JOIN samples USING(sample_id) WHERE sent>? ORDER BY sent",
            (time.time() - 60,),
        )
    )
    active = set()
    reason = None
    cooldown = get(db, "cooldown")
    last_progress = 0

    async def dispatch(sample, attempt):
        nonlocal committed, reason, cooldown
        retry = attempt["number"] <= exe.retries
        fields = {}
        delay = 0
        error = None
        try:
            code, body, delay = await asyncio.wait_for(
                client.request(json.loads(sample["messages"]), sample["sample_id"]),
                exe.timeout_seconds,
            )
        except (TimeoutError, httpx.RequestError) as exc:
            state, error = "unknown", type(exc).__name__
        else:
            if code == 200:
                fields = unpack(body)
                if "input_tokens" in fields and "output_tokens" in fields:
                    fields["charged_micro"] = micro_cost(
                        exe, fields["input_tokens"], fields["output_tokens"]
                    )
                if fields.get("answer"):
                    state = "success"
                else:
                    state, error, retry = "invalid", "missing complete non-empty response", False
            elif code in (401, 402, 403):
                state, error, reason = "rejected", f"http_{code}", f"http_{code}"
                fields["charged_micro"] = 0
            elif code == 429:
                state, error = "limited", "http_429"
                fields["charged_micro"] = 0
            elif code >= 500 or code == 408:
                state, error = "unknown", f"http_{code}"
            else:
                state, error, retry = "rejected", f"http_{code}", False
                reason = f"http_{code}"
                fields["charged_micro"] = 0
        if retry and state != "success":
            delay = max(delay, 2 ** (attempt["number"] - 1) + random.random())
        with db:
            close_attempt(db, attempt, state, retry, error, delay, **fields)
            if state == "limited" or (error and error.startswith("http_5") and delay):
                cooldown = max(cooldown, time.time() + delay)
                put(db, "cooldown", cooldown)
        if "charged_micro" in fields:
            committed += fields["charged_micro"] - attempt["reserved_micro"]
            if committed > budget or fields["charged_micro"] > attempt["reserved_micro"]:
                reason = "configured_rates_or_token_bound_exceeded"

    with db:
        put(db, "stop_reason", "running")
    try:
        while True:
            current = time.time()
            if stop.is_set():
                reason = reason or "stopped"
            while window and window[0][0] <= current - 60:
                window.popleft()
            delay = 0.25
            if not reason and len(active) < exe.concurrency:
                sample = db.execute(
                    "SELECT * FROM samples WHERE status='pending' "
                    "ORDER BY ready_at,sample_id LIMIT 1"
                ).fetchone()
                if sample is None and not active:
                    break
                if sample and max(sample["ready_at"], cooldown) <= current:
                    tokens = sample["input_bound"] + exe.max_output_tokens
                    reserve = micro_cost(exe, sample["input_bound"], exe.max_output_tokens)
                    if committed + reserve > budget:
                        if not active:
                            reason = "budget"
                    elif len(window) < exe.rpm and sum(n for _, n in window) + tokens <= exe.tpm:
                        with db:
                            number = (
                                1
                                + db.execute(
                                    "SELECT count(*) FROM attempts WHERE sample_id=?",
                                    (sample["sample_id"],),
                                ).fetchone()[0]
                            )
                            cursor = db.execute(
                                "INSERT INTO attempts(sample_id,number,sent,status,reserved_micro) "
                                "VALUES (?,?,?,'in_flight',?)",
                                (sample["sample_id"], number, current, reserve),
                            )
                            row = dict(
                                attempt_id=cursor.lastrowid,
                                number=number,
                                reserved_micro=reserve,
                                sample_id=sample["sample_id"],
                            )
                            db.execute(
                                "UPDATE samples SET status='running' WHERE sample_id=?",
                                (row["sample_id"],),
                            )
                        committed += reserve
                        window.append((current, tokens))
                        active.add(asyncio.create_task(dispatch(sample, row)))
                        continue
            if reason and not active:
                break
            if progress and current - last_progress >= 3:
                print(compact(summary(db)), file=sys.stderr, flush=True)
                last_progress = current
            if active:
                done, active = await asyncio.wait(
                    active, timeout=delay, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    task.result()
            else:
                await asyncio.sleep(delay)
    finally:
        if active:
            await asyncio.gather(*active, return_exceptions=True)
    with db:
        failed = db.execute("SELECT count(*) FROM samples WHERE status!='success'").fetchone()[0]
        put(db, "stop_reason", reason or ("incomplete" if failed else "complete"))
    return summary(db)


async def run(folder, live, progress=False):
    with FileLock(str(folder / "writer.lock"), timeout=0), closing(open_db(folder)) as db:
        cfg = verify(db)
        exe = cfg.execution
        if exe.provider != "mock" and not live:
            raise ValueError(
                "this frozen run sends paid requests; pass --live after reviewing preview"
            )
        client = Provider(exe)
        stop = asyncio.Event()
        previous = signal.getsignal(signal.SIGINT)

        def interrupt(*_):
            if stop.is_set():
                raise KeyboardInterrupt
            stop.set()

        signal.signal(signal.SIGINT, interrupt)
        try:
            return await execute(db, exe, client, stop, progress)
        finally:
            signal.signal(signal.SIGINT, previous)
            await client.close()
