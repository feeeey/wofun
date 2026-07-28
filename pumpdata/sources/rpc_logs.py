"""Primary source: Solana RPC `logsSubscribe` on the pump.fun program.

Why this and not the pump.fun-adjacent convenience APIs: this is the only free
path that gives per-trade data *with* `slot` and the on-chain timestamp. Without
those two you cannot measure how late you are, and a researcher who cannot
measure their own lag will build a backtest that trades on information from the
future and shows a beautiful equity curve.

Commitment note: default is `confirmed`, which is the right choice for a
research dataset because `processed` can include transactions that later get
rolled back on a fork. When you specifically want to measure *achievable*
trading latency, re-run with `--commitment processed` -- that is the honest
number for "how fast could I possibly have reacted".
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncIterator

import websockets

from ..config import RPC_WS, PUMP_PROGRAM, PUMP_AMM_PROGRAM
from ..events import decode_log_line


async def stream(
    programs: list[str] | None = None,
    commitment: str = "confirmed",
    url: str = RPC_WS,
    stats_every: float = 30.0,
) -> AsyncIterator[dict]:
    programs = programs or [PUMP_PROGRAM]
    labels = {PUMP_PROGRAM: "pump", PUMP_AMM_PROGRAM: "pump_amm"}
    attempt = 0
    last_down: float | None = None

    while True:
        try:
            async with websockets.connect(url, max_size=None, ping_interval=20,
                                          ping_timeout=20) as ws:
                sub_ids: dict[int, str] = {}
                pending: dict[int, str] = {}
                for i, prog in enumerate(programs, start=1):
                    pending[i] = prog
                    await ws.send(json.dumps({
                        "jsonrpc": "2.0", "id": i, "method": "logsSubscribe",
                        "params": [{"mentions": [prog]}, {"commitment": commitment}],
                    }))

                if last_down is not None:
                    # Never let an outage be invisible. A silent gap makes every
                    # survival / lifetime statistic computed over it wrong.
                    yield {"kind": "gap", "recv_ts": time.time(),
                           "seconds": round(time.time() - last_down, 3),
                           "reason": "reconnect"}
                    last_down = None

                yield {"kind": "session_start", "recv_ts": time.time(),
                       "url": url, "commitment": commitment, "programs": programs}
                attempt = 0

                ok = failed = 0
                t_stats = time.time()

                while True:
                    raw = await ws.recv()
                    recv_ts = time.time()
                    msg = json.loads(raw)

                    if "id" in msg and "result" in msg:
                        prog = pending.pop(msg["id"], None)
                        if prog is not None:
                            sub_ids[msg["result"]] = labels.get(prog, prog)
                        continue
                    if "error" in msg:
                        yield {"kind": "rpc_error", "recv_ts": recv_ts,
                               "error": msg["error"]}
                        continue

                    params = msg.get("params") or {}
                    result = params.get("result") or {}
                    value = result.get("value") or {}
                    if not value:
                        continue

                    slot = (result.get("context") or {}).get("slot")
                    program = sub_ids.get(params.get("subscription"), "pump")
                    signature = value.get("signature")

                    if value.get("err") is not None:
                        # Failed transactions are not noise -- they are the
                        # single cheapest measure of how crowded this game is.
                        failed += 1
                    else:
                        ok += 1
                        for line in value.get("logs") or ():
                            ev = decode_log_line(line)
                            if ev is None:
                                continue
                            ev["recv_ts"] = recv_ts
                            ev["slot"] = slot
                            ev["signature"] = signature
                            ev["program"] = program
                            yield ev

                    if recv_ts - t_stats >= stats_every:
                        yield {"kind": "stats", "recv_ts": recv_ts,
                               "window_s": round(recv_ts - t_stats, 2),
                               "ok_tx": ok, "failed_tx": failed, "slot": slot}
                        ok = failed = 0
                        t_stats = recv_ts

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if last_down is None:
                last_down = time.time()
            attempt += 1
            backoff = min(30.0, 1.5 ** min(attempt, 10))
            yield {"kind": "disconnect", "recv_ts": time.time(),
                   "error": f"{type(exc).__name__}: {exc}",
                   "attempt": attempt, "retry_in": backoff}
            await asyncio.sleep(backoff)
