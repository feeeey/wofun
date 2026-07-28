"""Poll GMGN into a point-in-time panel.

This is the single most important design decision in the whole modelling half
of the project, so it is worth stating plainly.

Every poll writes a SNAPSHOT: what the market looked like at one instant,
stamped with `recv_ts`. Features for a decision at time t come from the
snapshot at t. Labels come from a LATER snapshot. Because each row is a
frozen observation and we never overwrite or backfill one, lookahead is
impossible by construction rather than by discipline.

The alternative -- querying history on demand and joining it up -- would let a
revised or backfilled value from the future leak into a past feature, and you
would never see it happen.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

from ..collect import RawWriter
from ..config import GMGN_RAW_DIR
from . import CHAINS
from .client import GmgnCli, GmgnError

DEFAULT_INTERVALS = ("1m", "1h")


def _rows(client: GmgnCli, chain: str, interval: str, limit: int) -> list[dict]:
    try:
        return client.trending(chain, interval, limit=limit)
    except GmgnError as exc:
        return [{"__error__": str(exc)}]


async def poll_once(client: GmgnCli, writer: RawWriter, poll_id: int,
                    chains=CHAINS, intervals=DEFAULT_INTERVALS,
                    with_trenches: bool = True, limit: int = 100) -> dict:
    """One sweep across chains. Blocking CLI calls go to a thread pool so the
    slowest chain does not serialise the rest."""
    stamp = time.time()
    counts: dict[str, int] = {}

    jobs = [(c, i) for c in chains for i in intervals]
    results = await asyncio.gather(*[
        asyncio.to_thread(_rows, client, c, i, limit) for c, i in jobs])

    for (chain, interval), rows in zip(jobs, results):
        for rank, token in enumerate(rows):
            if "__error__" in token:
                writer.write({"kind": "gmgn_error", "recv_ts": stamp,
                              "poll_id": poll_id, "chain": chain,
                              "interval": interval, "error": token["__error__"]})
                continue
            writer.write({"kind": "gmgn_snapshot", "recv_ts": stamp,
                          "poll_id": poll_id, "chain": chain,
                          "interval": interval, "rank": rank, "token": token})
        counts[f"{chain}/{interval}"] = len(rows)

    # Gas is cheap in absolute terms ($0.01-$0.08 a swap) but it is a FIXED
    # cost, so on a small position it is a large percentage. Snapshotting it
    # alongside the panel keeps the cost model point-in-time too.
    gas = await asyncio.gather(*[
        asyncio.to_thread(lambda c=c: client.gas_price(c)) for c in chains],
        return_exceptions=True)
    for chain, payload in zip(chains, gas):
        if isinstance(payload, Exception):
            writer.write({"kind": "gmgn_error", "recv_ts": stamp,
                          "poll_id": poll_id, "chain": chain,
                          "endpoint": "gas-price", "error": str(payload)})
            continue
        writer.write({"kind": "gmgn_gas", "recv_ts": stamp, "poll_id": poll_id,
                      "chain": chain, "gas": payload})

    if with_trenches:
        tr = await asyncio.gather(*[
            asyncio.to_thread(lambda c=c: client.trenches(c)) for c in chains],
            return_exceptions=True)
        for chain, payload in zip(chains, tr):
            if isinstance(payload, Exception):
                writer.write({"kind": "gmgn_error", "recv_ts": stamp,
                              "poll_id": poll_id, "chain": chain,
                              "endpoint": "trenches", "error": str(payload)})
                continue
            for category, items in (payload or {}).items():
                if not isinstance(items, list):
                    continue
                for token in items:
                    writer.write({"kind": "gmgn_trench", "recv_ts": stamp,
                                  "poll_id": poll_id, "chain": chain,
                                  "category": category, "token": token})
    return counts


async def poll_loop(duration: float | None = None, every: float = 60.0,
                    chains=CHAINS, intervals=DEFAULT_INTERVALS,
                    raw_dir: Path = GMGN_RAW_DIR, api_key: str | None = None,
                    with_trenches: bool = True, quiet: bool = False,
                    limit: int = 100) -> int:
    client = GmgnCli(api_key=api_key)
    if not client.available():
        print("gmgn-cli not found — run: npm install -g gmgn-cli", file=sys.stderr)
        return 1
    if client.is_demo and not quiet:
        print("using the PUBLIC DEMO key (read-only). For sustained collection "
              "get your own at https://gmgn.ai/ai", file=sys.stderr)

    writer = RawWriter(raw_dir)
    started = time.time()
    poll_id = 0
    try:
        while duration is None or time.time() - started < duration:
            cycle = time.time()
            poll_id += 1
            try:
                counts = await poll_once(client, writer, poll_id, chains,
                                         intervals, with_trenches, limit)
            except Exception as exc:                      # never kill the loop
                writer.write({"kind": "gmgn_error", "recv_ts": time.time(),
                              "poll_id": poll_id, "error": repr(exc)})
                counts = {}
            if not quiet:
                got = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
                print(f"[poll {poll_id:4d} t+{time.time()-started:6.0f}s] {got}",
                      file=sys.stderr, flush=True)
            # fixed cadence, not fixed sleep: keeps snapshot spacing regular
            # even when the API is slow, which matters for forward-return labels
            slack = every - (time.time() - cycle)
            if slack > 0:
                await asyncio.sleep(slack)
    finally:
        writer.close()
        if not quiet:
            print(f"wrote {writer.written} records to {writer.dir}", file=sys.stderr)
    return 0
