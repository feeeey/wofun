"""The collector: merge sources into an append-only, hourly-rotated JSONL log.

Deliberately dumb. It validates nothing, filters nothing and drops nothing.
Any judgement about what matters happens later, against a file that still
contains everything -- including the launches you would have been tempted to
discard, which are 99%+ of the dataset and the entire reason the base rates are
what they are.
"""
from __future__ import annotations

import asyncio
import json
import signal
import sys
import time
from collections import Counter
from pathlib import Path
from typing import AsyncIterator

from .config import RAW_DIR
from .sources import rpc_logs, pumpportal


class RawWriter:
    """Append-only JSONL with hourly rotation and bounded buffering."""

    def __init__(self, directory: Path = RAW_DIR, flush_every: int = 200,
                 flush_seconds: float = 2.0):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.flush_every, self.flush_seconds = flush_every, flush_seconds
        self._fh = None
        self._hour = None
        self._pending = 0
        self._last_flush = time.time()
        self.written = 0

    def _target(self, ts: float) -> tuple[str, Path]:
        hour = time.strftime("%Y%m%d%H", time.gmtime(ts))
        return hour, self.dir / f"events-{hour}.jsonl"

    def write(self, record: dict) -> None:
        ts = record.get("recv_ts") or time.time()
        hour, path = self._target(ts)
        if hour != self._hour:
            if self._fh:
                self._fh.flush()
                self._fh.close()
            self._fh = path.open("a", encoding="utf-8")
            self._hour = hour
        self._fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.written += 1
        self._pending += 1
        now = time.time()
        if self._pending >= self.flush_every or now - self._last_flush >= self.flush_seconds:
            self._fh.flush()
            self._pending = 0
            self._last_flush = now

    def close(self) -> None:
        if self._fh:
            self._fh.flush()
            self._fh.close()
            self._fh = None


async def _pump(gen: AsyncIterator[dict], queue: asyncio.Queue) -> None:
    async for record in gen:
        await queue.put(record)


async def collect(duration: float | None = None, use_pumpportal: bool = False,
                  programs: list[str] | None = None, commitment: str = "confirmed",
                  raw_dir: Path = RAW_DIR, quiet: bool = False) -> Counter:
    writer = RawWriter(raw_dir)
    queue: asyncio.Queue = asyncio.Queue(maxsize=20000)
    counts: Counter = Counter()

    tasks = [asyncio.create_task(_pump(
        rpc_logs.stream(programs=programs, commitment=commitment), queue))]
    if use_pumpportal:
        tasks.append(asyncio.create_task(_pump(pumpportal.stream(), queue)))

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass

    started = time.time()
    last_report = started
    try:
        while not stop.is_set():
            if duration is not None and time.time() - started >= duration:
                break
            try:
                record = await asyncio.wait_for(queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            writer.write(record)
            counts[record.get("kind", "?")] += 1

            now = time.time()
            if not quiet and now - last_report >= 10:
                elapsed = now - started
                rate = counts["trade"] / elapsed if elapsed else 0
                print(f"[{elapsed:6.0f}s] events={writer.written:<8d} "
                      f"trades={counts['trade']:<7d} ({rate:.1f}/s) "
                      f"creates={counts['create']:<5d} "
                      f"completes={counts['complete']:<4d} "
                      f"q={queue.qsize()}", file=sys.stderr, flush=True)
                last_report = now
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # drain whatever is already buffered rather than throwing it away
        while not queue.empty():
            record = queue.get_nowait()
            writer.write(record)
            counts[record.get("kind", "?")] += 1
        writer.close()

    if not quiet:
        print(f"\nwrote {writer.written} records to {writer.dir}", file=sys.stderr)
        for kind, n in counts.most_common():
            print(f"  {kind:<16s} {n}", file=sys.stderr)
    return counts
