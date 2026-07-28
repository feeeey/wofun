"""Thin, defensive wrapper around the `gmgn-cli` binary."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from typing import Any

from . import DEMO_KEY


class GmgnError(RuntimeError):
    pass


class GmgnCli:
    def __init__(self, api_key: str | None = None, timeout: float = 90.0,
                 retries: int = 3, binary: str = "gmgn-cli"):
        self.binary = shutil.which(binary) or binary
        self.timeout = timeout
        self.retries = retries
        self.env = dict(os.environ)
        # gmgn-cli fails with 401/403 over IPv6 even with valid credentials.
        self.env["NODE_OPTIONS"] = (
            self.env.get("NODE_OPTIONS", "") + " --dns-result-order=ipv4first").strip()
        key = api_key or self.env.get("GMGN_API_KEY") or DEMO_KEY
        self.env["GMGN_API_KEY"] = key
        self.is_demo = key == DEMO_KEY

    def available(self) -> bool:
        return shutil.which(self.binary) is not None or os.path.exists(self.binary)

    def run(self, *args: str) -> Any:
        """Run a gmgn-cli subcommand and return parsed JSON.

        Retries on transport-ish failures only. A structurally valid response
        carrying an error code is returned as-is: the caller records it in the
        raw log rather than having it retried into oblivion.
        """
        last = None
        for attempt in range(1, self.retries + 1):
            try:
                proc = subprocess.run(
                    [self.binary, *args], capture_output=True, text=True,
                    timeout=self.timeout, env=self.env)
            except subprocess.TimeoutExpired:
                last = f"timeout after {self.timeout}s"
            except FileNotFoundError as exc:
                raise GmgnError(
                    f"{self.binary} not found. Install it with "
                    f"`npm install -g gmgn-cli`.") from exc
            else:
                out = (proc.stdout or "").strip()
                if out:
                    try:
                        return json.loads(out)
                    except json.JSONDecodeError:
                        start = min((i for i in (out.find("{"), out.find("["))
                                     if i >= 0), default=-1)
                        if start >= 0:
                            try:
                                return json.loads(out[start:])
                            except json.JSONDecodeError:
                                pass
                        last = f"unparseable stdout: {out[:200]}"
                else:
                    last = f"empty stdout (rc={proc.returncode}): " \
                           f"{(proc.stderr or '')[:200]}"
            if attempt < self.retries:
                time.sleep(min(8.0, 1.5 ** attempt))
        raise GmgnError(f"`{' '.join(args)}` failed after {self.retries} attempts: {last}")

    # ---- read-only market endpoints -------------------------------------

    def trending(self, chain: str, interval: str = "1h",
                 limit: int = 100) -> list[dict]:
        d = self.run("market", "trending", "--chain", chain,
                     "--interval", interval, "--limit", str(limit))
        return ((d or {}).get("data") or {}).get("rank") or []

    def trenches(self, chain: str) -> dict:
        """Unlike trending/signal, trenches returns its categories at the top
        level with no {code,data} envelope. Reaching for ['data'] silently
        yielded {} on every call, which is why the table stayed empty."""
        d = self.run("market", "trenches", "--chain", chain)
        if not isinstance(d, dict):
            return {}
        inner = d.get("data")
        return inner if isinstance(inner, dict) and inner else d

    def signals(self, chain: str) -> Any:
        d = self.run("market", "signal", "--chain", chain)
        return (d or {}).get("data") or d

    def gas_price(self, chain: str) -> dict:
        """Recommended gas tiers + the native token's USD price.

        Shapes differ by chain family: EVM returns wei-denominated base and
        priority fees, Solana returns SOL-denominated `auto` / `auto_mev`.
        chains.ChainProfile.gas_usd() normalises both to dollars.
        """
        d = self.run("gas-price", "--chain", chain)
        return d if isinstance(d, dict) else {}

    def kline(self, chain: str, address: str, resolution: str = "1m",
              frm: int | None = None, to: int | None = None) -> list[dict]:
        args = ["market", "kline", "--chain", chain, "--address", address,
                "--resolution", resolution]
        if frm is not None:
            args += ["--from", str(int(frm))]
        if to is not None:
            args += ["--to", str(int(to))]
        d = self.run(*args)
        if isinstance(d, dict):
            # kline returns a bare {"list": [...]} rather than the {code,data}
            # envelope the other endpoints use.
            return d.get("list") or ((d.get("data") or {}) or {}).get("list") or []
        return d or []
