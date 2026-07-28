"""Decode pump.fun Anchor events out of `Program data:` log lines.

Anchor prefixes every emitted event with an 8-byte discriminator equal to
sha256("event:<Name>")[:8], followed by borsh-encoded fields.

We decode the *stable prefix* of each event and keep the undecoded tail as hex.
pump.fun has appended fields to these structs more than once; a parser that
demands an exact length breaks silently on the next program upgrade, which is
exactly the kind of failure that quietly poisons a dataset for weeks.
"""
from __future__ import annotations

import base64
import hashlib
import struct
from typing import Optional

from .b58 import encode as b58encode
from .config import SOL_DECIMALS, TOKEN_DECIMALS

_SOL = 10 ** SOL_DECIMALS
_TOK = 10 ** TOKEN_DECIMALS


def discriminator(name: str) -> bytes:
    return hashlib.sha256(f"event:{name}".encode()).digest()[:8]


TRADE = discriminator("TradeEvent")        # bddb7fd34ee661ee
CREATE = discriminator("CreateEvent")      # 1b72a94ddeeb6376
COMPLETE = discriminator("CompleteEvent")  # bonding curve filled == graduation


class _Reader:
    """Minimal borsh reader that refuses to read past the end."""

    def __init__(self, buf: bytes, pos: int = 0):
        self.buf, self.pos = buf, pos

    def remaining(self) -> int:
        return len(self.buf) - self.pos

    def take(self, n: int) -> Optional[bytes]:
        if self.remaining() < n:
            return None
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def pubkey(self) -> Optional[str]:
        raw = self.take(32)
        return b58encode(raw) if raw else None

    def u64(self) -> Optional[int]:
        raw = self.take(8)
        return struct.unpack("<Q", raw)[0] if raw else None

    def i64(self) -> Optional[int]:
        raw = self.take(8)
        return struct.unpack("<q", raw)[0] if raw else None

    def bool_(self) -> Optional[bool]:
        raw = self.take(1)
        return raw[0] == 1 if raw else None

    def string(self) -> Optional[str]:
        raw = self.take(4)
        if not raw:
            return None
        (n,) = struct.unpack("<I", raw)
        if n > 4096:                      # sanity guard against garbage
            return None
        body = self.take(n)
        return body.decode("utf-8", "replace") if body is not None else None

    def tail_hex(self) -> str:
        return self.buf[self.pos:].hex()


def parse_trade(payload: bytes) -> Optional[dict]:
    r = _Reader(payload, 8)
    mint = r.pubkey()
    sol_raw, tok_raw = r.u64(), r.u64()
    is_buy = r.bool_()
    user = r.pubkey()
    block_ts = r.i64()
    v_sol_raw, v_tok_raw = r.u64(), r.u64()
    if None in (mint, sol_raw, tok_raw, is_buy, user, block_ts, v_sol_raw, v_tok_raw):
        return None

    sol, tokens = sol_raw / _SOL, tok_raw / _TOK
    v_sol, v_tok = v_sol_raw / _SOL, v_tok_raw / _TOK
    return {
        "kind": "trade",
        "mint": mint,
        "user": user,
        "is_buy": is_buy,
        "sol": sol,
        "tokens": tokens,
        "block_ts": block_ts,
        "v_sol": v_sol,
        "v_tok": v_tok,
        # spot price on the constant-product curve, AFTER this trade
        "price": (v_sol / v_tok) if v_tok else None,
        # what this trader actually paid per token, incl. their own impact
        "exec_price": (sol / tokens) if tokens else None,
        "tail": r.tail_hex(),
    }


def parse_create(payload: bytes) -> Optional[dict]:
    r = _Reader(payload, 8)
    name, symbol, uri = r.string(), r.string(), r.string()
    mint, bonding_curve, user = r.pubkey(), r.pubkey(), r.pubkey()
    if None in (name, symbol, uri, mint, bonding_curve, user):
        return None
    creator = r.pubkey() if r.remaining() >= 32 else None
    block_ts = r.i64() if r.remaining() >= 8 else None
    return {
        "kind": "create",
        "mint": mint,
        "name": name,
        "symbol": symbol,
        "uri": uri,
        "bonding_curve": bonding_curve,
        "user": user,
        "creator": creator or user,
        "block_ts": block_ts,
        "tail": r.tail_hex(),
    }


def parse_complete(payload: bytes) -> Optional[dict]:
    r = _Reader(payload, 8)
    user, mint, bonding_curve = r.pubkey(), r.pubkey(), r.pubkey()
    if None in (user, mint, bonding_curve):
        return None
    return {
        "kind": "complete",
        "mint": mint,
        "user": user,
        "bonding_curve": bonding_curve,
        "block_ts": r.i64() if r.remaining() >= 8 else None,
        "tail": r.tail_hex(),
    }


_PARSERS = {TRADE: parse_trade, CREATE: parse_create, COMPLETE: parse_complete}


def decode_log_line(line: str) -> Optional[dict]:
    """Turn one `Program data: <base64>` log line into an event dict, or None."""
    if not line.startswith("Program data: "):
        return None
    try:
        raw = base64.b64decode(line[14:], validate=True)
    except Exception:
        return None
    parser = _PARSERS.get(raw[:8])
    if parser is None:
        return None
    ev = parser(raw)
    if ev is not None:
        ev["raw_b64"] = line[14:]      # keep it: lets us re-parse after upgrades
    return ev
