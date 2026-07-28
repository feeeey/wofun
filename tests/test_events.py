"""Regression tests for the Anchor decoders.

Fixtures in `fixtures.json` are real mainnet events captured by the collector,
kept verbatim (`raw_b64` plus every field the decoder produced at capture time).
Regenerate them from a raw log with:

    python3 -m tests.make_fixtures data/raw/events-YYYYMMDDHH.jsonl

Do NOT paste base64 into source by hand -- splitting it across string literals
silently corrupts the tail, and the decoded prefix still looks correct, so the
test passes while the fixture is garbage. That exact mistake is what these
tests are here to prevent.

    python3 -m unittest discover -s tests -v
"""
import base64
import json
import unittest
from pathlib import Path

from pumpdata import b58
from pumpdata.events import (TRADE, CREATE, COMPLETE, decode_log_line,
                             parse_trade, parse_create, parse_complete)

FIXTURES = json.loads((Path(__file__).parent / "fixtures.json").read_text())
PARSERS = {"trade": parse_trade, "create": parse_create, "complete": parse_complete}


class TestDiscriminators(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(TRADE.hex(), "bddb7fd34ee661ee")
        self.assertEqual(CREATE.hex(), "1b72a94ddeeb6376")
        self.assertEqual(len(COMPLETE), 8)


class TestBase58(unittest.TestCase):
    def test_roundtrip(self):
        for raw in (b"\x00" * 32, bytes(range(32)), b"\x00\x01" + b"\xff" * 30):
            self.assertEqual(b58.decode(b58.encode(raw)), raw)

    def test_leading_zeros(self):
        self.assertEqual(b58.encode(b"\x00" * 32), "1" * 32)

    def test_pubkey_length(self):
        self.assertLessEqual(len(b58.encode(bytes(range(32)))), 44)


class TestFixtureRoundTrip(unittest.TestCase):
    """Every recorded field must be reproduced exactly from the raw bytes."""

    def test_all_fixtures(self):
        self.assertEqual(set(FIXTURES), {"trade", "create", "complete"})
        for kind, fixture in FIXTURES.items():
            with self.subTest(kind=kind):
                raw = base64.b64decode(fixture["raw_b64"], validate=True)
                got = PARSERS[kind](raw)
                self.assertIsNotNone(got, f"{kind} failed to parse")
                for field, expected in fixture.items():
                    if field == "raw_b64":
                        continue
                    if isinstance(expected, float):
                        self.assertAlmostEqual(got[field], expected, places=12,
                                               msg=f"{kind}.{field}")
                    else:
                        self.assertEqual(got[field], expected, f"{kind}.{field}")

    def test_tail_retained(self):
        """pump.fun appends struct fields over time. Whatever we could not
        decode must survive into the raw log so old data stays re-parseable."""
        self.assertTrue(FIXTURES["trade"]["tail"],
                        "trade events carry undecoded trailing fields today")


class TestTradePricing(unittest.TestCase):
    def setUp(self):
        self.ev = parse_trade(base64.b64decode(FIXTURES["trade"]["raw_b64"]))

    def test_spot_vs_exec_are_distinct(self):
        """`price` is the post-trade curve spot; `exec_price` is what the trader
        actually paid including their own impact. Conflating the two is how you
        build a backtest that fills at a price nobody could ever get."""
        e = self.ev
        self.assertAlmostEqual(e["price"], e["v_sol"] / e["v_tok"], places=18)
        self.assertAlmostEqual(e["exec_price"], e["sol"] / e["tokens"], places=18)
        self.assertNotAlmostEqual(e["price"], e["exec_price"], places=12)

    def test_amounts_positive(self):
        self.assertGreater(self.ev["sol"], 0)
        self.assertGreater(self.ev["tokens"], 0)
        self.assertGreater(self.ev["v_sol"], 0)


class TestLogLine(unittest.TestCase):
    def test_dispatch_keeps_raw(self):
        b64 = FIXTURES["trade"]["raw_b64"]
        ev = decode_log_line("Program data: " + b64)
        self.assertEqual(ev["kind"], "trade")
        self.assertEqual(ev["raw_b64"], b64)

    def test_ignores_noise(self):
        for line in ("Program log: Instruction: Buy",
                     "Program 6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P invoke [1]",
                     "Program data: !!!not-base64!!!",
                     "Program data: " + base64.b64encode(b"\x00" * 40).decode(),
                     ""):
            self.assertIsNone(decode_log_line(line))

    def test_truncated_payload_returns_none_not_garbage(self):
        raw = base64.b64decode(FIXTURES["trade"]["raw_b64"])
        short = base64.b64encode(raw[:40]).decode()
        self.assertIsNone(decode_log_line("Program data: " + short))

    def test_oversized_string_length_rejected(self):
        """A corrupt 4-byte length prefix must not make us allocate wildly."""
        payload = CREATE + (10 ** 9).to_bytes(4, "little") + b"x" * 8
        self.assertIsNone(decode_log_line(
            "Program data: " + base64.b64encode(payload).decode()))


if __name__ == "__main__":
    unittest.main()
