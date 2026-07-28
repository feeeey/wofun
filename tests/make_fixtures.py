"""Regenerate tests/fixtures.json from a raw collector log.

    python3 -m tests.make_fixtures data/raw/events-YYYYMMDDHH.jsonl

Run this after a pump.fun program upgrade so the fixtures reflect the current
event layout. Capture from real data -- never transcribe base64 by hand.
"""
import base64
import json
import sys
from pathlib import Path

WANT = ("trade", "create", "complete")
# Volatile per-observation fields; not a property of the encoded event.
SKIP = ("recv_ts", "slot", "signature", "program")


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    out = {}
    with open(argv[1], encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            kind = rec.get("kind")
            if kind in WANT and kind not in out and "raw_b64" in rec:
                base64.b64decode(rec["raw_b64"], validate=True)   # must be strict-clean
                out[kind] = {k: v for k, v in rec.items() if k not in SKIP}
            if len(out) == len(WANT):
                break
    missing = set(WANT) - set(out)
    if missing:
        print(f"warning: no sample found for {sorted(missing)} "
              "(complete events are rare -- collect longer)", file=sys.stderr)
    path = Path(__file__).parent / "fixtures.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(f"wrote {path} with {sorted(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
