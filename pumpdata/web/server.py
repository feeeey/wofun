"""A tiny read-only dashboard over the collected data.

Deliberately stdlib-only: this is a research console you run on localhost, and
adding a web framework plus a JS build step to look at a DuckDB table is how
research projects turn into maintenance projects.

Everything served here is DERIVED. The server never writes, so it can never
corrupt the raw log, and you can kill it mid-request without consequence.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from ..config import DB_PATH

STATIC = Path(__file__).parent / "static"
_CACHE: dict[str, tuple[float, object]] = {}
_LOCK = threading.Lock()


def cached(key: str, ttl: float, fn):
    with _LOCK:
        hit = _CACHE.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
    val = fn()
    with _LOCK:
        _CACHE[key] = (time.time(), val)
    return val


def _con(db_path):
    from ..load import connect
    return connect(db_path, read_only=True)


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables").fetchall()}


# ----------------------------------------------------------------- queries --

def api_overview(db_path) -> dict:
    con = _con(db_path)
    try:
        t = _tables(con)
        out: dict = {"has_pump": "tokens" in t, "has_panel": "gmgn_panel" in t}
        if "trades" in t:
            row = con.execute("""
                SELECT count(*), count(DISTINCT mint),
                       quantile_cont(recv_ts - block_ts, 0.5),
                       max(recv_ts) - min(recv_ts)
                FROM trades WHERE block_ts > 0
            """).fetchone()
            out["pump"] = {"trades": row[0], "mints": row[1],
                           "lag_median_s": row[2], "span_s": row[3]}
        if "ingest_stats" in t:
            ok, bad = con.execute(
                "SELECT COALESCE(sum(ok_tx),0), COALESCE(sum(failed_tx),0) "
                "FROM ingest_stats").fetchone()
            out["pump_tx"] = {"ok": ok, "failed": bad,
                              "fail_rate": (bad / (ok + bad)) if (ok + bad) else None}
        if "tokens" in t:
            row = con.execute("""
                SELECT count(*) FILTER (WHERE has_create),
                       count(*) FILTER (WHERE has_create AND graduated)
                FROM tokens""").fetchone()
            out["pump_funnel"] = {"launches": row[0], "graduated": row[1],
                                  "grad_rate": (row[1] / row[0]) if row[0] else None}
        if "gmgn_panel" in t:
            row = con.execute("""
                SELECT count(*), count(DISTINCT poll_id), count(DISTINCT address),
                       max(recv_ts) FROM gmgn_panel""").fetchone()
            out["panel"] = {"rows": row[0], "snapshots": row[1],
                            "tokens": row[2], "last_ts": row[3]}
            out["chains"] = [r[0] for r in con.execute(
                "SELECT DISTINCT chain FROM gmgn_panel ORDER BY 1").fetchall()]
        return out
    finally:
        con.close()


def api_tokens(db_path, chain="sol", tf="1h", limit=100) -> list[dict]:
    con = _con(db_path)
    try:
        if "gmgn_panel" not in _tables(con):
            return []
        last = con.execute(
            "SELECT max(poll_id) FROM gmgn_panel WHERE chain = ? AND tf = ?",
            [chain, tf]).fetchone()[0]
        if last is None:
            return []
        rows = con.execute("""
            WITH latest AS (
                SELECT * FROM gmgn_panel
                WHERE chain = ? AND tf = ? AND poll_id = ?
            ),
            hist AS (
                SELECT address, list(price ORDER BY poll_id) AS spark
                FROM gmgn_panel
                WHERE chain = ? AND tf = ? AND poll_id > ? - 40
                GROUP BY address
            )
            SELECT l.address, l.symbol, l.name, l.price, l.chg_1m, l.chg_5m,
                   l.chg_1h, l.volume, l.liquidity, l.market_cap, l.swaps,
                   l.buys, l.sells, l.holder_count, l.top_10_holder_rate,
                   l.rug_ratio, l.smart_degen_count, l.renowned_count,
                   l.buy_tax, l.sell_tax, l.is_honeypot, l.insider_hold_rate,
                   l.sniper_count, l.creation_timestamp, l.recv_ts, h.spark
            FROM latest l LEFT JOIN hist h USING (address)
            ORDER BY l.rank_pos LIMIT ?
        """, [chain, tf, last, chain, tf, last, limit]).fetchall()
        cols = ["address", "symbol", "name", "price", "chg_1m", "chg_5m",
                "chg_1h", "volume", "liquidity", "market_cap", "swaps", "buys",
                "sells", "holder_count", "top_10_holder_rate", "rug_ratio",
                "smart_degen_count", "renowned_count", "buy_tax", "sell_tax",
                "is_honeypot", "insider_hold_rate", "sniper_count",
                "creation_timestamp", "recv_ts", "spark"]
        return [dict(zip(cols, r)) for r in rows]
    finally:
        con.close()


def api_signals(db_path, tf="1h", horizon=5, k=10) -> dict:
    """Score the most recent snapshot with a model fit only on earlier polls."""
    from ..model import features as F, train as T
    con = _con(db_path)
    try:
        if "gmgn_panel" not in _tables(con):
            return {"error": "no panel"}
        df = F.prepare(con, tf=tf, horizon=horizon, exec_lag=1)
    finally:
        con.close()
    if df.empty:
        return {"error": "empty panel"}

    scored, out = T.run(df, scorer="gbm", horizon=horizon, k=k)
    summary = out.get("summary") if isinstance(out, dict) else None
    if "error" in out:
        # Not enough history to validate yet -- fall back to the unfitted rule.
        latest = df[df["poll_id"] == df["poll_id"].max()].copy()
        latest["score"] = T._momentum_score(latest)
        note = ("not enough snapshots for walk-forward validation yet; "
                "showing the unfitted momentum rule")
        summary = None
    else:
        latest = scored[scored["poll_id"] == scored["poll_id"].max()].copy()
        note = "out-of-sample GBM scores"

    latest = latest.dropna(subset=["score"]).nlargest(k, "score")
    cols = ["chain", "address", "symbol", "score", "price", "chg_5m", "chg_1h",
            "liquidity", "volume", "market_cap"]
    recs = latest[[c for c in cols if c in latest.columns]].to_dict("records")
    return {"note": note, "summary": summary, "signals": recs}


def api_paper(db_path, tf="1h", horizon=5, k=5, capital=1000.0) -> dict:
    from ..model import features as F, train as T
    from ..paper import engine as E
    from ..paper.costs import PRESETS
    con = _con(db_path)
    try:
        if "gmgn_panel" not in _tables(con):
            return {"error": "no panel"}
        df = F.prepare(con, tf=tf, horizon=horizon, exec_lag=1)
    finally:
        con.close()
    if df.empty or df["fwd_ret"].notna().sum() < 50:
        return {"error": "not enough labelled rows yet"}

    scored, out = T.run(df, scorer="gbm", horizon=horizon, k=k)
    if "error" in out:
        return {"error": out["error"]}
    sens = E.cost_sensitivity(scored, PRESETS, k=k, horizon=horizon,
                              capital=capital)
    res = E.simulate(scored, k=k, horizon=horizon, capital=capital,
                     cost=PRESETS["retail"])
    chains = E.by_chain(res)
    return {
        "sensitivity": json.loads(sens.to_json(orient="records")),
        "by_chain": (json.loads(chains.reset_index().to_json(orient="records"))
                     if not chains.empty else []),
        "stats": res.stats,
        "equity": json.loads(res.equity.to_json(orient="records"))
        if not res.equity.empty else [],
    }


ROUTES = {
    "/api/overview": lambda db, q: api_overview(db),
    "/api/tokens": lambda db, q: api_tokens(
        db, q.get("chain", ["sol"])[0], q.get("tf", ["1h"])[0],
        int(q.get("limit", ["100"])[0])),
    "/api/signals": lambda db, q: api_signals(
        db, q.get("tf", ["1h"])[0], int(q.get("horizon", ["5"])[0]),
        int(q.get("k", ["10"])[0])),
    "/api/paper": lambda db, q: api_paper(
        db, q.get("tf", ["1h"])[0], int(q.get("horizon", ["5"])[0]),
        int(q.get("k", ["5"])[0]), float(q.get("capital", ["1000"])[0])),
}
TTL = {"/api/overview": 10, "/api/tokens": 10, "/api/signals": 60, "/api/paper": 120}


class Handler(BaseHTTPRequestHandler):
    db_path = DB_PATH
    server_version = "pumpdata"

    def log_message(self, fmt, *args):        # keep the console readable
        pass

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def do_GET(self):
        url = urlparse(self.path)
        path, query = url.path, parse_qs(url.query)

        if path in ROUTES:
            try:
                key = path + "?" + url.query
                data = cached(key, TTL.get(path, 15),
                              lambda: ROUTES[path](self.db_path, query))
                body = json.dumps(data, default=str).encode()
                return self._send(200, body, "application/json")
            except Exception:
                tb = traceback.format_exc()
                return self._send(500, json.dumps({"error": tb[-800:]}).encode(),
                                  "application/json")

        name = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (STATIC / name).resolve()
        if not str(target).startswith(str(STATIC.resolve())) or not target.is_file():
            return self._send(404, b"not found", "text/plain")
        ctype = {".html": "text/html; charset=utf-8", ".css": "text/css",
                 ".js": "application/javascript"}.get(target.suffix, "text/plain")
        return self._send(200, target.read_bytes(), ctype)


def serve(host: str = "127.0.0.1", port: int = 8787, db_path=DB_PATH) -> int:
    Handler.db_path = db_path
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"pumpdata console  ->  http://{host}:{port}")
    print("read-only; Ctrl-C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
    return 0
