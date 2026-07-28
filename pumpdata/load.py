"""Raw JSONL -> DuckDB. The database is derived and disposable; if you ever
have to choose, keep the raw files and throw the database away.

`tokens` is the workhorse table: one row per mint. Note `has_create` -- mints
whose creation we never saw (because the collector started mid-life) are
LEFT-TRUNCATED. Any statistic about lifetime, time-to-peak or early-window
behaviour must exclude them, or it will be biased toward tokens that happened
to be alive when you pressed start.
"""
from __future__ import annotations

import glob as _glob
import os
from pathlib import Path

import duckdb

from .config import RAW_DIR, DB_PATH, SLOT_SECONDS

SCHEMA = """
CREATE TABLE IF NOT EXISTS ingested (
    path VARCHAR PRIMARY KEY, size BIGINT, mtime DOUBLE, rows BIGINT
);
CREATE TABLE IF NOT EXISTS creates (
    signature VARCHAR, slot BIGINT, block_ts BIGINT, recv_ts DOUBLE,
    mint VARCHAR, name VARCHAR, symbol VARCHAR, uri VARCHAR,
    bonding_curve VARCHAR, creator VARCHAR, program VARCHAR
);
CREATE TABLE IF NOT EXISTS trades (
    signature VARCHAR, slot BIGINT, block_ts BIGINT, recv_ts DOUBLE,
    mint VARCHAR, trader VARCHAR, is_buy BOOLEAN,
    sol DOUBLE, tokens DOUBLE, v_sol DOUBLE, v_tok DOUBLE,
    price DOUBLE, exec_price DOUBLE, program VARCHAR
);
CREATE TABLE IF NOT EXISTS completes (
    signature VARCHAR, slot BIGINT, block_ts BIGINT, recv_ts DOUBLE,
    mint VARCHAR, bonding_curve VARCHAR
);
CREATE TABLE IF NOT EXISTS ingest_stats (
    recv_ts DOUBLE, window_s DOUBLE, ok_tx BIGINT, failed_tx BIGINT, slot BIGINT
);
CREATE TABLE IF NOT EXISTS coverage_gaps (
    recv_ts DOUBLE, kind VARCHAR, seconds DOUBLE, error VARCHAR
);
"""


def _sql_list(paths) -> str:
    """DuckDB refuses prepared parameters inside CREATE VIEW, so inline them."""
    return "[" + ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths) + "]"


def tune(con, db_path: Path = DB_PATH) -> None:
    """Keep DuckDB inside a small machine's budget.

    By default DuckDB claims ~80% of total RAM, which on a 2 GB box is more
    than is actually free, and a full JSON re-extraction then dies with OOM
    halfway through a rebuild. Cap it, cut thread-local buffers, drop
    insertion-order bookkeeping (we always sort explicitly), and give it a spill
    directory so large joins degrade to slow instead of fatal.
    """
    tmp = Path(db_path).parent / "duckdb_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for pragma in (f"SET memory_limit='{os.environ.get('PUMPDATA_DUCKDB_MEM', '512MB')}'",
                   "SET threads=2",
                   "SET preserve_insertion_order=false",
                   f"SET temp_directory='{tmp}'",
                   "SET max_temp_directory_size='8GB'"):
        try:
            con.execute(pragma)
        except Exception:
            pass          # older/newer DuckDB may not know every knob


def connect(db_path: Path = DB_PATH, read_only: bool = False):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=read_only)
    tune(con, db_path)
    if not read_only:
        con.execute(SCHEMA)
    return con


def _pending_files(con, raw_dir: Path, rebuild: bool) -> list[str]:
    files = sorted(_glob.glob(str(Path(raw_dir) / "events-*.jsonl")))
    if rebuild:
        return files
    known = {r[0]: (r[1], r[2]) for r in con.execute(
        "SELECT path, size, mtime FROM ingested").fetchall()}
    out = []
    for f in files:
        st = os.stat(f)
        prev = known.get(f)
        if prev is None or prev[0] != st.st_size or abs(prev[1] - st.st_mtime) > 1e-6:
            out.append(f)
    return out


def load(raw_dir: Path = RAW_DIR, db_path: Path = DB_PATH,
         rebuild: bool = False, verbose: bool = True) -> dict:
    con = connect(db_path)
    # `tokens` is derived, so its absence -- not the manifest -- is the real
    # signal that work is outstanding. An interrupted rebuild otherwise leaves
    # the manifest claiming everything is loaded while the table is gone.
    if not con.execute("SELECT count(*) FROM information_schema.tables "
                       "WHERE table_name = 'tokens'").fetchone()[0]:
        rebuild = True

    files = _pending_files(con, raw_dir, rebuild)
    if not files:
        if verbose:
            print("nothing new to load")
        return {"files": 0}

    if rebuild:
        for t in ("creates", "trades", "completes", "ingest_stats",
                  "coverage_gaps", "ingested"):
            con.execute(f"DELETE FROM {t}")
    else:
        # Re-reading a file we partially ingested would duplicate rows, so drop
        # its previous contribution first. Cheap because raw is the truth.
        for f in files:
            con.execute("DELETE FROM ingested WHERE path = ?", [f])

    if verbose:
        print(f"loading {len(files)} raw file(s)...")

    con.execute("DROP VIEW IF EXISTS _raw")
    con.execute(f"""
        CREATE VIEW _raw AS
        SELECT * FROM read_json(
            {_sql_list(files)}, format='newline_delimited', union_by_name=true,
            ignore_errors=true, maximum_object_size=8000000
        )
    """)

    cols = {c[0] for c in con.execute("DESCRIBE _raw").fetchall()}

    def col(name, typ="VARCHAR", default="NULL"):
        return f'"{name}"' if name in cols else f"CAST({default} AS {typ})"

    con.execute(f"""
        INSERT INTO creates
        SELECT {col('signature')}, {col('slot','BIGINT')}, {col('block_ts','BIGINT')},
               {col('recv_ts','DOUBLE')}, {col('mint')}, {col('name')}, {col('symbol')},
               {col('uri')}, {col('bonding_curve')}, {col('creator')}, {col('program')}
        FROM _raw WHERE kind = 'create'
    """)
    con.execute(f"""
        INSERT INTO trades
        SELECT {col('signature')}, {col('slot','BIGINT')}, {col('block_ts','BIGINT')},
               {col('recv_ts','DOUBLE')}, {col('mint')}, {col('user')},
               {col('is_buy','BOOLEAN')}, {col('sol','DOUBLE')}, {col('tokens','DOUBLE')},
               {col('v_sol','DOUBLE')}, {col('v_tok','DOUBLE')}, {col('price','DOUBLE')},
               {col('exec_price','DOUBLE')}, {col('program')}
        FROM _raw WHERE kind = 'trade'
    """)
    con.execute(f"""
        INSERT INTO completes
        SELECT {col('signature')}, {col('slot','BIGINT')}, {col('block_ts','BIGINT')},
               {col('recv_ts','DOUBLE')}, {col('mint')}, {col('bonding_curve')}
        FROM _raw WHERE kind = 'complete'
    """)
    con.execute(f"""
        INSERT INTO ingest_stats
        SELECT {col('recv_ts','DOUBLE')}, {col('window_s','DOUBLE')},
               {col('ok_tx','BIGINT')}, {col('failed_tx','BIGINT')}, {col('slot','BIGINT')}
        FROM _raw WHERE kind = 'stats'
    """)
    con.execute(f"""
        INSERT INTO coverage_gaps
        SELECT {col('recv_ts','DOUBLE')}, kind, {col('seconds','DOUBLE')},
               {col('error')}
        FROM _raw WHERE kind IN ('gap', 'disconnect', 'rpc_error')
    """)

    for f in files:
        st = os.stat(f)
        n = con.execute(
            f"SELECT count(*) FROM read_json({_sql_list([f])},"
            " format='newline_delimited', union_by_name=true,"
            " ignore_errors=true)").fetchone()[0]
        con.execute("INSERT INTO ingested VALUES (?,?,?,?)",
                    [f, st.st_size, st.st_mtime, n])

    _build_tokens(con)

    summary = {
        "files": len(files),
        "creates": con.execute("SELECT count(*) FROM creates").fetchone()[0],
        "trades": con.execute("SELECT count(*) FROM trades").fetchone()[0],
        "completes": con.execute("SELECT count(*) FROM completes").fetchone()[0],
        "tokens": con.execute("SELECT count(*) FROM tokens").fetchone()[0],
    }
    if verbose:
        for k, v in summary.items():
            print(f"  {k:<10s} {v}")
    con.close()
    return summary


def _build_tokens(con) -> None:
    """One row per mint. Always rebuilt in full -- it is pure derivation."""
    con.execute(f"""
    CREATE OR REPLACE TABLE tokens AS
    WITH agg AS (
        SELECT mint,
               count(*)                             AS n_trades,
               count(DISTINCT trader)               AS n_traders,
               sum(CASE WHEN is_buy THEN 1 ELSE 0 END)      AS n_buys,
               sum(CASE WHEN NOT is_buy THEN 1 ELSE 0 END)  AS n_sells,
               sum(CASE WHEN is_buy THEN sol ELSE 0 END)    AS buy_sol,
               sum(CASE WHEN NOT is_buy THEN sol ELSE 0 END) AS sell_sol,
               min(slot)                            AS first_trade_slot,
               max(slot)                            AS last_trade_slot,
               min(block_ts)                        AS first_trade_ts,
               max(block_ts)                        AS last_trade_ts,
               max(price)                           AS peak_price,
               arg_max(slot, price)                 AS peak_slot,
               arg_max(price, slot)                 AS last_price,
               arg_min(price, slot)                 AS first_price,
               max(v_sol)                           AS peak_v_sol
        FROM trades GROUP BY mint
    )
    SELECT
        COALESCE(c.mint, a.mint)                    AS mint,
        c.mint IS NOT NULL                          AS has_create,
        c.name, c.symbol, c.creator,
        c.slot                                      AS create_slot,
        c.block_ts                                  AS create_ts,
        c.recv_ts                                   AS create_recv_ts,
        cp.mint IS NOT NULL                         AS graduated,
        cp.slot                                     AS complete_slot,
        COALESCE(a.n_trades, 0)                     AS n_trades,
        COALESCE(a.n_traders, 0)                    AS n_traders,
        a.n_buys, a.n_sells, a.buy_sol, a.sell_sol,
        a.first_trade_slot, a.last_trade_slot,
        a.first_trade_ts, a.last_trade_ts,
        a.first_price, a.peak_price, a.last_price, a.peak_slot, a.peak_v_sol,
        -- slot deltas are the fine clock: block_ts only has 1s resolution,
        -- which is useless across a token's first minute.
        (a.last_trade_slot - c.slot) * {SLOT_SECONDS}  AS lifetime_s,
        (a.peak_slot       - c.slot) * {SLOT_SECONDS}  AS time_to_peak_s,
        CASE WHEN a.first_price > 0
             THEN a.peak_price / a.first_price END     AS peak_multiple
    FROM creates c
    FULL OUTER JOIN agg a USING (mint)
    LEFT JOIN (SELECT DISTINCT mint, slot FROM completes) cp USING (mint)
    """)
