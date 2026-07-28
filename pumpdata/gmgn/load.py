"""GMGN snapshots -> a tidy point-in-time panel in DuckDB.

`token` is read as JSON rather than an inferred STRUCT on purpose: GMGN returns
different key sets per chain (EVM chains carry `is_honeypot`, SOL carries
`renounced_mint`, Robinhood carries neither), and a struct schema inferred from
whichever file loaded first would drop columns silently on the others.
"""
from __future__ import annotations

import glob as _glob
import os
from pathlib import Path

import duckdb

from ..config import GMGN_RAW_DIR, DB_PATH
from ..load import tune as _tune

# name in table  ->  key in GMGN's token object
NUMERIC = {
    "price": "price",
    "chg_1m": "price_change_percent1m",
    "chg_5m": "price_change_percent5m",
    "chg_1h": "price_change_percent1h",
    "chg_window": "price_change_percent",
    "volume": "volume",
    "liquidity": "liquidity",
    "market_cap": "market_cap",
    "total_supply": "total_supply",
    "initial_liquidity": "initial_liquidity",
    "history_highest_market_cap": "history_highest_market_cap",
    "swaps": "swaps",
    "buys": "buys",
    "sells": "sells",
    "holder_count": "holder_count",
    "top_10_holder_rate": "top_10_holder_rate",
    "rug_ratio": "rug_ratio",
    "smart_degen_count": "smart_degen_count",
    "renowned_count": "renowned_count",
    "hot_level": "hot_level",
    # `trending` calls this `bundler_rate`; only `trenches` uses the longer
    # name. Reading the wrong one returns NULL for every panel row, silently.
    "bundler_rate": "bundler_rate",
    "rat_trader_rate": "rat_trader_amount_rate",
    "open_timestamp": "open_timestamp",
    "creation_timestamp": "creation_timestamp",

    # ---- chain-specific execution costs --------------------------------
    # EVM transfer taxes. Absent (and meaningless) on Solana, but on BSC they
    # routinely run 3% each way, which dwarfs gas and every other fee.
    # GMGN returns these as strings in `trending` and floats in `trenches`;
    # TRY_CAST copes with both.
    "buy_tax": "buy_tax",
    "sell_tax": "sell_tax",
    "total_buy_tax": "total_buy_tax",
    "total_sell_tax": "total_sell_tax",

    # ---- risk / manipulation -------------------------------------------
    "sniper_count": "sniper_count",
    "top70_sniper_hold_rate": "top70_sniper_hold_rate",
    "dev_team_hold_rate": "dev_team_hold_rate",
    "insider_hold_rate": "suspected_insider_hold_rate",
    "creator_balance_rate": "creator_balance_rate",
    "burn_ratio": "burn_ratio",
}

# Boolean-ish fields. GMGN encodes these three different ways depending on the
# field and endpoint (bool, 0/1, 'yes'/'no'), so they are stored as text and
# interpreted by chains._truthy rather than cast at load time.
TEXT = {
    "address": "address", "symbol": "symbol", "name": "name",
    "creator": "creator",
    "creator_token_status": "creator_token_status",
    "is_honeypot": "is_honeypot",
    "is_wash_trading": "is_wash_trading",
    "is_renounced": "is_renounced",
    "owner_renounced": "owner_renounced",
    "renounced_mint": "renounced_mint",
    "renounced_freeze_account": "renounced_freeze_account",
    "burn_status": "burn_status",
}

# Gas snapshot fields. EVM chains populate the wei-denominated columns and
# leave auto/auto_mev null; Solana does the reverse. Both carry
# native_token_usd_price, which is what makes them comparable in dollars.
GAS = {
    "native_usd": "native_token_usd_price",
    "suggest_base_fee": "suggest_base_fee",
    "gas_high": "high", "gas_average": "average", "gas_low": "low",
    "high_prio_fee": "high_prio_fee",
    "average_prio_fee": "average_prio_fee",
    "low_prio_fee": "low_prio_fee",
    "auto": "auto", "auto_mev": "auto_mev",
    "last_block": "last_block",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS gmgn_ingested (
    path VARCHAR PRIMARY KEY, size BIGINT, mtime DOUBLE, rows BIGINT
);
"""


def _sql_list(paths) -> str:
    return "[" + ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths) + "]"


def _pending(con, raw_dir: Path, rebuild: bool) -> list[str]:
    """Return ALL raw files if anything changed, otherwise nothing.

    This loader rebuilds its tables with CREATE OR REPLACE, and the panel's
    `poll_id` is a dense_rank over recv_ts across the whole history. Both are
    inherently global: feeding in only the newly-appended file would replace
    the entire panel with just that file's rows and restart the sequence at 1.
    That is exactly what happened once -- 55 snapshots silently became 5.

    So the manifest is used only to decide WHETHER to rebuild, never to
    narrow WHAT is rebuilt from.
    """
    files = sorted(_glob.glob(str(Path(raw_dir) / "events-*.jsonl")))
    if rebuild or not files:
        return files
    known = {r[0]: (r[1], r[2]) for r in
             con.execute("SELECT path, size, mtime FROM gmgn_ingested").fetchall()}
    for f in files:
        st = os.stat(f)
        prev = known.get(f)
        if prev is None or prev[0] != st.st_size or abs(prev[1] - st.st_mtime) > 1e-6:
            return files          # something moved -> rebuild from everything
    return []


def load_panel(raw_dir: Path = GMGN_RAW_DIR, db_path: Path = DB_PATH,
               rebuild: bool = False, verbose: bool = True) -> dict:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    _tune(con, db_path)
    con.execute(SCHEMA)

    # The manifest and the derived tables can desync: if a rebuild is
    # interrupted after the tables are replaced but before the manifest is
    # written -- or the DB is copied without them -- the incremental check
    # would report "nothing to do" forever while `gmgn_panel` does not exist.
    # Existence of the output is the real precondition, not the manifest.
    derived = {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables").fetchall()}
    if not {"gmgn_panel", "gmgn_trenches", "gmgn_errors", "gmgn_gas"} <= derived:
        rebuild = True

    files = _pending(con, raw_dir, rebuild)
    if not files:
        if verbose:
            print("no new GMGN snapshots to load")
        con.close()
        return {"files": 0}

    # Extract every field in ONE json parse per row. Calling
    # json_extract_string() once per column re-parses the whole document for
    # each of the ~27 fields, which is what exhausted memory on a small box.
    # The list form parses once and returns a VARCHAR[] we then index.
    text_keys, num_keys = list(TEXT), list(NUMERIC)
    paths = ([f"'$.{TEXT[a]}'" for a in text_keys]
             + [f"'$.{NUMERIC[a]}'" for a in num_keys])
    picked = ([f"v[{i + 1}] AS {a}" for i, a in enumerate(text_keys)]
              + [f"TRY_CAST(v[{len(text_keys) + i + 1}] AS DOUBLE) AS {a}"
                 for i, a in enumerate(num_keys)])

    gas_keys = list(GAS)
    gas_paths = ", ".join(f"'$.{GAS[a]}'" for a in gas_keys)
    gas_picked = ", ".join(f"TRY_CAST(gv[{i + 1}] AS DOUBLE) AS {a}"
                           for i, a in enumerate(gas_keys))

    # Materialise ONCE. As a view it would be re-read and re-parsed for every
    # downstream table -- three full passes over the raw log plus a self-join.
    con.execute("DROP TABLE IF EXISTS _stage")
    con.execute(f"""
        CREATE TEMP TABLE _stage AS
        SELECT kind, recv_ts, poll_id, chain, tf, rank_pos, category, error,
               {', '.join(picked)}, {gas_picked}
        FROM (
            SELECT kind, recv_ts, poll_id, chain, "interval" AS tf,
                   "rank" AS rank_pos, category, error,
                   json_extract_string(token, [{', '.join(paths)}]) AS v,
                   json_extract_string(gas, [{gas_paths}]) AS gv
            FROM read_json(
                {_sql_list(files)}, format='newline_delimited',
                ignore_errors=true,
                columns={{kind:'VARCHAR', recv_ts:'DOUBLE', poll_id:'BIGINT',
                         chain:'VARCHAR', "interval":'VARCHAR', "rank":'BIGINT',
                         category:'VARCHAR', token:'JSON', gas:'JSON',
                         error:'VARCHAR'}}
            )
        )
    """)
    keep = ", ".join(text_keys + num_keys)

    # `poll_id` from the collector restarts at 1 on every run, so two separate
    # sessions collide and two different instants merge into one "snapshot" --
    # which silently corrupts both the cross-sectional ranks and the forward
    # labels. Re-derive a globally monotonic sequence from recv_ts instead, and
    # keep the collector's counter only as provenance. `dense_rank` already
    # gives equal timestamps the same rank, so no DISTINCT + join is needed.
    con.execute(f"""
        CREATE OR REPLACE TABLE gmgn_panel AS
        SELECT dense_rank() OVER (ORDER BY recv_ts) AS poll_id,
               poll_id AS run_poll_id, recv_ts, chain, tf, rank_pos, {keep}
        FROM _stage WHERE kind = 'gmgn_snapshot'
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE gmgn_trenches AS
        SELECT recv_ts, poll_id, chain, category, {keep}
        FROM _stage WHERE kind = 'gmgn_trench'
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE gmgn_gas AS
        SELECT recv_ts, poll_id, chain, {", ".join(gas_keys)}
        FROM _stage WHERE kind = 'gmgn_gas'
    """)
    con.execute("""
        CREATE OR REPLACE TABLE gmgn_errors AS
        SELECT recv_ts, poll_id, chain, tf, error
        FROM _stage WHERE kind = 'gmgn_error'
    """)

    for f in files:
        st = os.stat(f)
        # count from the file on disk, not another JSON re-parse
        with open(f, "rb") as fh:
            n = sum(1 for _ in fh)
        con.execute("DELETE FROM gmgn_ingested WHERE path = ?", [f])
        con.execute("INSERT INTO gmgn_ingested VALUES (?,?,?,?)",
                    [f, st.st_size, st.st_mtime, n])

    summary = {
        "files": len(files),
        "panel_rows": con.execute("SELECT count(*) FROM gmgn_panel").fetchone()[0],
        "snapshots": con.execute(
            "SELECT count(DISTINCT poll_id) FROM gmgn_panel").fetchone()[0],
        "tokens": con.execute(
            "SELECT count(DISTINCT address) FROM gmgn_panel").fetchone()[0],
        "chains": con.execute(
            "SELECT count(DISTINCT chain) FROM gmgn_panel").fetchone()[0],
        "trenches": con.execute("SELECT count(*) FROM gmgn_trenches").fetchone()[0],
        "errors": con.execute("SELECT count(*) FROM gmgn_errors").fetchone()[0],
        "gas_rows": con.execute("SELECT count(*) FROM gmgn_gas").fetchone()[0],
    }
    if verbose:
        for k, v in summary.items():
            print(f"  {k:<12s} {v}")
    con.close()
    return summary
