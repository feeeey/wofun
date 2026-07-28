"""Panel -> point-in-time feature matrix.

Every feature here is computable from information available at or before the
decision poll. Two rules enforce it:

1. Own-history features use `.shift(+n)` within (chain, address) -- past only.
   `.shift(-n)` is future and appears exactly once in this file, in the label
   builder, where it is supposed to.
2. Cross-sectional ranks are computed within a single (chain, poll_id) group,
   never across polls, so no future snapshot can influence a past rank.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Raw columns pulled straight from a GMGN snapshot (already point-in-time).
SNAPSHOT_FEATURES = [
    "chg_1m", "chg_5m", "chg_1h",
    "top_10_holder_rate", "rug_ratio",
    "smart_degen_count", "renowned_count",
]
# Features we derive. Cross-sectional ranks are built from these plus the above.
DERIVED_FEATURES = [
    "ret_1p", "ret_2p", "ret_4p",
    "log_volume", "log_liquidity", "log_mcap", "log_swaps",
    "turnover", "buy_ratio", "d_holders", "d_swaps",
    "log_age_h", "drawdown_from_high",
]
FEATURES = SNAPSHOT_FEATURES + DERIVED_FEATURES


def load_panel(con, tf: str = "1h") -> pd.DataFrame:
    df = con.execute(
        "SELECT * FROM gmgn_panel WHERE tf = ? ORDER BY poll_id, chain, rank_pos",
        [tf]).df()
    if df.empty:
        return df
    df = df.dropna(subset=["address", "price", "poll_id"])
    df = df[df["price"] > 0]
    # One row per (poll, chain, token). GMGN can repeat a token across ranks.
    return df.drop_duplicates(subset=["poll_id", "chain", "address"], keep="first")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features. Input must be sorted by poll_id within token."""
    if df.empty:
        return df
    df = df.sort_values(["chain", "address", "poll_id"]).copy()
    g = df.groupby(["chain", "address"], sort=False)

    # --- own-history momentum: strictly backward-looking -------------------
    for n in (1, 2, 4):
        prev = g["price"].shift(n)
        df[f"ret_{n}p"] = np.where(prev > 0, df["price"] / prev - 1.0, np.nan)

    df["d_holders"] = df["holder_count"] - g["holder_count"].shift(1)
    df["d_swaps"] = df["swaps"] - g["swaps"].shift(1)

    # --- level features ----------------------------------------------------
    for src, dst in (("volume", "log_volume"), ("liquidity", "log_liquidity"),
                     ("market_cap", "log_mcap"), ("swaps", "log_swaps")):
        df[dst] = np.log1p(df[src].clip(lower=0))

    df["turnover"] = np.where(df["liquidity"] > 0,
                              df["volume"] / df["liquidity"], np.nan)
    tot = (df["buys"].fillna(0) + df["sells"].fillna(0))
    df["buy_ratio"] = np.where(tot > 0, df["buys"] / tot, np.nan)

    age_s = (df["recv_ts"] - df["creation_timestamp"]).clip(lower=0)
    df["log_age_h"] = np.log1p(age_s / 3600.0)

    hi = df["history_highest_market_cap"]
    df["drawdown_from_high"] = np.where(hi > 0, df["market_cap"] / hi - 1.0, np.nan)

    # --- cross-sectional ranks within one snapshot -------------------------
    # Percentile rank inside (chain, poll_id). This is what makes a SOL token
    # and a Robinhood token comparable: absolute volume is not, relative
    # standing among what else was trading at that same instant is.
    for col in SNAPSHOT_FEATURES + DERIVED_FEATURES:
        if col in df.columns:
            df[f"cs_{col}"] = (df.groupby(["chain", "poll_id"], sort=False)[col]
                               .rank(pct=True))
    return df


def _typical_spacing(df: pd.DataFrame) -> float:
    """Median wall-clock seconds between consecutive snapshots."""
    ts = (df[["poll_id", "recv_ts"]].drop_duplicates("poll_id")
          .sort_values("poll_id")["recv_ts"])
    if len(ts) < 3:
        return float("nan")
    return float(ts.diff().median())


def add_labels(df: pd.DataFrame, horizon: int = 5,
               exec_lag: int = 1) -> pd.DataFrame:
    """Forward return with an explicit execution lag.

    Decision uses data through poll p. We buy at the price observed at poll
    p+exec_lag and sell at p+exec_lag+horizon. The lag is not conservatism for
    its own sake -- you physically cannot trade on a snapshot before you have
    received it.

    Rows are only labelled when the token is actually present in BOTH the entry
    and exit snapshots. A token that drops out of the trending list is a
    genuinely missing exit, and pretending otherwise would quietly delete the
    losers -- the exact shape of survivorship bias that makes memecoin
    backtests look wonderful.
    """
    df = df.sort_values(["chain", "address", "poll_id"]).copy()
    g = df.groupby(["chain", "address"], sort=False)

    # poll_id of the rows we shift onto, so we can verify spacing
    entry_poll = g["poll_id"].shift(-exec_lag)
    exit_poll = g["poll_id"].shift(-(exec_lag + horizon))
    entry_px = g["price"].shift(-exec_lag)
    exit_px = g["price"].shift(-(exec_lag + horizon))
    entry_ts = g["recv_ts"].shift(-exec_lag)
    exit_ts = g["recv_ts"].shift(-(exec_lag + horizon))

    # Require the shifted rows to be the polls we actually expect. Without this,
    # a token missing from 20 intermediate snapshots would silently supply a
    # "next" row from an hour later.
    ok = ((entry_poll == df["poll_id"] + exec_lag)
          & (exit_poll == df["poll_id"] + exec_lag + horizon)
          & (entry_px > 0))

    # Consecutive poll_ids are not automatically consecutive in TIME. Stop the
    # collector for an hour and restart it and poll N+1 sits an hour after poll
    # N, so a "5-snapshot hold" silently becomes a 5-hour hold. Measure the
    # normal cadence and reject labels that span an abnormal gap.
    spacing = _typical_spacing(df)
    if spacing and np.isfinite(spacing):
        span = exit_ts - entry_ts
        expected = horizon * spacing
        ok = ok & span.between(expected * 0.5, expected * 2.0)

    df["entry_price"] = np.where(ok, entry_px, np.nan)
    df["exit_price"] = np.where(ok, exit_px, np.nan)
    df["fwd_ret"] = np.where(ok, exit_px / entry_px - 1.0, np.nan)
    df["label_end_poll"] = np.where(ok, exit_poll, np.nan)
    return df


def add_gas(con, df: pd.DataFrame) -> pd.DataFrame:
    """Attach the per-transaction gas cost in USD, point-in-time.

    Joined on (chain, poll_id) rather than taken as a constant: gas is a fixed
    dollar cost, so its impact as a PERCENTAGE swings with both the native
    token's price and position size. Solana quotes fees in SOL and EVM chains
    in wei, and ChainProfile.gas_usd normalises both.
    """
    from ..gmgn.chains import profile
    if df.empty:
        return df
    try:
        gas = con.execute("SELECT * FROM gmgn_gas").df()
    except Exception:
        df["gas_usd"] = np.nan
        df["gas_usd_mev"] = np.nan
        return df
    if gas.empty:
        df["gas_usd"] = np.nan
        df["gas_usd_mev"] = np.nan
        return df

    rows = gas.to_dict("records")
    gas["gas_usd"] = [profile(str(r["chain"])).gas_usd(r, "average", False)
                      for r in rows]
    gas["gas_usd_mev"] = [profile(str(r["chain"])).gas_usd(r, "average", True)
                          for r in rows]
    keep = gas[["chain", "poll_id", "gas_usd", "gas_usd_mev"]]
    out = df.merge(keep, on=["chain", "poll_id"], how="left")

    # Gas is only polled once per snapshot and can be missing for a chain in a
    # given poll; fall back to that chain's median rather than dropping the row
    # or silently charging zero.
    for col in ("gas_usd", "gas_usd_mev"):
        med = out.groupby("chain")[col].transform("median")
        out[col] = out[col].fillna(med)
    return out


def prepare(con, tf: str = "1h", horizon: int = 5, exec_lag: int = 1,
            min_liquidity: float = 1000.0, with_gas: bool = True) -> pd.DataFrame:
    df = load_panel(con, tf)
    if df.empty:
        return df
    df = build_features(df)
    df = add_labels(df, horizon=horizon, exec_lag=exec_lag)
    if with_gas:
        df = add_gas(con, df)
    if min_liquidity:
        # Filter on liquidity observed at DECISION time, not at exit.
        df = df[df["liquidity"].fillna(0) >= min_liquidity]
    return df


def feature_columns(df: pd.DataFrame, cross_sectional: bool = True) -> list[str]:
    cols = [f"cs_{c}" for c in FEATURES] if cross_sectional else list(FEATURES)
    return [c for c in cols if c in df.columns]
