"""Snapshot-driven paper trading.

At every poll the model ranks the tradeable universe, we buy the top K, hold
`horizon` polls, and sell. Because holds overlap, capital is split across
`horizon` concurrent cohorts -- deploying the full balance every poll would
silently assume `horizon` times more capital than you have.

Nothing here is allowed to see a price it could not have traded at: entry and
exit prices come from `features.add_labels`, which already applied the
execution lag.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .costs import CostModel


@dataclass
class Result:
    trades: pd.DataFrame
    equity: pd.DataFrame
    stats: dict = field(default_factory=dict)


def apply_vetoes(df: pd.DataFrame, rules=None) -> tuple[pd.DataFrame, pd.Series]:
    """Drop untradeable tokens BEFORE ranking, and say why.

    These are hard vetoes, not features. A honeypot does not have a poor
    expected return -- it has an unrealisable one, and no amount of predicted
    alpha compensates for being unable to sell. Chain decides which gates even
    apply: honeypot and transfer tax are EVM concepts, mint/freeze authority is
    a Solana one.
    """
    from ..gmgn.chains import veto_reasons
    if df.empty:
        return df, pd.Series(dtype=int)
    reasons = [veto_reasons(r, rules) for r in df.to_dict("records")]
    counts: dict[str, int] = {}
    for rs in reasons:
        for r in rs:
            counts[r] = counts.get(r, 0) + 1
    ok = np.array([len(r) == 0 for r in reasons])
    return df[ok], pd.Series(counts, dtype=int).sort_values(ascending=False)


def simulate(df: pd.DataFrame, score_col: str = "score", k: int = 5,
             horizon: int = 5, capital: float = 1_000.0,
             cost: CostModel | None = None,
             min_score: float | None = None,
             chain_aware: bool = True, use_vetoes: bool = False,
             rules=None) -> Result:
    cost = cost or CostModel()
    usable = df.dropna(subset=[score_col, "fwd_ret", "entry_price", "exit_price"])
    vetoed = pd.Series(dtype=int)
    if use_vetoes:
        usable, vetoed = apply_vetoes(usable, rules)
    if usable.empty:
        return Result(pd.DataFrame(), pd.DataFrame(), {"n_trades": 0})

    # capital split across overlapping cohorts, then across k names
    per_cohort = capital / max(horizon, 1)
    per_name = per_cohort / max(k, 1)

    picks = []
    for poll, grp in usable.groupby("poll_id", sort=True):
        g = grp
        if min_score is not None:
            g = g[g[score_col] >= min_score]
        if g.empty:
            continue
        picks.append(g.nlargest(min(k, len(g)), score_col))
    if not picks:
        return Result(pd.DataFrame(), pd.DataFrame(), {"n_trades": 0})

    t = pd.concat(picks, ignore_index=True)
    t["notional"] = per_name
    if chain_aware and "chain" in t.columns:
        gas_col = "gas_usd_mev" if cost.use_mev_tip else "gas_usd"
        t["cost_frac"] = cost.round_trip_rows(
            t["notional"].to_numpy(),
            t["liquidity"].fillna(0).to_numpy(),
            t["chain"].to_numpy(),
            t["buy_tax"].to_numpy() if "buy_tax" in t.columns else 0.0,
            t["sell_tax"].to_numpy() if "sell_tax" in t.columns else 0.0,
            t[gas_col].to_numpy() if gas_col in t.columns else None)
    else:
        t["cost_frac"] = cost.round_trip(t["notional"].to_numpy(),
                                         t["liquidity"].fillna(0).to_numpy())
    t["gross_ret"] = t["fwd_ret"]
    t["net_ret"] = t["gross_ret"] - t["cost_frac"]
    t["gross_pnl"] = t["gross_ret"] * t["notional"]
    t["net_pnl"] = t["net_ret"] * t["notional"]
    t["exit_poll"] = t["label_end_poll"].fillna(t["poll_id"]).astype(int)

    # equity is credited when a position CLOSES, not when it opens
    closed = t.groupby("exit_poll")[["net_pnl", "gross_pnl"]].sum().sort_index()
    eq = closed.cumsum()
    eq["equity"] = capital + eq["net_pnl"]
    eq["gross_equity"] = capital + eq["gross_pnl"]
    eq = eq.reset_index().rename(columns={"exit_poll": "poll_id"})

    stats = _stats(t, eq, capital, k, horizon)
    if len(vetoed):
        stats["vetoed"] = vetoed.to_dict()
    return Result(t, eq, stats)


def by_chain(res: Result) -> pd.DataFrame:
    """Per-chain breakdown. The aggregate hides the thing you most need to see:
    whether one chain is subsidising another, and whether the chain with the
    best gross returns still wins after its own tax and gas."""
    t = res.trades
    if t.empty or "chain" not in t.columns:
        return pd.DataFrame()
    g = t.groupby("chain")
    out = pd.DataFrame({
        "n_trades": g.size(),
        "gross_ret": g["gross_ret"].mean(),
        "cost": g["cost_frac"].mean(),
        "net_ret": g["net_ret"].mean(),
        "median_net": g["net_ret"].median(),
        "win_rate_net": g["net_ret"].apply(lambda s: float((s > 0).mean())),
        "net_pnl": g["net_pnl"].sum(),
        "median_liq": g["liquidity"].median(),
    })
    if "buy_tax" in t.columns:
        out["avg_tax"] = g.apply(
            lambda d: float(np.nan_to_num(d["buy_tax"].astype(float), nan=0.0).mean()
                            + np.nan_to_num(d["sell_tax"].astype(float), nan=0.0).mean()),
            include_groups=False)
    return out.sort_values("net_pnl", ascending=False)


def _stats(t: pd.DataFrame, eq: pd.DataFrame, capital: float,
           k: int, horizon: int) -> dict:
    net = t["net_ret"].to_numpy()
    gross = t["gross_ret"].to_numpy()
    n = len(t)
    ret_std = net.std(ddof=1) if n > 1 else np.nan
    s = {
        "n_trades": int(n),
        "k": k,
        "horizon_polls": horizon,
        "win_rate_gross": float((gross > 0).mean()),
        "win_rate_net": float((net > 0).mean()),
        "mean_gross_ret": float(gross.mean()),
        "mean_net_ret": float(net.mean()),
        "median_net_ret": float(np.median(net)),
        "mean_cost_frac": float(t["cost_frac"].mean()),
        "total_net_pnl": float(t["net_pnl"].sum()),
        "total_gross_pnl": float(t["gross_pnl"].sum()),
        "return_on_capital": float(t["net_pnl"].sum() / capital),
        # per-trade Sharpe-like ratio; NOT annualised, deliberately
        "per_trade_ir": float(net.mean() / ret_std) if ret_std and ret_std > 0 else np.nan,
    }
    # Trade-level statistics lie here. Positions opened in the same snapshot
    # share market-wide moves, and with a multi-poll hold the cohorts overlap,
    # so 90 "independent" trades may be 18 independent bets wearing a disguise.
    # Aggregate to one observation per entry snapshot before testing anything.
    per_snap = t.groupby("poll_id")["net_ret"].mean()
    s["n_independent_periods"] = int(len(per_snap))
    if len(per_snap) > 1:
        se = per_snap.std(ddof=1) / np.sqrt(len(per_snap))
        s["snap_mean_net_ret"] = float(per_snap.mean())
        s["snap_tstat"] = float(per_snap.mean() / se) if se > 0 else np.nan
        s["snap_significant_5pct"] = bool(abs(s["snap_tstat"]) > 1.96)
        s["snap_win_rate"] = float((per_snap > 0).mean())

    if not eq.empty:
        curve = eq["equity"].to_numpy()
        peak = np.maximum.accumulate(curve)
        s["max_drawdown"] = float(np.min((curve - peak) / peak)) if len(curve) else np.nan
        s["final_equity"] = float(curve[-1])
    # The number that decides everything: how much gross edge did costs eat?
    s["edge_eaten_by_costs"] = (
        float(s["mean_cost_frac"] / s["mean_gross_ret"])
        if s["mean_gross_ret"] > 0 else float("inf"))
    return s


def cost_sensitivity(df: pd.DataFrame, presets: dict[str, CostModel],
                     **kw) -> pd.DataFrame:
    """Same signal, different cost assumptions.

    Run this before believing any backtest. If the strategy is only profitable
    under `frictionless`, you have not found an edge -- you have found the
    difference between zero costs and real ones.
    """
    rows = []
    for name, cm in presets.items():
        res = simulate(df, cost=cm, **kw)
        rows.append({"preset": name, "fee_bps": cm.fee_bps,
                     "impact_coef": cm.impact_coef,
                     "slippage_bps": cm.slippage_bps, **res.stats})
    return pd.DataFrame(rows)


def breakeven_notional(liquidity: float, gross_edge: float,
                       cost: CostModel) -> float:
    """Largest position where expected gross edge still covers the round trip.

    Solves gross_edge = fees + 2*coef*notional/liquidity for notional. This is
    your strategy's capacity, and on memecoin liquidity it is usually a
    humbling number.
    """
    fees = (cost.fee_bps + cost.slippage_bps) / 10_000.0
    if gross_edge <= fees or cost.impact_coef <= 0:
        return 0.0
    return (gross_edge - fees) * max(liquidity, 1.0) / (2.0 * cost.impact_coef)
