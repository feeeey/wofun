"""Walk-forward validation with purge and embargo.

Why not KFold / train_test_split(shuffle=True): every row's label spans
`exec_lag + horizon` future polls. If a training row's label window overlaps
the test window, the model has literally seen the test period's prices. Random
splitting on a panel like this leaks in two directions at once -- across time,
and across tokens within the same snapshot (they share market-wide moves).

The protocol:

    |<--- train polls --->|<-- gap -->|<--- test polls --->|
                           purge+embargo

`gap = exec_lag + horizon + embargo`. The first two terms remove overlap
between the last training label and the first test feature. The embargo adds
slack for slow-decaying autocorrelation, which memecoin volume has in bulk.

Training always ends before the test window begins. There is no fold in which
the model sees a later poll than the one it is asked to predict.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass
class Split:
    fold: int
    train_polls: tuple[int, int]     # [lo, hi)
    test_polls: tuple[int, int]      # [lo, hi)
    n_train: int
    n_test: int


def walk_forward(polls: np.ndarray, n_splits: int = 4, horizon: int = 5,
                 exec_lag: int = 1, embargo: int = 2,
                 min_train_polls: int = 10) -> list[tuple[int, int, int, int]]:
    """Expanding-window splits over the poll axis.

    Returns (train_lo, train_hi, test_lo, test_hi) poll boundaries, half-open.
    """
    lo, hi = int(np.min(polls)), int(np.max(polls)) + 1
    gap = exec_lag + horizon + embargo
    span = hi - lo
    usable = span - min_train_polls - gap
    if usable < n_splits:
        n_splits = max(1, usable)
    if usable <= 0:
        return []

    test_width = max(1, usable // n_splits)
    out = []
    for k in range(n_splits):
        test_lo = lo + min_train_polls + gap + k * test_width
        test_hi = min(hi, test_lo + test_width)
        if test_lo >= hi:
            break
        # expanding window: everything from the start up to the purge boundary
        train_hi = test_lo - gap
        if train_hi - lo < min_train_polls:
            continue
        out.append((lo, train_hi, test_lo, test_hi))
    return out


def iter_splits(df: pd.DataFrame, **kw) -> Iterator[tuple[Split, pd.DataFrame, pd.DataFrame]]:
    polls = df["poll_id"].to_numpy()
    for i, (tr_lo, tr_hi, te_lo, te_hi) in enumerate(walk_forward(polls, **kw)):
        train = df[(df["poll_id"] >= tr_lo) & (df["poll_id"] < tr_hi)]
        test = df[(df["poll_id"] >= te_lo) & (df["poll_id"] < te_hi)]
        if train.empty or test.empty:
            continue
        yield (Split(i, (tr_lo, tr_hi), (te_lo, te_hi), len(train), len(test)),
               train, test)


# ------------------------------------------------------------------ metrics --

def spearman_ic(pred: np.ndarray, actual: np.ndarray) -> float:
    m = np.isfinite(pred) & np.isfinite(actual)
    if m.sum() < 10:
        return float("nan")
    p, a = pd.Series(pred[m]).rank(), pd.Series(actual[m]).rank()
    if p.std() == 0 or a.std() == 0:
        return float("nan")
    return float(np.corrcoef(p, a)[0, 1])


def per_poll_ic(df: pd.DataFrame, pred_col: str = "score",
                label_col: str = "fwd_ret") -> pd.Series:
    """IC computed WITHIN each snapshot, then averaged.

    A pooled IC across all rows is flattered by market-wide moves: if
    everything rises together, any feature correlated with 'is currently
    pumping' scores well without ranking anything correctly. Per-snapshot IC
    asks the only question that matters for a cross-sectional strategy -- given
    what was trading right now, did you rank it correctly?
    """
    out = {}
    for poll, grp in df.groupby("poll_id"):
        ic = spearman_ic(grp[pred_col].to_numpy(), grp[label_col].to_numpy())
        if np.isfinite(ic):
            out[poll] = ic
    return pd.Series(out, dtype=float)


def top_k_return(df: pd.DataFrame, k: int = 5, pred_col: str = "score",
                 label_col: str = "fwd_ret") -> pd.Series:
    """Mean gross forward return of the top-k ranked names in each snapshot."""
    out = {}
    for poll, grp in df.groupby("poll_id"):
        g = grp.dropna(subset=[pred_col, label_col])
        if len(g) < k:
            continue
        out[poll] = float(g.nlargest(k, pred_col)[label_col].mean())
    return pd.Series(out, dtype=float)


def summarize(ic: pd.Series, topk: pd.Series, k: int) -> dict:
    d = {
        "n_snapshots": int(len(ic)),
        "ic_mean": float(ic.mean()) if len(ic) else float("nan"),
        "ic_std": float(ic.std()) if len(ic) > 1 else float("nan"),
        "ic_hit": float((ic > 0).mean()) if len(ic) else float("nan"),
    }
    # Information ratio of the IC series: mean/std. Rule of thumb -- a real
    # cross-sectional signal shows a positive mean IC that is small (0.02-0.06)
    # but consistent. A huge mean IC on few snapshots is a bug, not an edge.
    d["ic_ir"] = (d["ic_mean"] / d["ic_std"]) if d["ic_std"] and d["ic_std"] > 0 else float("nan")

    # The number that stops you fooling yourself. With a handful of snapshots
    # the standard error on mean IC is large, so a "good looking" IC can sit
    # well inside the noise. |t| < 2 means you have not shown anything yet --
    # collect more snapshots before believing the ranking above.
    n = d["n_snapshots"]
    se = (d["ic_std"] / math.sqrt(n)) if (n > 1 and d["ic_std"] and d["ic_std"] > 0) else float("nan")
    d["ic_se"] = se
    d["ic_tstat"] = (d["ic_mean"] / se) if se and math.isfinite(se) and se > 0 else float("nan")
    d["significant_5pct"] = bool(abs(d["ic_tstat"]) > 1.96) if math.isfinite(d.get("ic_tstat", float("nan"))) else False

    d[f"top{k}_mean_ret"] = float(topk.mean()) if len(topk) else float("nan")
    d[f"top{k}_hit"] = float((topk > 0).mean()) if len(topk) else float("nan")
    return d
