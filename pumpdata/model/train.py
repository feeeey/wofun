"""Train and honestly evaluate the momentum model.

Three scorers, in increasing order of opacity:

* `momentum` — no learning at all. Literally 追涨杀跌: rank by recent return.
  This is the baseline the ML has to beat. If it does not, the ML is expensive
  noise and the rule is the strategy.
* `logistic` — linear on cross-sectional ranks. You can read the coefficients.
* `gbm`      — gradient boosting. This is the "纯模型下单 / 可解释性不强" one.

Every number reported is out-of-sample under walk-forward with purge+embargo.
Nothing is fit on data that comes after what it predicts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import features as F
from . import validate as V

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    HAVE_SKLEARN = True
except ImportError:                                     # pragma: no cover
    HAVE_SKLEARN = False

MOMENTUM_COMPONENTS = ["cs_ret_1p", "cs_chg_5m", "cs_chg_1h", "cs_turnover"]


def _momentum_score(test: pd.DataFrame, **_) -> np.ndarray:
    """Equal-weight blend of whatever momentum ranks are available.

    No fitting, so there is nothing to overfit and nothing to leak. That is
    precisely why it is the right baseline.
    """
    cols = [c for c in MOMENTUM_COMPONENTS if c in test.columns]
    if not cols:
        return np.full(len(test), np.nan)
    return test[cols].mean(axis=1, skipna=True).to_numpy()


def _fit_predict_gbm(train, test, cols, seed=0):
    y = train["fwd_ret"].to_numpy(dtype=float)
    # Winsorise using TRAIN quantiles only. Computing them on the full panel
    # would leak the test period's tail into the training target.
    lo, hi = np.nanquantile(y, [0.01, 0.99])
    y = np.clip(y, lo, hi)
    m = HistGradientBoostingRegressor(
        max_depth=3, max_iter=150, learning_rate=0.05,
        min_samples_leaf=30, l2_regularization=1.0, random_state=seed)
    m.fit(train[cols].to_numpy(dtype=float), y)
    return m.predict(test[cols].to_numpy(dtype=float))


def _fit_predict_logistic(train, test, cols, seed=0):
    # Impute with TRAIN medians only -- an imputation statistic computed over
    # train+test is a real, and very common, leak.
    med = train[cols].median()
    xtr = train[cols].fillna(med).to_numpy(dtype=float)
    xte = test[cols].fillna(med).to_numpy(dtype=float)
    sc = StandardScaler().fit(xtr)
    ytr = (train["fwd_ret"].to_numpy(dtype=float) > 0).astype(int)
    if len(np.unique(ytr)) < 2:
        return np.full(len(test), np.nan)
    m = LogisticRegression(max_iter=2000, C=0.5, random_state=seed)
    m.fit(sc.transform(xtr), ytr)
    return m.predict_proba(sc.transform(xte))[:, 1]


SCORERS = {
    "momentum": None,                       # handled inline, needs no fit
    "gbm": _fit_predict_gbm,
    "logistic": _fit_predict_logistic,
}


def run(df: pd.DataFrame, scorer: str = "gbm", n_splits: int = 4,
        horizon: int = 5, exec_lag: int = 1, embargo: int = 2,
        min_train_polls: int = 10, k: int = 5,
        cross_sectional: bool = True) -> tuple[pd.DataFrame, dict]:
    """Walk-forward. Returns (out-of-sample scored rows, summary)."""
    if scorer not in SCORERS:
        raise ValueError(f"unknown scorer {scorer!r}; pick from {list(SCORERS)}")
    if scorer != "momentum" and not HAVE_SKLEARN:
        raise RuntimeError("scikit-learn required for the learned scorers")

    labelled = df.dropna(subset=["fwd_ret"]).copy()
    if labelled.empty:
        return labelled, {"error": "no labelled rows"}

    cols = F.feature_columns(labelled, cross_sectional)
    fitter = SCORERS[scorer]
    oos, fold_rows = [], []

    for split, train, test in V.iter_splits(
            labelled, n_splits=n_splits, horizon=horizon, exec_lag=exec_lag,
            embargo=embargo, min_train_polls=min_train_polls):
        test = test.copy()
        if scorer == "momentum":
            test["score"] = _momentum_score(test)
        else:
            tr = train.dropna(subset=["fwd_ret"])
            if len(tr) < 50:
                continue
            try:
                test["score"] = fitter(tr, test, cols)
            except Exception as exc:                     # degenerate fold
                test["score"] = np.nan
                fold_rows.append({"fold": split.fold, "error": str(exc)[:80]})
                continue
        test["fold"] = split.fold
        oos.append(test)

        ic = V.per_poll_ic(test)
        fold_rows.append({
            "fold": split.fold,
            "train_polls": f"{split.train_polls[0]}-{split.train_polls[1]}",
            "test_polls": f"{split.test_polls[0]}-{split.test_polls[1]}",
            "n_train": split.n_train, "n_test": split.n_test,
            "ic_mean": float(ic.mean()) if len(ic) else np.nan,
        })

    if not oos:
        return labelled.iloc[0:0], {
            "error": "no usable folds — collect more snapshots",
            "folds": fold_rows}

    scored = pd.concat(oos, ignore_index=True)
    ic = V.per_poll_ic(scored)
    topk = V.top_k_return(scored, k=k)
    summary = {"scorer": scorer, "n_folds": len(fold_rows),
               "features": len(cols), **V.summarize(ic, topk, k)}
    return scored, {"summary": summary, "folds": pd.DataFrame(fold_rows)}


def compare(df: pd.DataFrame, **kw) -> pd.DataFrame:
    """All scorers, same protocol. The comparison is the point."""
    rows = []
    for name in SCORERS:
        if name != "momentum" and not HAVE_SKLEARN:
            continue
        try:
            _, out = run(df, scorer=name, **kw)
        except Exception as exc:
            rows.append({"scorer": name, "error": str(exc)[:90]})
            continue
        rows.append(out.get("summary") or {"scorer": name, **out})
    return pd.DataFrame(rows)
