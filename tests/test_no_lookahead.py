"""Tests that the pipeline cannot see the future.

These are the most important tests in the project. A lookahead bug does not
crash, does not warn, and does not show up as a bad metric -- it shows up as an
excellent one. The only way to catch it is to construct data where the future
is known to be different and assert that the past does not move.

    python3 -m unittest discover -s tests -v
"""
import unittest

import numpy as np
import pandas as pd

from pumpdata.model import features as F
from pumpdata.model import validate as V
from pumpdata.paper.costs import CostModel


def synthetic(n_polls=40, n_tokens=6, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for tok in range(n_tokens):
        price = 1.0
        for p in range(1, n_polls + 1):
            price *= float(np.exp(rng.normal(0, 0.05)))
            rows.append({
                "recv_ts": 1_700_000_000 + p * 60, "poll_id": p, "chain": "sol",
                "tf": "1h", "rank_pos": tok, "address": f"tok{tok}",
                "symbol": f"T{tok}", "name": f"token {tok}", "price": price,
                "chg_1m": rng.normal(0, 5), "chg_5m": rng.normal(0, 10),
                "chg_1h": rng.normal(0, 20), "volume": rng.uniform(1e3, 1e6),
                "liquidity": rng.uniform(5e3, 2e5), "market_cap": rng.uniform(1e4, 1e7),
                "total_supply": 1e9, "initial_liquidity": 1e4,
                "history_highest_market_cap": rng.uniform(1e4, 2e7),
                "swaps": rng.integers(10, 5000), "buys": rng.integers(5, 2500),
                "sells": rng.integers(5, 2500), "holder_count": rng.integers(10, 5000),
                "top_10_holder_rate": rng.uniform(0, 1), "rug_ratio": rng.uniform(0, 1),
                "smart_degen_count": rng.integers(0, 30),
                "renowned_count": rng.integers(0, 20), "hot_level": rng.uniform(0, 1),
                "bundler_rate": rng.uniform(0, 1), "rat_trader_rate": rng.uniform(0, 1),
                "open_timestamp": 1_700_000_000, "creation_timestamp": 1_699_000_000,
                "creator_token_status": "creator_hold",
            })
    return pd.DataFrame(rows)


class TestFeaturesArePointInTime(unittest.TestCase):
    def test_future_rows_cannot_change_past_features(self):
        """The decisive test.

        Build features twice: once on the full history, once on a truncated
        history. For every poll that exists in both, every feature value must be
        bit-for-bit identical. If any feature peeks forward -- a rolling mean
        that is not shifted, a rank computed across all time, a normalisation
        fit on the whole panel -- the two runs disagree and this fails.
        """
        full = F.build_features(synthetic())
        cutoff = 25
        truncated = F.build_features(synthetic()[lambda d: d["poll_id"] <= cutoff])

        cols = [c for c in F.feature_columns(full) if c in truncated.columns]
        self.assertGreater(len(cols), 10, "expected a real feature set")

        key = ["chain", "address", "poll_id"]
        a = full[full["poll_id"] <= cutoff].sort_values(key).reset_index(drop=True)
        b = truncated.sort_values(key).reset_index(drop=True)
        self.assertEqual(len(a), len(b))

        for col in cols:
            with self.subTest(feature=col):
                x, y = a[col].to_numpy(float), b[col].to_numpy(float)
                self.assertTrue(
                    np.allclose(x, y, rtol=1e-12, atol=1e-12, equal_nan=True),
                    f"{col} changed when future rows were added -> lookahead")

    def test_mutating_the_future_does_not_move_the_past(self):
        """Corrupt every row after the cutoff; past features must not budge."""
        base = synthetic()
        clean = F.build_features(base.copy())

        poisoned = base.copy()
        mask = poisoned["poll_id"] > 25
        poisoned.loc[mask, "price"] *= 1000.0
        poisoned.loc[mask, "volume"] = 0.0
        poisoned.loc[mask, "holder_count"] = 10 ** 7
        poisoned = F.build_features(poisoned)

        key = ["chain", "address", "poll_id"]
        cols = F.feature_columns(clean)
        a = clean[clean["poll_id"] <= 25].sort_values(key).reset_index(drop=True)
        b = poisoned[poisoned["poll_id"] <= 25].sort_values(key).reset_index(drop=True)
        for col in cols:
            with self.subTest(feature=col):
                self.assertTrue(
                    np.allclose(a[col].to_numpy(float), b[col].to_numpy(float),
                                rtol=1e-12, atol=1e-12, equal_nan=True),
                    f"{col} reacted to poisoned future data -> lookahead")


class TestLabels(unittest.TestCase):
    def test_entry_price_is_the_next_poll_not_this_one(self):
        df = F.add_labels(F.build_features(synthetic()), horizon=5, exec_lag=1)
        one = df[df["address"] == "tok0"].sort_values("poll_id")
        px = one.set_index("poll_id")["price"]
        row = one[one["poll_id"] == 10].iloc[0]

        self.assertAlmostEqual(row["entry_price"], px[11], places=12,
                               msg="entry must be the NEXT snapshot's price")
        self.assertNotAlmostEqual(row["entry_price"], px[10], places=12,
                                  msg="entering at the decision price is lookahead")
        self.assertAlmostEqual(row["exit_price"], px[16], places=12)
        self.assertAlmostEqual(row["fwd_ret"], px[16] / px[11] - 1.0, places=12)

    def test_zero_exec_lag_is_the_bug_this_guards_against(self):
        """exec_lag=0 reproduces the classic mistake, so the difference is visible."""
        feats = F.build_features(synthetic())
        honest = F.add_labels(feats.copy(), horizon=5, exec_lag=1)
        cheating = F.add_labels(feats.copy(), horizon=5, exec_lag=0)
        h = honest[honest["poll_id"] == 10].set_index("address")["entry_price"]
        c = cheating[cheating["poll_id"] == 10].set_index("address")["entry_price"]
        self.assertFalse(np.allclose(h.to_numpy(), c.to_numpy()),
                         "exec_lag must actually change the entry price")

    def test_label_spanning_a_collector_restart_is_rejected(self):
        """Consecutive poll_ids are not automatically consecutive in time.

        Stop the collector for an hour and restart it: poll N+1 now sits an
        hour after poll N, so a '5-snapshot hold' quietly becomes a 5-hour hold
        and the model is trained on a horizon it will never trade.
        """
        df = synthetic()
        # 2-hour outage between poll 20 and 21
        df.loc[df["poll_id"] > 20, "recv_ts"] += 7200
        out = F.add_labels(F.build_features(df), horizon=5, exec_lag=1)

        # With exec_lag=1, horizon=5 a decision at poll p buys at p+1 and sells
        # at p+6, so the windows that actually straddle the gap are p=15..19.
        spanning = out[out["poll_id"].between(15, 19)]
        self.assertTrue(spanning["fwd_ret"].isna().all(),
                        "labels straddling the outage must be dropped")

        # p=20 buys at 21 and sells at 26 -- entirely after the outage, normal
        # spacing, so it must survive. Rejecting it too would be over-eager.
        after = out[out["poll_id"].between(20, 30)]
        self.assertTrue(after["fwd_ret"].notna().any(),
                        "windows wholly after the outage are still valid")
        before = out[out["poll_id"] < 12]
        self.assertTrue(before["fwd_ret"].notna().any(),
                        "windows wholly before the outage are still valid")

    def test_missing_intermediate_snapshot_yields_no_label(self):
        """A token absent from the exit snapshot must NOT get a label.

        Otherwise a token that vanished (rugged, delisted, fell out of trending)
        silently borrows a much later price as its 'exit' -- which deletes
        exactly the losers and manufactures a beautiful backtest.
        """
        df = synthetic()
        drop = (df["address"] == "tok1") & (df["poll_id"].between(12, 20))
        df = df[~drop]
        out = F.add_labels(F.build_features(df), horizon=5, exec_lag=1)
        bad = out[(out["address"] == "tok1") & (out["poll_id"] == 10)]
        self.assertTrue(bad["fwd_ret"].isna().all(),
                        "label spanning a gap in coverage must be NaN")


class TestWalkForward(unittest.TestCase):
    def test_train_always_ends_before_test_begins(self):
        polls = np.arange(1, 61)
        for tr_lo, tr_hi, te_lo, te_hi in V.walk_forward(
                polls, n_splits=4, horizon=5, exec_lag=1, embargo=2):
            self.assertLess(tr_hi, te_lo, "train must end before test starts")
            self.assertGreaterEqual(te_lo - tr_hi, 5 + 1 + 2,
                                    "gap must cover horizon + exec_lag + embargo")
            self.assertLess(tr_lo, tr_hi)
            self.assertLess(te_lo, te_hi)

    def test_no_split_when_history_too_short(self):
        self.assertEqual(V.walk_forward(np.arange(1, 6)), [],
                         "must refuse rather than invent folds")

    def test_label_window_never_reaches_into_test(self):
        """Last training label must close before the first test feature."""
        horizon, exec_lag, embargo = 5, 1, 2
        for tr_lo, tr_hi, te_lo, _ in V.walk_forward(
                np.arange(1, 81), n_splits=3, horizon=horizon,
                exec_lag=exec_lag, embargo=embargo):
            last_train_poll = tr_hi - 1
            label_closes = last_train_poll + exec_lag + horizon
            self.assertLessEqual(label_closes, te_lo,
                                 "a training label overlaps the test window")


class TestCosts(unittest.TestCase):
    def test_impact_scales_with_size_over_liquidity(self):
        cm = CostModel(fee_bps=0, slippage_bps=0, impact_coef=1.0)
        small = cm.round_trip(100.0, 100_000.0)
        big = cm.round_trip(1_000.0, 100_000.0)
        self.assertAlmostEqual(big / small, 10.0, places=6)

    def test_thinner_liquidity_costs_more(self):
        cm = CostModel()
        self.assertGreater(cm.round_trip(500.0, 5_000.0),
                           cm.round_trip(500.0, 500_000.0))

    def test_frictionless_is_actually_free(self):
        from pumpdata.paper.costs import PRESETS
        self.assertAlmostEqual(
            float(PRESETS["frictionless"].round_trip(1000.0, 10_000.0)), 0.0)


if __name__ == "__main__":
    unittest.main()
