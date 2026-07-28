"""Per-chain execution semantics.

Two classes of bug live here, and both are silent:

* a cost that reads as zero because a field was renamed somewhere in the
  pipeline (gas was charged as free for exactly this reason), and
* a risk gate applied to the wrong chain -- vetoing Solana tokens for a
  honeypot flag that cannot exist there, or letting a 6% BSC sell tax through
  because the check only ran on Solana fields.

    python3 -m unittest discover -s tests -v
"""
import unittest

import numpy as np

from pumpdata.gmgn.chains import (PROFILES, TradeRules, _truthy, profile,
                                  veto_reasons)
from pumpdata.paper.costs import PRESETS, CostModel

# Shapes exactly as returned by `gmgn-cli gas-price` (2026-07-27).
RAW_BSC = {"chain": "bsc", "suggest_base_fee": "120000000",
           "average_prio_fee": "0", "average": "120000000",
           "native_token_usd_price": 572.6}
RAW_RH = {"chain": "robinhood", "suggest_base_fee": "46258000",
          "average_prio_fee": "50000000", "average": "119387000",
          "native_token_usd_price": 1946.53}
RAW_SOL = {"chain": "sol", "auto": "0.00041093", "auto_mev": "0.001",
           "average": "0.005", "native_token_usd_price": 76.39}

# The same rows after gmgn_gas renames them (this is what add_gas passes in).
DB_BSC = {"chain": "bsc", "suggest_base_fee": 120000000.0,
          "average_prio_fee": 0.0, "gas_average": 120000000.0,
          "native_usd": 572.6}
DB_SOL = {"chain": "sol", "auto": 0.00041093, "auto_mev": 0.001,
          "gas_average": 0.005, "native_usd": 76.39}


class TestGasCost(unittest.TestCase):
    def test_raw_and_db_field_names_agree(self):
        """Regression: the DB renames native_token_usd_price -> native_usd.

        Reading only the raw spelling returned 0 for every database row, so gas
        was charged as free everywhere without a single error.
        """
        for raw, db, chain in ((RAW_BSC, DB_BSC, "bsc"), (RAW_SOL, DB_SOL, "sol")):
            with self.subTest(chain=chain):
                p = profile(chain)
                self.assertAlmostEqual(p.gas_usd(raw), p.gas_usd(db), places=10)

    def test_gas_is_not_silently_zero(self):
        for gas, chain in ((RAW_BSC, "bsc"), (RAW_RH, "robinhood"),
                           (RAW_SOL, "sol")):
            with self.subTest(chain=chain):
                self.assertGreater(profile(chain).gas_usd(gas), 0.0)

    def test_evm_uses_gas_units_solana_does_not(self):
        self.assertGreater(profile("bsc").swap_gas_units, 0)
        self.assertEqual(profile("sol").swap_gas_units, 0)

    def test_solana_mev_tip_is_more_expensive(self):
        p = profile("sol")
        self.assertGreater(p.gas_usd(RAW_SOL, mev=True),
                           p.gas_usd(RAW_SOL, mev=False))

    def test_robinhood_gas_exceeds_bsc(self):
        """Arbitrum-stack L2 bills L1 calldata through gas units, and its
        native token is ETH -- so it is the expensive chain for small tickets
        even though its transfer tax is the low one."""
        self.assertGreater(profile("robinhood").gas_usd(RAW_RH),
                           profile("bsc").gas_usd(RAW_BSC))

    def test_missing_payload_is_free_not_a_crash(self):
        self.assertEqual(profile("sol").gas_usd(None), 0.0)
        self.assertEqual(profile("bsc").gas_usd({}), 0.0)


class TestTruthy(unittest.TestCase):
    def test_all_three_encodings(self):
        for v in (True, 1, "yes", "YES", "true", "1"):
            self.assertTrue(_truthy(v), repr(v))
        for v in (False, 0, "no", "false", "", None):
            self.assertFalse(_truthy(v), repr(v))


BASE = {"liquidity": 50_000.0, "holder_count": 500, "rug_ratio": 0.0,
        "top_10_holder_rate": 0.2, "suspected_insider_hold_rate": 0.0,
        "is_wash_trading": False}


class TestVetoes(unittest.TestCase):
    def test_clean_token_passes(self):
        for chain in ("sol", "bsc", "robinhood"):
            with self.subTest(chain=chain):
                self.assertEqual(veto_reasons({**BASE, "chain": chain}), [])

    def test_honeypot_is_evm_only(self):
        """`is_honeypot` is meaningless on Solana -- GMGN leaves it empty
        there, and treating empty as 'safe' on EVM would be the dangerous
        direction of the same confusion."""
        self.assertIn("honeypot",
                      veto_reasons({**BASE, "chain": "bsc", "is_honeypot": "yes"}))
        self.assertEqual(
            veto_reasons({**BASE, "chain": "sol", "is_honeypot": "yes"}), [])

    def test_transfer_tax_gate_is_evm_only(self):
        hi_tax = {"total_buy_tax": 0.25, "total_sell_tax": 0.25}
        self.assertIn("sell_tax",
                      veto_reasons({**BASE, "chain": "bsc", **hi_tax}))
        self.assertEqual(veto_reasons({**BASE, "chain": "sol", **hi_tax}), [])

    def test_mint_renounce_gate_is_solana_only(self):
        rules = TradeRules(require_renounced_mint=True)
        self.assertIn("mint_not_renounced",
                      veto_reasons({**BASE, "chain": "sol"}, rules))
        self.assertEqual(veto_reasons({**BASE, "chain": "bsc"}, rules), [])
        self.assertEqual(
            veto_reasons({**BASE, "chain": "sol", "renounced_mint": True}, rules),
            [])

    def test_shared_gates_apply_everywhere(self):
        for chain in ("sol", "bsc", "robinhood"):
            with self.subTest(chain=chain):
                r = veto_reasons({**BASE, "chain": chain, "rug_ratio": 0.9,
                                  "liquidity": 10.0})
                self.assertIn("rug_ratio", r)
                self.assertIn("liquidity", r)


class TestChainAwareCost(unittest.TestCase):
    def test_bsc_tax_makes_it_dearer_than_solana(self):
        cm = PRESETS["retail"]
        common = dict(notional=100.0, liquidity=50_000.0, gas_usd_per_tx=0.05)
        bsc = cm.components(chain="bsc", buy_tax=0.03, sell_tax=0.03, **common)
        sol = cm.components(chain="sol", buy_tax=None, sell_tax=None, **common)
        self.assertAlmostEqual(bsc["token_tax"], 0.06, places=9)
        self.assertEqual(sol["token_tax"], 0.0)
        self.assertGreater(bsc["total"] - sol["total"], 0.05)

    def test_solana_tax_columns_are_ignored_not_propagated(self):
        """Solana rows carry NaN taxes; they must contribute 0, not NaN."""
        cm = PRESETS["retail"]
        out = cm.round_trip_rows(
            notional=[100.0, 100.0], liquidity=[50_000.0, 50_000.0],
            chain=["sol", "bsc"], buy_tax=[np.nan, 0.03],
            sell_tax=[np.nan, 0.03], gas_usd_per_tx=[0.05, 0.02])
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreater(out[1], out[0])          # bsc pays the tax

    def test_gas_share_shrinks_as_position_grows(self):
        cm = PRESETS["retail"]
        small = cm.components(notional=20.0, liquidity=50_000.0, chain="robinhood",
                              gas_usd_per_tx=0.15)
        big = cm.components(notional=2_000.0, liquidity=50_000.0, chain="robinhood",
                            gas_usd_per_tx=0.15)
        self.assertGreater(small["gas"], 10 * big["gas"])

    def test_retail_no_tax_isolates_the_tax_term(self):
        a = PRESETS["retail"].components(notional=100.0, liquidity=50_000.0,
                                         chain="bsc", buy_tax=0.03, sell_tax=0.03)
        b = PRESETS["retail_no_tax"].components(notional=100.0, liquidity=50_000.0,
                                                chain="bsc", buy_tax=0.03,
                                                sell_tax=0.03)
        self.assertAlmostEqual(a["total"] - b["total"], 0.06, places=9)

    def test_frictionless_is_free_on_every_chain(self):
        for chain in ("sol", "bsc", "robinhood"):
            with self.subTest(chain=chain):
                c = PRESETS["frictionless"].components(
                    notional=100.0, liquidity=50_000.0, chain=chain,
                    buy_tax=0.03, sell_tax=0.03)
                self.assertAlmostEqual(c["total"], 0.0, places=9)


class TestProfiles(unittest.TestCase):
    def test_three_target_chains_present(self):
        for c in ("sol", "bsc", "robinhood"):
            self.assertIn(c, PROFILES)

    def test_unknown_chain_falls_back_without_crashing(self):
        self.assertEqual(profile("dogechain").key, "sol")

    def test_tax_and_mint_flags_are_mutually_exclusive_by_family(self):
        for p in PROFILES.values():
            with self.subTest(chain=p.key):
                if p.kind == "svm":
                    self.assertFalse(p.has_token_tax)
                    self.assertTrue(p.has_mint_freeze)
                else:
                    self.assertTrue(p.has_token_tax)
                    self.assertFalse(p.has_mint_freeze)


if __name__ == "__main__":
    unittest.main()
