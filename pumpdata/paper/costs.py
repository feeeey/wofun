"""Execution cost model — chain- and token-aware.

Four components, only the first of which a naive backtest ever includes:

* **fees** — aggregator + DEX, charged both ways.
* **price impact** — on a constant-product pool, pushing `x` dollars into
  liquidity `L` moves the price by roughly `x/L`. Paid going in AND out, and on
  a thin memecoin pool it dominates. It is also the only term that scales with
  your own size, which is why "just trade bigger" does not work.
* **token transfer tax** — EVM-only, and the reason the three chains are not
  interchangeable. Measured live 2026-07-27: BSC averages **2.8% round trip**
  (worst observed 12%), Robinhood **0.16%**, Solana has no such concept. Charge
  every chain the same flat fee and you will systematically over-allocate to
  whichever chain you are under-charging.
* **gas** — small in dollars ($0.01-$0.08 a swap) but FIXED, so it is a large
  percentage on a small position. On a $20 ticket a Solana MEV tip alone is
  ~0.4% each way; on a $2,000 ticket it rounds to nothing.

`slippage_bps` covers the price moving between deciding and filling.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..gmgn.chains import profile


@dataclass(frozen=True)
class CostModel:
    fee_bps: float = 100.0       # round-trip aggregator/DEX fee, basis points
    impact_coef: float = 1.0     # impact = coef * notional / liquidity, each way
    slippage_bps: float = 25.0   # round-trip latency/spread slippage
    max_impact: float = 0.50     # cap: past this the trade is not realistic
    apply_token_tax: bool = True
    gas_tier: str = "average"
    use_mev_tip: bool = False

    # ---- size-dependent part, chain-agnostic ---------------------------
    def round_trip(self, notional, liquidity) -> np.ndarray:
        """Fees + slippage + both legs of price impact, as a fraction."""
        liq = np.maximum(np.asarray(liquidity, dtype=float), 1.0)
        impact_one_way = np.minimum(
            self.impact_coef * np.asarray(notional, dtype=float) / liq,
            self.max_impact)
        fees = (self.fee_bps + self.slippage_bps) / 10_000.0
        return fees + 2.0 * impact_one_way

    # ---- full, chain- and token-aware ----------------------------------
    def components(self, notional: float, liquidity: float, chain: str = "sol",
                   buy_tax: float | None = None, sell_tax: float | None = None,
                   gas: dict | None = None,
                   gas_usd_per_tx: float | None = None) -> dict:
        """Itemised round-trip cost. Keeping the breakdown visible is the point
        -- an aggregate number hides which chain is expensive and why."""
        p = profile(chain)
        liq = max(float(liquidity or 0.0), 1.0)
        impact = min(self.impact_coef * float(notional) / liq, self.max_impact)

        tax = 0.0
        if self.apply_token_tax and p.has_token_tax:
            tax = float(buy_tax or 0.0) + float(sell_tax or 0.0)

        gas_frac = 0.0
        if notional > 0:
            per_tx = (gas_usd_per_tx if gas_usd_per_tx is not None
                      else (p.gas_usd(gas, self.gas_tier, self.use_mev_tip)
                            if gas is not None else 0.0))
            gas_frac = 2.0 * float(per_tx or 0.0) / float(notional)   # in + out

        fees = self.fee_bps / 10_000.0
        slip = self.slippage_bps / 10_000.0
        return {"fees": fees, "slippage": slip, "impact": 2.0 * impact,
                "token_tax": tax, "gas": gas_frac,
                "total": fees + slip + 2.0 * impact + tax + gas_frac}

    def round_trip_rows(self, notional, liquidity, chain, buy_tax, sell_tax,
                        gas_usd_per_tx=None) -> np.ndarray:
        """Vectorised form for a whole trade table.

        `chain` drives whether the tax columns apply at all: Solana rows carry
        NaN there and must contribute zero rather than propagate NaN.
        """
        notional = np.asarray(notional, dtype=float)
        liq = np.maximum(np.asarray(liquidity, dtype=float), 1.0)
        impact = np.minimum(self.impact_coef * notional / liq, self.max_impact)

        chain = np.asarray(chain, dtype=object)
        taxable = np.array([profile(str(c)).has_token_tax for c in chain])
        bt = np.nan_to_num(np.asarray(buy_tax, dtype=float), nan=0.0)
        st = np.nan_to_num(np.asarray(sell_tax, dtype=float), nan=0.0)
        tax = np.where(taxable & self.apply_token_tax, bt + st, 0.0)

        if gas_usd_per_tx is None:
            gas_frac = np.zeros_like(notional)
        else:
            g = np.nan_to_num(np.asarray(gas_usd_per_tx, dtype=float), nan=0.0)
            gas_frac = np.where(notional > 0, 2.0 * g / np.maximum(notional, 1e-9), 0.0)

        fees = (self.fee_bps + self.slippage_bps) / 10_000.0
        return fees + 2.0 * impact + tax + gas_frac

    def net_return(self, gross_ret, notional, liquidity):
        """Gross minus round-trip cost (chain-agnostic form).

        Note the asymmetry that makes this brutal: cost is paid on the way in
        regardless of outcome, so a 60%-win-rate strategy with a +3% gross edge
        is simply negative once the round trip exceeds 3%.
        """
        return np.asarray(gross_ret, dtype=float) - self.round_trip(notional, liquidity)

    def breakeven_gross(self, notional, liquidity) -> np.ndarray:
        return self.round_trip(notional, liquidity)


# Presets. Estimates, not quotes -- measure your own in Stage 2.
PRESETS = {
    # small retail account routing through an aggregator on a thin pool
    "retail": CostModel(fee_bps=100.0, impact_coef=1.0, slippage_bps=50.0),
    # own infra, better routing, tighter execution
    "equipped": CostModel(fee_bps=50.0, impact_coef=0.7, slippage_bps=15.0,
                          use_mev_tip=True),
    # what every naive backtest silently assumes
    "frictionless": CostModel(fee_bps=0.0, impact_coef=0.0, slippage_bps=0.0,
                              apply_token_tax=False),
    # retail costs but with token tax switched OFF -- not a real scenario, a
    # diagnostic: the gap against `retail` is exactly what the tax costs you,
    # and it is the single biggest reason BSC and Solana are not comparable.
    "retail_no_tax": CostModel(fee_bps=100.0, impact_coef=1.0, slippage_bps=50.0,
                               apply_token_tax=False),
}
