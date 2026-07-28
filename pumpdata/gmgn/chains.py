"""Per-chain execution profiles.

The three chains are not the same instrument wearing different tickers. Their
cost and risk structures differ in kind, not degree, and a model that ranks
them against each other with one shared cost assumption will systematically
over-allocate to whichever chain it is under-charging.

Measured live on 2026-07-27:

                    BSC              Robinhood          Solana
  token tax     buy+sell ~6.5%    ~1.6%              none (concept absent)
  gas unit      wei, no prio fee  wei + priority fee  SOL-denominated
  gas / swap    ~$0.01            ~$0.03              ~$0.03 (~$0.08 w/ MEV tip)
  honeypot      real risk         real risk           not applicable
  mint/freeze   not applicable    not applicable      renounce is the baseline

The tax line is the one that matters. 6.5% round trip on BSC against a gross
edge in the 10% range leaves almost nothing, while the same trade on Solana
pays zero tax. Charging both 1% -- which is what a single global fee assumption
does -- makes BSC look far better than it is.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChainProfile:
    key: str
    label: str
    kind: str                 # 'evm' | 'svm'
    native: str
    # Typical gas units for an aggregator swap. Arbitrum-stack L2s bill the L1
    # calldata component through gas units, hence the much larger figure.
    swap_gas_units: int
    has_token_tax: bool       # EVM transfer-tax tokens; meaningless on Solana
    has_honeypot_risk: bool   # can the contract block selling?
    has_mint_freeze: bool     # Solana mint / freeze authority
    explorer: str

    def gas_usd(self, gas: dict | None, tier: str = "average",
                mev: bool = False) -> float:
        """One transaction's gas cost in USD.

        Accepts BOTH the raw `gmgn-cli gas-price` payload and the renamed
        gmgn_gas table row. They spell the same fields differently
        (`native_token_usd_price` vs `native_usd`, `average` vs `gas_average`),
        and reading only the raw spelling silently yields 0 for every DB row --
        i.e. gas quietly becomes free, which is precisely the kind of
        understated cost this whole module exists to prevent.
        """
        if not gas:
            return 0.0

        def get(*names, default=0.0):
            for n in names:
                v = gas.get(n)
                if v is not None and v == v:          # not None, not NaN
                    return float(v)
            return default

        usd = get("native_token_usd_price", "native_usd")
        if usd <= 0:
            return 0.0
        if self.kind == "svm":
            # Solana quotes fees directly in SOL, not in gas units. `auto_mev`
            # is the Jito-style tip you pay to not lose the race.
            fee_sol = get("auto_mev" if mev else "auto",
                          tier, f"gas_{tier}")
            return fee_sol * usd
        base = get("suggest_base_fee", tier, f"gas_{tier}")
        prio = get(f"{tier}_prio_fee")
        return (base + prio) * self.swap_gas_units / 1e18 * usd


PROFILES: dict[str, ChainProfile] = {
    "sol": ChainProfile(
        key="sol", label="Solana", kind="svm", native="SOL",
        swap_gas_units=0, has_token_tax=False, has_honeypot_risk=False,
        has_mint_freeze=True, explorer="https://solscan.io/token/"),
    "bsc": ChainProfile(
        key="bsc", label="BNB Chain", kind="evm", native="BNB",
        swap_gas_units=250_000, has_token_tax=True, has_honeypot_risk=True,
        has_mint_freeze=False, explorer="https://bscscan.com/token/"),
    "robinhood": ChainProfile(
        key="robinhood", label="Robinhood Chain", kind="evm", native="ETH",
        swap_gas_units=800_000, has_token_tax=True, has_honeypot_risk=True,
        has_mint_freeze=False, explorer="https://robinhood.com/"),
    "base": ChainProfile(
        key="base", label="Base", kind="evm", native="ETH",
        swap_gas_units=400_000, has_token_tax=True, has_honeypot_risk=True,
        has_mint_freeze=False, explorer="https://basescan.org/token/"),
    "eth": ChainProfile(
        key="eth", label="Ethereum", kind="evm", native="ETH",
        swap_gas_units=250_000, has_token_tax=True, has_honeypot_risk=True,
        has_mint_freeze=False, explorer="https://etherscan.io/token/"),
}


def profile(chain: str) -> ChainProfile:
    return PROFILES.get(chain, PROFILES["sol"])


# --------------------------------------------------------------- tradability --
# Chain-aware gates applied BEFORE a position is considered. These are not
# model features -- they are hard vetoes. A honeypot does not have a low
# expected return, it has an unrealisable one, and no amount of predicted alpha
# compensates for being unable to sell.

@dataclass(frozen=True)
class TradeRules:
    max_total_sell_tax: float = 0.10   # >10% to exit is not a trade, it's a fee
    max_total_buy_tax: float = 0.10
    max_rug_ratio: float = 0.30
    max_top10_rate: float = 0.80
    max_insider_rate: float = 0.50
    min_holders: int = 30
    min_liquidity_usd: float = 3_000.0
    reject_honeypot: bool = True
    reject_wash_trading: bool = True
    # Solana-only: an un-renounced mint authority means the dev can print more
    # supply into your position at will.
    require_renounced_mint: bool = False


def veto_reasons(row: dict, rules: TradeRules | None = None) -> list[str]:
    """Why this token is untradeable. Empty list == tradeable."""
    rules = rules or TradeRules()
    p = profile(str(row.get("chain") or "sol"))
    out: list[str] = []

    def num(key, default=None):
        v = row.get(key)
        try:
            return float(v) if v is not None else default
        except (TypeError, ValueError):
            return default

    if (num("liquidity", 0.0) or 0.0) < rules.min_liquidity_usd:
        out.append("liquidity")
    if (num("holder_count", 0.0) or 0.0) < rules.min_holders:
        out.append("holders")
    if (num("rug_ratio", 0.0) or 0.0) > rules.max_rug_ratio:
        out.append("rug_ratio")
    if (num("top_10_holder_rate", 0.0) or 0.0) > rules.max_top10_rate:
        out.append("top10_concentration")
    if (num("suspected_insider_hold_rate", 0.0) or 0.0) > rules.max_insider_rate:
        out.append("insider_concentration")
    if rules.reject_wash_trading and _truthy(row.get("is_wash_trading")):
        out.append("wash_trading")

    if p.has_honeypot_risk and rules.reject_honeypot:
        if _truthy(row.get("is_honeypot")):
            out.append("honeypot")
    if p.has_token_tax:
        if (num("total_sell_tax", 0.0) or 0.0) > rules.max_total_sell_tax:
            out.append("sell_tax")
        if (num("total_buy_tax", 0.0) or 0.0) > rules.max_total_buy_tax:
            out.append("buy_tax")
    if p.has_mint_freeze and rules.require_renounced_mint:
        if not _truthy(row.get("renounced_mint")):
            out.append("mint_not_renounced")
    return out


def _truthy(v) -> bool:
    """GMGN encodes booleans as bool, 0/1, and 'yes'/'no' depending on field."""
    if v is None:
        return False
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    return str(v).strip().lower() in {"yes", "true", "1"}
