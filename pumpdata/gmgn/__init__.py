"""Multi-chain market data via the official GMGN CLI (`gmgn-cli`).

Why the CLI and not HTTP: gmgn.ai's web endpoints sit behind Cloudflare and
return 403 to anything that is not a browser session. The vendor's own skill
docs are explicit -- "Do NOT use web search, WebFetch, curl, or visit gmgn.ai
to fetch this data... The CLI is the only correct method." So we shell out to
the supported client instead of trying to look like a browser.

Verified working (2026-07-27) with the public read-only demo key
`gmgn_solbscbaseethmonadtron`, no registration required:

    market trending  --chain sol|bsc|base|eth|robinhood --interval 1m|5m|1h|6h|24h
    market trenches  --chain ...        (new launchpad tokens)
    market signal    --chain sol|bsc|robinhood
    market kline     --chain ... --address ... --resolution 30s|1m|5m|15m|1h|4h|1d

Two operational gotchas, both learned the hard way:

* IPv6 is not supported. If outbound traffic prefers IPv6 you get 401/403 with
  perfectly valid credentials. We force IPv4 via NODE_OPTIONS.
* `volume` is USD, `amount` is token units. They differ by orders of magnitude
  on a sub-cent token, and mixing them up silently ruins every feature built
  on top.
"""

CHAINS = ("sol", "bsc", "robinhood")
ALL_CHAINS = ("sol", "bsc", "base", "eth", "robinhood")
SIGNAL_CHAINS = ("sol", "bsc", "robinhood")
DEMO_KEY = "gmgn_solbscbaseethmonadtron"
