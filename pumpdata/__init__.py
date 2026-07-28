"""Stage-1 research pipeline for pump.fun.

Design rules (these are the point, not the code):

1. The raw JSONL log is append-only and immutable. Everything else is derived
   and rebuildable. Never "clean" data on the way in.
2. Every event carries three clocks: `slot`, `block_ts` (on-chain) and
   `recv_ts` (when WE learned about it). The gap between the last two is the
   information lag no backtest can give back to you.
3. No survivorship filtering at collection time. We record every launch,
   including the ~99.7% that die. Selection happens at analysis time only.
4. Collector downtime is itself recorded. A gap in coverage that you cannot
   see will silently corrupt every survival statistic you compute.
"""

__version__ = "0.1.0"
