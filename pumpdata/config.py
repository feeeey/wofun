"""Endpoints, program IDs and paths.

The default RPC is the public mainnet node: free, no signup, and rate-limited.
It is good enough for Stage 1 (measurement) and NOT good enough for trading.
When you outgrow it, set PUMPDATA_RPC_WS to a Helius/Triton/QuickNode endpoint
-- the collector code does not change.
"""
import os
from pathlib import Path

# ---- endpoints ----------------------------------------------------------
RPC_WS = os.environ.get("PUMPDATA_RPC_WS", "wss://api.mainnet-beta.solana.com")
PUMPPORTAL_WS = os.environ.get("PUMPDATA_PUMPPORTAL_WS", "wss://pumpportal.fun/api/data")

# ---- programs -----------------------------------------------------------
# pump.fun bonding-curve program: emits CreateEvent / TradeEvent
PUMP_PROGRAM = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
# PumpSwap AMM: where tokens trade AFTER they graduate. Off by default because
# it roughly doubles ingest volume; turn on with --amm once disk is not scary.
PUMP_AMM_PROGRAM = "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA"

# ---- decimals -----------------------------------------------------------
SOL_DECIMALS = 9
TOKEN_DECIMALS = 6

# Solana targets ~400ms per slot. Used as a fine-grained clock because
# block_ts only has 1-second resolution, which is far too coarse for the
# first minute of a token's life.
SLOT_SECONDS = 0.4

# ---- paths --------------------------------------------------------------
ROOT = Path(os.environ.get("PUMPDATA_HOME", Path(__file__).resolve().parent.parent))
RAW_DIR = ROOT / "data" / "raw"          # pump.fun on-chain event stream
GMGN_RAW_DIR = ROOT / "data" / "raw_gmgn"  # multi-chain GMGN panel snapshots
DB_PATH = ROOT / "data" / "pump.duckdb"
