"""Secondary source: PumpPortal public websocket.

Free tier gives `subscribeNewToken` and `subscribeMigration` only. Trades are
gated behind a funded API key:

    "'subscribeTokenTrade' and 'subscribeAccountTrade' methods are only
     available when connecting with an API key funded with at least 0.02 SOL."

So this cannot be the backbone -- rpc_logs is. Its value is as an *independent*
count of launches. If this source sees launches that our RPC stream missed, we
are silently dropping data, and knowing that is worth one extra socket.

It carries no slot and no on-chain timestamp, so anything derived from it is
only as precise as our own receive clock. Do not use it for latency work.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncIterator

import websockets

from ..config import PUMPPORTAL_WS


async def stream(url: str = PUMPPORTAL_WS) -> AsyncIterator[dict]:
    attempt = 0
    while True:
        try:
            async with websockets.connect(url, max_size=None, ping_interval=20,
                                          ping_timeout=20) as ws:
                await ws.send(json.dumps({"method": "subscribeNewToken"}))
                await ws.send(json.dumps({"method": "subscribeMigration"}))
                yield {"kind": "pp_session_start", "recv_ts": time.time()}
                attempt = 0
                while True:
                    msg = json.loads(await ws.recv())
                    recv_ts = time.time()
                    if not isinstance(msg, dict):
                        continue
                    if "message" in msg:
                        yield {"kind": "pp_control", "recv_ts": recv_ts,
                               "message": msg["message"]}
                        continue
                    yield {"kind": "pp_" + str(msg.get("txType", "unknown")),
                           "recv_ts": recv_ts, "payload": msg}
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            attempt += 1
            backoff = min(30.0, 1.5 ** min(attempt, 10))
            yield {"kind": "pp_disconnect", "recv_ts": time.time(),
                   "error": f"{type(exc).__name__}: {exc}", "retry_in": backoff}
            await asyncio.sleep(backoff)
