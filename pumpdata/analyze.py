"""The Stage-1 questions. Every one of these is answerable with zero SOL at risk.

The goal is not to find a strategy. The goal is to replace the things you
currently believe about this market with things you have measured yourself,
and to find out how late your data actually is before you build anything on
top of it.
"""
from __future__ import annotations

import math
from typing import Sequence

from .config import SLOT_SECONDS

# ---------------------------------------------------------------- helpers ---


def _fmt(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return "-"
        if abs(x) >= 1000 or (x != 0 and abs(x) < 0.001):
            return f"{x:.3g}"
        return f"{x:,.{nd}f}"
    return str(x)


def table(rows: Sequence[Sequence], headers: Sequence[str]) -> str:
    data = [[_fmt(c) for c in r] for r in rows]
    widths = [max(len(str(h)), *(len(r[i]) for r in data)) if data else len(str(h))
              for i, h in enumerate(headers)]
    line = "  ".join(str(h).ljust(w) for h, w in zip(headers, widths))
    sep = "  ".join("-" * w for w in widths)
    body = "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in data)
    return f"{line}\n{sep}\n{body}" if data else f"{line}\n{sep}\n(no rows)"


def section(title: str) -> str:
    return f"\n{'=' * 72}\n{title}\n{'=' * 72}"


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Rank correlation. Rank, not Pearson: these distributions are so heavy
    tailed that a single 400x token would otherwise define the whole number."""
    n = len(xs)
    if n < 10:
        return float("nan")

    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(list(xs)), rank(list(ys))
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx and dy else float("nan")


# ---------------------------------------------------------------- reports ---

def _censoring(con, min_window_s: float):
    """Right-censoring guard.

    A token created 30 seconds before you stopped collecting looks like it died
    after 30 seconds. It didn't -- you just stopped watching. Unless you drop
    those, every lifetime and time-to-peak number comes out biased low, and it
    is biased low in the direction that makes the market look faster and more
    hopeless than it is. Same trap, mirrored, as survivorship bias.

    Returns (end_slot, needed_slots, n_fully_observed, n_censored).
    """
    end_slot = con.execute("SELECT max(slot) FROM trades").fetchone()[0]
    if end_slot is None:
        return None, 0, 0, 0
    need = int(min_window_s / SLOT_SECONDS)
    full, cens = con.execute(f"""
        SELECT count(*) FILTER (WHERE create_slot + {need} <= {end_slot}),
               count(*) FILTER (WHERE create_slot + {need} >  {end_slot})
        FROM tokens WHERE has_create AND n_trades >= 1
    """).fetchone()
    return end_slot, need, full, cens


def _window_clause(end_slot, need, restricted: bool) -> str:
    return f"AND create_slot + {need} <= {end_slot}" if restricted else ""


def coverage(con) -> str:
    out = [section("0. COVERAGE — what did this dataset actually see?")]
    row = con.execute("""
        SELECT count(*), min(recv_ts), max(recv_ts),
               max(recv_ts) - min(recv_ts)
        FROM (SELECT recv_ts FROM trades UNION ALL SELECT recv_ts FROM creates)
    """).fetchone()
    n, t0, t1, span = row
    if not n:
        return out[0] + "\n(no data — run `collect` first)"
    out.append(f"events spanning {span/3600:.2f} h "
               f"({span/60:.1f} min) of wall clock")

    gaps = con.execute("""
        SELECT kind, count(*), COALESCE(sum(seconds), 0)
        FROM coverage_gaps GROUP BY kind ORDER BY 2 DESC
    """).fetchall()
    lost = sum(r[2] for r in gaps)
    out.append("\ncollector interruptions:")
    out.append(table(gaps, ["kind", "n", "seconds_lost"]))
    if span:
        out.append(f"\n>> blind for {lost:.0f}s = {100*lost/span:.2f}% of the window. "
                   "Any survival number below is only valid to that precision.")

    st = con.execute("""
        SELECT COALESCE(sum(ok_tx),0), COALESCE(sum(failed_tx),0)
        FROM ingest_stats
    """).fetchone()
    if st and (st[0] + st[1]):
        ok, failed = st
        out.append(f"\npump.fun transactions seen: {ok:,} succeeded / {failed:,} FAILED "
                   f"({100*failed/(ok+failed):.1f}% failure rate)")
        out.append(">> That failure rate is the bot war rendered as a number. Every one "
                   "of those\n   was somebody paying fees to lose a race.")
    return "\n".join(out)


def funnel(con) -> str:
    out = [section("1. THE FUNNEL — base rates you must beat")]
    row = con.execute("""
        SELECT count(*) FILTER (WHERE has_create),
               count(*) FILTER (WHERE has_create AND n_trades >= 1),
               count(*) FILTER (WHERE has_create AND n_trades >= 10),
               count(*) FILTER (WHERE has_create AND n_trades >= 50),
               count(*) FILTER (WHERE has_create AND n_traders >= 10),
               count(*) FILTER (WHERE has_create AND graduated),
               count(*) FILTER (WHERE NOT has_create)
        FROM tokens
    """).fetchone()
    created, t1, t10, t50, u10, grad, truncated = row
    if not created:
        return out[0] + "\n(no launches captured yet)"

    def pct(x):
        return f"{100*x/created:.2f}%"

    out.append(table([
        ["launches observed", created, "100.00%"],
        ["got >=1 trade", t1, pct(t1)],
        ["got >=10 trades", t10, pct(t10)],
        ["got >=50 trades", t50, pct(t50)],
        ["got >=10 distinct traders", u10, pct(u10)],
        ["graduated (curve complete)", grad, pct(grad)],
    ], ["stage", "n", "share of launches"]))
    out.append(f"\n({truncated} additional mints traded but their creation was not "
               "observed —\n left-truncated, excluded from every rate above.)")
    out.append("\n>> This is your prior. Any model you build has to beat picking at "
               "random\n   from this distribution, and the distribution is brutal.")
    return "\n".join(out)


def lifetimes(con, min_window_s: float = 600.0) -> str:
    out = [section("2. LIFETIME — how long does a token stay alive?")]
    end_slot, need, full, cens = _censoring(con, min_window_s)
    if end_slot is None:
        return out[0] + "\n(no trades yet)"

    restricted = full >= 30
    where = _window_clause(end_slot, need, restricted)
    q, n, mean = con.execute(f"""
        SELECT quantile_cont(lifetime_s, [0.1,0.25,0.5,0.75,0.9,0.99]),
               count(*), avg(lifetime_s)
        FROM tokens
        WHERE has_create AND n_trades >= 1 AND lifetime_s >= 0 {where}
    """).fetchone()
    if not n:
        return out[0] + "\n(not enough traded launches yet)"

    if restricted:
        out.append(f"n = {n} launches, each watched for a full {min_window_s:.0f}s "
                   f"after creation\n({cens} launches dropped as right-censored).")
    else:
        out.append(f"!! ONLY {full} launches were observed for a full "
                   f"{min_window_s:.0f}s, so this falls back\n"
                   f"   to all {n} launches INCLUDING right-censored ones. These "
                   "numbers are\n   biased LOW — tokens that were still alive when "
                   "collection stopped are\n   counted as dead. Collect for several "
                   "hours before believing them.")
    out.append(table([[l, f"{v:,.0f}s", f"{v/60:,.1f} min"]
                      for l, v in zip(["p10", "p25", "median", "p75", "p90", "p99"], q)],
                     ["quantile", "lifetime", ""]))
    out.append(f"mean {mean:,.0f}s — note how far the mean sits from the median; "
               "that gap is\nthe whole business.")
    return "\n".join(out)


def time_to_peak(con, min_window_s: float = 600.0) -> str:
    out = [section("3. TIME TO PEAK — how long is the window you are trading?")]
    end_slot, need, full, cens = _censoring(con, min_window_s)
    if end_slot is None:
        return out[0] + "\n(no trades yet)"

    restricted = full >= 30
    where = _window_clause(end_slot, need, restricted)
    q, n, share = con.execute(f"""
        SELECT quantile_cont(time_to_peak_s, [0.1,0.25,0.5,0.75,0.9]), count(*),
               100.0 * count(*) FILTER (WHERE time_to_peak_s <= 60) / count(*)
        FROM tokens
        WHERE has_create AND n_trades >= 5 AND time_to_peak_s >= 0 {where}
    """).fetchone()
    if not n:
        return out[0] + "\n(not enough data yet)"

    out.append(f"n = {n} launches with >=5 trades"
               + ("" if restricted else "  [INCLUDES right-censored launches — "
                                        "'peak so far', not true peak]"))
    out.append(table([[l, f"{v:,.0f}s", f"{v/60:,.1f} min"]
                      for l, v in zip(["p10", "p25", "median", "p75", "p90"], q)],
                     ["quantile", "time from launch to peak price", ""]))
    out.append(f"\n>> {share:.1f}% of tokens peak within 60 seconds of launch.")
    out.append("   Compare that against your measured data lag in section 6. If the "
               "peak\n   happens before you can even see the launch, no model saves you.")
    return "\n".join(out)


def peak_multiples(con) -> str:
    out = [section("4. PAYOFF SHAPE — is this a win-rate game or a tail game?")]
    rows = con.execute("""
        SELECT quantile_cont(peak_multiple, [0.5,0.75,0.9,0.99]) q, count(*)
        FROM tokens
        WHERE has_create AND n_trades >= 5 AND peak_multiple IS NOT NULL
              AND peak_multiple > 0
    """).fetchone()
    if not rows or not rows[1]:
        return out[0] + "\n(not enough data yet)"
    q, n = rows
    out.append(f"n = {n}. Peak price / first price (the best you could POSSIBLY have "
               "done\nwith perfect exit timing and zero fees):")
    out.append(table([[l, f"{v:,.2f}x"] for l, v in
                      zip(["median", "p75", "p90", "p99"], q)],
                     ["quantile", "peak multiple"]))
    buckets = con.execute("""
        SELECT CASE WHEN peak_multiple < 1.1 THEN 'a. <1.1x  (never moved)'
                    WHEN peak_multiple < 2   THEN 'b. 1.1-2x'
                    WHEN peak_multiple < 5   THEN 'c. 2-5x'
                    WHEN peak_multiple < 20  THEN 'd. 5-20x'
                    ELSE                          'e. >20x' END AS bucket,
               count(*), 100.0*count(*) / sum(count(*)) OVER ()
        FROM tokens
        WHERE has_create AND n_trades >= 5 AND peak_multiple > 0
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    out.append("")
    out.append(table(buckets, ["peak multiple", "n", "%"]))
    out.append("\n>> This is the ceiling, not your return. You will not sell the peak.")
    return "\n".join(out)


def creator_behaviour(con) -> str:
    out = [section("5. THE CREATOR — does the dev sell into you?")]
    rows = con.execute("""
        WITH dev AS (
            SELECT t.mint,
                   sum(CASE WHEN NOT t.is_buy THEN t.sol ELSE 0 END) AS dev_sold_sol,
                   min(CASE WHEN NOT t.is_buy
                            THEN (t.slot - k.create_slot) * ? END)   AS dev_first_sell_s
            FROM trades t
            JOIN tokens k ON k.mint = t.mint AND k.has_create
            WHERE t.trader = k.creator
            GROUP BY t.mint
        )
        SELECT count(*) FILTER (WHERE dev_sold_sol > 0),
               count(*),
               quantile_cont(dev_first_sell_s, [0.25,0.5,0.75])
                   FILTER (WHERE dev_sold_sol > 0)
        FROM tokens k LEFT JOIN dev USING (mint)
        WHERE k.has_create AND k.n_trades >= 1
    """, [SLOT_SECONDS]).fetchone()
    sold, total, q = rows
    if not total:
        return out[0] + "\n(not enough data yet)"
    out.append(f"{sold} of {total} traded launches ({100*sold/total:.1f}%) had the "
               "creator selling.")
    if q:
        out.append(table([[l, f"{v:,.0f}s"] for l, v in
                          zip(["p25", "median", "p75"], q)],
                         ["quantile", "time from launch to dev's first sell"]))
    out.append("\n>> Feature idea, and a cheap one: dev sell timing is observable in "
               "real time.")
    return "\n".join(out)


def latency(con) -> str:
    out = [section("6. YOUR INFORMATION LAG — the number that decides everything")]
    row = con.execute("""
        SELECT count(*), quantile_cont(recv_ts - block_ts,
                                       [0.05,0.25,0.5,0.75,0.95,0.99])
        FROM trades WHERE block_ts > 0 AND recv_ts > 0
    """).fetchone()
    if not row or not row[0]:
        return out[0] + "\n(no trades yet)"
    n, q = row
    out.append(f"n = {n:,} trades.  (our receive time) minus (on-chain block time):")
    out.append(table([[l, f"{v:,.2f}s"] for l, v in
                      zip(["p5", "p25", "median", "p75", "p95", "p99"], q)],
                     ["quantile", "seconds behind the chain"]))
    out.append(
        "\n>> Read this as: by the time you learn a trade happened, it is already "
        f"~{q[2]:.1f}s old.\n"
        "   Block timestamps have 1-second granularity, so treat the small "
        "quantiles as\n   approximate — the shape and the median are what matter.\n\n"
        "   THIS is the number that invalidates naive backtests. A backtest replays\n"
        "   events at their block time and lets you act instantly. You cannot. Any\n"
        "   signal whose edge decays inside this window does not exist for you.\n\n"
        "   Re-run with --commitment processed to see the best case, and point\n"
        "   PUMPDATA_RPC_WS at a paid node to see what money actually buys you.")
    return "\n".join(out)


def early_window(con, window_s: float = 60.0, horizon_s: float = 300.0) -> str:
    """Does anything observable in the first 60s predict the next 5 minutes?

    Split is chronological, never random. Random K-fold on time series lets the
    model learn from the future and is the single most common way a beginner
    convinces themselves they have found something.
    """
    out = [section(f"7. EARLY SIGNAL — do the first {window_s:.0f}s predict the "
                   f"next {horizon_s:.0f}s?")]
    w_slots = int(window_s / SLOT_SECONDS)
    h_slots = int(horizon_s / SLOT_SECONDS)

    rows = con.execute("""
        WITH base AS (
            SELECT mint, create_slot FROM tokens
            WHERE has_create AND n_trades >= 3
        ),
        feat AS (
            SELECT b.mint, b.create_slot,
                   count(*)                                      AS n_tr,
                   count(DISTINCT t.trader)                       AS n_uniq,
                   sum(CASE WHEN t.is_buy THEN t.sol ELSE -t.sol END) AS net_sol,
                   sum(t.sol)                                     AS vol_sol,
                   sum(CASE WHEN t.is_buy THEN 1 ELSE 0 END)*1.0
                       / nullif(count(*),0)                       AS buy_share,
                   arg_max(t.price, t.slot)                       AS px_w
            FROM trades t JOIN base b ON b.mint = t.mint
            WHERE t.slot BETWEEN b.create_slot AND b.create_slot + ?
            GROUP BY b.mint, b.create_slot
        ),
        fwd AS (
            SELECT f.mint, arg_max(t.price, t.slot) AS px_h
            FROM feat f JOIN trades t ON t.mint = f.mint
            WHERE t.slot > f.create_slot + ?
              AND t.slot <= f.create_slot + ?
            GROUP BY f.mint
        )
        SELECT f.n_tr, f.n_uniq, f.net_sol, f.vol_sol, f.buy_share,
               f.px_w, w.px_h, f.create_slot
        FROM feat f JOIN fwd w USING (mint)
        WHERE f.px_w > 0 AND f.n_tr >= 3
        ORDER BY f.create_slot
    """, [w_slots, w_slots, w_slots + h_slots]).fetchall()

    if len(rows) < 40:
        out.append(f"only {len(rows)} usable launches — not enough to say anything.")
        out.append("Collect for a few hours and re-run. Under a few hundred samples "
                   "any\ncorrelation you see here is noise wearing a suit.")
        return "\n".join(out)

    names = ["n_trades_60s", "n_unique_60s", "net_sol_60s", "vol_sol_60s",
             "buy_share_60s"]
    split = int(len(rows) * 0.6)
    out.append(f"n = {len(rows)} launches, split chronologically: "
               f"{split} train / {len(rows)-split} holdout.")
    out.append("target = forward return from the price at +60s to the peak price "
               "in the\nfollowing 5 minutes.\n")

    def ic_for(subset):
        ys = [(r[6] / r[5]) - 1.0 for r in subset]
        return [spearman([r[i] for r in subset], ys) for i in range(5)]

    ic_tr, ic_ho = ic_for(rows[:split]), ic_for(rows[split:])
    out.append(table(
        [[names[i], ic_tr[i], ic_ho[i],
          "yes" if (not math.isnan(ic_tr[i]) and not math.isnan(ic_ho[i])
                    and ic_tr[i] * ic_ho[i] > 0) else "NO"]
         for i in range(5)],
        ["feature", "IC (train)", "IC (holdout)", "sign held?"]))
    out.append(
        "\n>> IC is rank correlation with the forward return. Near 0.0 means no "
        "signal.\n"
        "   The column that matters is the last one. A feature whose sign flips\n"
        "   between train and holdout found a pattern in the noise, not in the "
        "market.\n\n"
        "   None of this is tradeable yet — it ignores fees, slippage and the fact\n"
        "   that you cannot act at +60s, you act at +60s plus your lag from "
        "section 6.")
    return "\n".join(out)


ALL = [coverage, funnel, lifetimes, time_to_peak, peak_multiples,
       creator_behaviour, latency, early_window]


def report(con) -> str:
    return "\n".join(fn(con) for fn in ALL)
