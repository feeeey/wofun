"""Command line entry point:  python -m pumpdata <command>"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import shutil
import sys
import time
from pathlib import Path

from . import config, gmgn


def _cmd_gmgn_poll(args) -> int:
    from .gmgn.poll import poll_loop
    return asyncio.run(poll_loop(
        duration=args.duration, every=args.every,
        chains=tuple(c.strip() for c in args.chains.split(",") if c.strip()),
        intervals=tuple(i.strip() for i in args.intervals.split(",") if i.strip()),
        raw_dir=Path(args.gmgn_raw), api_key=args.api_key,
        with_trenches=not args.no_trenches))


def _cmd_gmgn_load(args) -> int:
    from .gmgn.load import load_panel
    load_panel(raw_dir=Path(args.gmgn_raw), db_path=Path(args.db),
               rebuild=args.rebuild)
    return 0


def _model_frame(args):
    from .load import connect
    from .model import features as F
    con = connect(Path(args.db))
    have = con.execute("SELECT count(*) FROM information_schema.tables "
                       "WHERE table_name = 'gmgn_panel'").fetchone()[0]
    if not have:
        con.close()
        print("no gmgn_panel — run `gmgn-poll` then `gmgn-load` first", file=sys.stderr)
        return None, None
    df = F.prepare(con, tf=args.tf, horizon=args.horizon,
                   exec_lag=args.exec_lag, min_liquidity=args.min_liquidity)

    # Universe restriction. Cross-sectional ranks are computed within
    # (chain, poll_id), so removing a chain leaves the remaining chains' ranks
    # untouched -- only the top-K selection pool changes.
    wanted = getattr(args, "chains", None)
    if wanted:
        keep = {c.strip() for c in wanted.split(",") if c.strip()}
        dropped = sorted(set(df["chain"].unique()) - keep)
        df = df[df["chain"].isin(keep)]
        if dropped:
            print(f"universe: kept {sorted(keep)}, dropped {dropped}")
    max_cost = getattr(args, "max_cost", None)
    if max_cost is not None and not df.empty:
        from .paper.costs import PRESETS
        tax = (df["buy_tax"].fillna(0) + df["sell_tax"].fillna(0))
        per_chain = tax.groupby(df["chain"]).mean()
        base = (PRESETS["retail"].fee_bps + PRESETS["retail"].slippage_bps) / 1e4
        too_dear = [c for c, t in per_chain.items() if (t + base) > max_cost]
        if too_dear:
            print(f"universe: dropped {too_dear} for structural cost "
                  f"> {max_cost:.1%} (ex-ante, cost-based)")
            df = df[~df["chain"].isin(too_dear)]
    return con, df


def _cmd_model(args) -> int:
    import pandas as pd
    from .model import train as T
    con, df = _model_frame(args)
    if con is None:
        return 1
    con.close()
    n_lab = int(df["fwd_ret"].notna().sum()) if not df.empty else 0
    print(f"panel rows={len(df)}  labelled={n_lab}  "
          f"snapshots={df['poll_id'].nunique() if not df.empty else 0}  "
          f"tokens={df['address'].nunique() if not df.empty else 0}")
    if n_lab < 50:
        print("\nNot enough labelled rows yet. Each label needs "
              f"{args.exec_lag + args.horizon} snapshots of future data, so keep "
              "`gmgn-poll` running for a while longer.", file=sys.stderr)
        return 1

    kw = dict(n_splits=args.splits, horizon=args.horizon, exec_lag=args.exec_lag,
              embargo=args.embargo, k=args.k, min_train_polls=args.min_train)
    if args.compare:
        print("\n=== walk-forward comparison (all out-of-sample) ===")
        with pd.option_context("display.width", 200, "display.max_columns", 40):
            print(T.compare(df, **kw).to_string(index=False))
        return 0

    scored, out = T.run(df, scorer=args.scorer, **kw)
    if "error" in out:
        print(f"\n{out['error']}", file=sys.stderr)
        return 1
    print(f"\n=== {args.scorer}: walk-forward folds ===")
    print(out["folds"].to_string(index=False))
    print(f"\n=== out-of-sample summary ===")
    for key, val in out["summary"].items():
        print(f"  {key:<18s} {val:.4f}" if isinstance(val, float) else
              f"  {key:<18s} {val}")
    return 0


def _cmd_paper(args) -> int:
    import pandas as pd
    from .model import train as T
    from .paper import engine as E
    from .paper.costs import PRESETS
    con, df = _model_frame(args)
    if con is None:
        return 1
    con.close()
    if df.empty or df["fwd_ret"].notna().sum() < 50:
        print("not enough labelled rows — keep polling", file=sys.stderr)
        return 1

    scored, out = T.run(df, scorer=args.scorer, n_splits=args.splits,
                        horizon=args.horizon, exec_lag=args.exec_lag,
                        embargo=args.embargo, k=args.k,
                        min_train_polls=args.min_train)
    if "error" in out:
        print(out["error"], file=sys.stderr)
        return 1

    tradeable = getattr(args, "trade_chains", None)
    if tradeable:
        keep = {c.strip() for c in tradeable.split(",") if c.strip()}
        held_out = sorted(set(scored["chain"].unique()) - keep)
        scored = scored[scored["chain"].isin(keep)]
        print(f"trained on all chains; executing only {sorted(keep)}"
              + (f" (not trading {held_out})" if held_out else ""))

    print(f"=== paper trading `{args.scorer}` on out-of-sample scores ===")
    print(f"    top-{args.k} per snapshot, hold {args.horizon} snapshots, "
          f"capital ${args.capital:,.0f}\n")
    sens = E.cost_sensitivity(scored, PRESETS, k=args.k, horizon=args.horizon,
                              capital=args.capital)
    show = ["preset", "n_trades", "win_rate_net", "mean_gross_ret",
            "mean_cost_frac", "mean_net_ret", "return_on_capital",
            "edge_eaten_by_costs"]
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(sens[[c for c in show if c in sens.columns]].to_string(index=False))
    print("\n>> `frictionless` is what a naive backtest reports. `retail` is what "
          "you\n   would actually get. If the sign differs between them, the "
          "strategy is\n   a cost-structure problem, not an alpha problem.")

    res = E.simulate(scored, k=args.k, horizon=args.horizon,
                     capital=args.capital, cost=PRESETS[args.preset],
                     use_vetoes=args.vetoes)
    if res.stats.get("n_trades"):
        print(f"\n=== detail for preset `{args.preset}` ===")
        for key, val in res.stats.items():
            print(f"  {key:<20s} {val:.4f}" if isinstance(val, float)
                  else f"  {key:<20s} {val}")
        edge = res.stats["mean_gross_ret"]
        liq = float(scored["liquidity"].median())
        cap = E.breakeven_notional(liq, edge, PRESETS[args.preset])
        print(f"\n  median pool liquidity ${liq:,.0f}; at this gross edge "
              f"({edge:+.3%})\n  the largest position that still breaks even is "
              f"${cap:,.0f}.")

        chains = E.by_chain(res)
        if not chains.empty:
            print(f"\n=== per-chain ({args.preset}) ===")
            with pd.option_context("display.width", 200, "display.max_columns", 40,
                                   "display.float_format", lambda v: f"{v:,.4f}"):
                print(chains.to_string())
            print("\n>> The aggregate hides this. A chain can rank best on gross "
                  "return and\n   still lose after its own transfer tax — that is "
                  "exactly what a single\n   flat fee assumption would have "
                  "concealed.")

        # itemised cost for one representative position
        row = scored.iloc[len(scored) // 2]
        comp = PRESETS[args.preset].components(
            notional=res.stats.get("n_trades") and
            (args.capital / max(args.horizon, 1) / max(args.k, 1)) or 0.0,
            liquidity=float(row.get("liquidity") or 0.0),
            chain=str(row.get("chain") or "sol"),
            buy_tax=row.get("buy_tax"), sell_tax=row.get("sell_tax"),
            gas_usd_per_tx=row.get("gas_usd_mev" if PRESETS[args.preset].use_mev_tip
                                   else "gas_usd"))
        print(f"\n=== cost breakdown, one median {row.get('chain')} position "
              f"(${args.capital / max(args.horizon,1) / max(args.k,1):,.0f}) ===")
        for key, val in comp.items():
            print(f"  {key:<12s} {val * 100:7.3f}%")

        if res.stats.get("vetoed"):
            print("\n=== tradability vetoes (rejected before ranking) ===")
            for reason, n in res.stats["vetoed"].items():
                print(f"  {reason:<24s} {n}")
    return 0


def _cmd_serve(args) -> int:
    from .web.server import serve
    return serve(host=args.host, port=args.port, db_path=Path(args.db))


def _cmd_collect(args) -> int:
    from .collect import collect
    programs = [config.PUMP_PROGRAM]
    if args.amm:
        programs.append(config.PUMP_AMM_PROGRAM)
    if args.duration:
        print(f"collecting for {args.duration}s "
              f"(commitment={args.commitment}, programs={len(programs)})",
              file=sys.stderr)
    else:
        print("collecting until Ctrl-C", file=sys.stderr)
    asyncio.run(collect(
        duration=args.duration, use_pumpportal=args.pumpportal,
        programs=programs, commitment=args.commitment, raw_dir=Path(args.raw)))
    return 0


def _cmd_load(args) -> int:
    from .load import load
    load(raw_dir=Path(args.raw), db_path=Path(args.db), rebuild=args.rebuild)
    return 0


def _cmd_report(args) -> int:
    from . import analyze
    from .load import connect
    con = connect(Path(args.db))
    if not con.execute("SELECT count(*) FROM information_schema.tables "
                       "WHERE table_name = 'tokens'").fetchone()[0]:
        print("no `tokens` table — run `load` first", file=sys.stderr)
        return 1
    if args.section:
        fns = {f.__name__: f for f in analyze.ALL}
        if args.section not in fns:
            print(f"unknown section. choose from: {', '.join(fns)}", file=sys.stderr)
            return 1
        print(fns[args.section](con))
    else:
        print(analyze.report(con))
    con.close()
    return 0


def _cmd_sql(args) -> int:
    from .load import connect
    con = connect(Path(args.db))
    con.sql(args.query).show(max_rows=args.limit)
    con.close()
    return 0


def _cmd_compact(args) -> int:
    """gzip raw files that are no longer being appended to (~10x smaller)."""
    raw = Path(args.raw)
    cutoff = time.strftime("%Y%m%d%H", time.gmtime(time.time()))
    n = 0
    for path in sorted(raw.glob("events-*.jsonl")):
        if path.stem.split("-")[-1] >= cutoff:
            continue                              # still the live hour
        with path.open("rb") as fin, gzip.open(str(path) + ".gz", "wb") as fout:
            shutil.copyfileobj(fin, fout)
        path.unlink()
        n += 1
    print(f"compacted {n} file(s)")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="pumpdata", description=__doc__)
    p.add_argument("--raw", default=str(config.RAW_DIR), help="raw JSONL directory")
    p.add_argument("--db", default=str(config.DB_PATH), help="duckdb path")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="stream events into the raw log")
    c.add_argument("--duration", type=float, default=None,
                   help="seconds to run (default: until Ctrl-C)")
    c.add_argument("--pumpportal", action="store_true",
                   help="also run the PumpPortal socket as an independent launch count")
    c.add_argument("--amm", action="store_true",
                   help="also subscribe to PumpSwap AMM (post-graduation trades)")
    c.add_argument("--commitment", default="confirmed",
                   choices=["processed", "confirmed", "finalized"])
    c.set_defaults(func=_cmd_collect)

    l = sub.add_parser("load", help="raw JSONL -> duckdb")
    l.add_argument("--rebuild", action="store_true",
                   help="wipe derived tables and reload every raw file")
    l.set_defaults(func=_cmd_load)

    r = sub.add_parser("report", help="print the Stage-1 findings")
    r.add_argument("--section", default=None,
                   help="one of: coverage funnel lifetimes time_to_peak "
                        "peak_multiples creator_behaviour latency early_window")
    r.set_defaults(func=_cmd_report)

    s = sub.add_parser("sql", help="run a query against the database")
    s.add_argument("query")
    s.add_argument("--limit", type=int, default=40)
    s.set_defaults(func=_cmd_sql)

    k = sub.add_parser("compact", help="gzip completed raw hours")
    k.set_defaults(func=_cmd_compact)

    g = sub.add_parser("gmgn-poll",
                       help="poll GMGN multi-chain trending into a point-in-time panel")
    g.add_argument("--duration", type=float, default=None, help="seconds (default: forever)")
    g.add_argument("--every", type=float, default=60.0, help="seconds between snapshots")
    g.add_argument("--chains", default=",".join(gmgn.CHAINS),
                   help=f"comma separated; available: {','.join(gmgn.ALL_CHAINS)}")
    g.add_argument("--intervals", default="1m,1h",
                   help="trending windows to snapshot, comma separated")
    g.add_argument("--gmgn-raw", default=str(config.GMGN_RAW_DIR))
    g.add_argument("--no-trenches", action="store_true")
    g.add_argument("--api-key", default=None,
                   help="defaults to $GMGN_API_KEY, else the public demo key")
    g.set_defaults(func=_cmd_gmgn_poll)

    gl = sub.add_parser("gmgn-load", help="GMGN snapshots -> duckdb panel")
    gl.add_argument("--gmgn-raw", default=str(config.GMGN_RAW_DIR))
    gl.add_argument("--rebuild", action="store_true")
    gl.set_defaults(func=_cmd_gmgn_load)

    def _model_args(p):
        p.add_argument("--tf", default="1h", help="which trending window to model")
        p.add_argument("--horizon", type=int, default=5, help="hold, in snapshots")
        p.add_argument("--exec-lag", type=int, default=1,
                       help="snapshots between decision and fill (>=1; 0 is lookahead)")
        p.add_argument("--embargo", type=int, default=2)
        p.add_argument("--splits", type=int, default=4)
        p.add_argument("--k", type=int, default=5, help="positions per snapshot")
        p.add_argument("--min-liquidity", type=float, default=1000.0)
        p.add_argument("--min-train", type=int, default=10,
                       help="minimum training snapshots before the first fold")
        p.add_argument("--scorer", default="gbm",
                       choices=["momentum", "gbm", "logistic"])
        p.add_argument("--chains", default=None,
                       help="restrict the universe, e.g. sol,robinhood. "
                            "Exclude a chain for a STRUCTURAL reason (its cost "
                            "exceeds your edge), never because it lost money in "
                            "this sample -- that is selection on the outcome.")
        p.add_argument("--max-cost", type=float, default=None,
                       help="drop chains whose mean round-trip cost exceeds this "
                            "fraction (ex-ante rule, applied before any returns)")

    m = sub.add_parser("model", help="walk-forward train + evaluate the momentum model")
    _model_args(m)
    m.add_argument("--compare", action="store_true",
                   help="run every scorer under the identical protocol")
    m.set_defaults(func=_cmd_model)

    pp = sub.add_parser("paper", help="paper-trade the out-of-sample scores")
    _model_args(pp)
    pp.add_argument("--capital", type=float, default=1000.0)
    pp.add_argument("--preset", default="retail",
                    choices=["retail", "equipped", "frictionless", "retail_no_tax"])
    pp.add_argument("--trade-chains", default=None,
                    help="restrict EXECUTION to these chains while still "
                         "TRAINING on every chain. Learning from a chain you "
                         "refuse to trade is not a contradiction -- it is how "
                         "the model learns what bad looks like.")
    pp.add_argument("--vetoes", action="store_true",
                    help="apply chain-aware tradability gates (honeypot, tax, "
                         "concentration) before ranking")
    pp.set_defaults(func=_cmd_paper)

    w = sub.add_parser("serve", help="local read-only web console")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8787)
    w.set_defaults(func=_cmd_serve)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
