"""
Report charts and tables from ALNS / DSAC results (docs/alns.md section 9.5).

    python plot_results.py --run_dir results/20261207-2240_baseline
    python plot_results.py --run_dir results/<baseline> results/<dsac> --out results/figures_so_sanh
    (add --days 25.09.2026 --seeds 3 to plot only a subset)

Reads summary.csv, routes.csv, stops.csv, runs/*.json from one or more run folders (merged,
distinguished by the method column; only valid rows are used). Writes to <first run_dir>/figures/ or --out:
    1_tong_hop.png               vehicles, extra splits, km, overtime, F, % improvement over stage 1
                                 per day and method (mean ± std over seeds)
    2_hoi_tu_<day>.png           stage-2 F_best by iteration and by second: mean ± std per
                                 method (thin lines: individual seeds, same colour)
    3_operator.png               outcome shares of each destroy / repair / degree, one row per method
    4_tuyen.png                  route load % and route duration per day, by method
    5_ban_do_<day>_<method>.png  route map (lowest seed), with the depot
    6_gantt_<day>_<method>.png   driving times per vehicle (lowest seed); blue NPP, red retail, purple mixed routes
    7_giai_doan_1.png            vehicles and request bank by iteration in stage 1 (shared by all methods, D26)
    tables/tong_hop.csv          mean ± std per day × method (for the report)
    tables/wilcoxon.csv          paired Wilcoxon tests (same day, same seed) between each pair of methods
"""
import argparse
import glob
import itertools
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

METRICS = [("N", "vehicles"), ("splits_opt", "extra splits"), ("km", "km"),
           ("overtime", "overtime (min)"), ("F", "F"), ("improvement_pct", "% improvement of F")]
OUTCOMES = ["best", "better", "accepted", "rejected", "failed"]
ROUTE_COLOR = {"npp": "tab:blue", "retail": "tab:red", "mixed": "tab:purple"}


# ------------------------------------------------------------ load data
def load(run_dirs, days=None, seeds=None):
    read = lambda name: pd.concat([pd.read_csv(os.path.join(d, name)) for d in run_dirs],
                                  ignore_index=True)
    S = read("summary.csv")
    if "valid" in S:
        bad = S[~S.valid.astype(bool)]
        if len(bad):
            print(f"Dropping {len(bad)} infeasible runs: {list(zip(bad.instance, bad.method, bad.seed))}")
        S = S[S.valid.astype(bool)]
    if days:
        S = S[S.day.isin(days)]
    if seeds is not None:
        S = S[S.seed < seeds]
    ok = set(zip(S.instance, S.method, S.seed))
    keep = lambda T: T[[k in ok for k in zip(T.instance, T.method, T.seed)]]
    R, P = keep(read("routes.csv")), keep(read("stops.csv"))
    runs = [json.load(open(f, encoding="utf-8")) for d in run_dirs
            for f in sorted(glob.glob(os.path.join(d, "runs", "*.json")))]
    runs = [r for r in runs if (r["meta"]["instance"], r["meta"]["method"], r["meta"]["seed"]) in ok]
    return S, R, P, runs


def method_colors(methods):
    cmap = plt.get_cmap("tab10")
    return {m: cmap(i % 10) for i, m in enumerate(methods)}


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=120)
    plt.close(fig)


# ------------------------------------------------------------ 1. summary
def chart_summary(S, out, colors):
    methods, days = list(colors), sorted(S.day.unique())
    g = S.groupby(["day", "method"])[[c for c, _ in METRICS]].agg(["mean", "std"]).fillna(0)
    fig, axs = plt.subplots(2, 3, figsize=(16, 7))
    w = 0.8 / len(methods)
    for ax, (col, title) in zip(axs.flat, METRICS):
        for j, m in enumerate(methods):
            x = [i + j * w for i in range(len(days))]
            val = [g.loc[(d, m), (col, "mean")] if (d, m) in g.index else np.nan for d in days]
            err = [g.loc[(d, m), (col, "std")] if (d, m) in g.index else 0 for d in days]
            ax.bar(x, val, w, yerr=err, capsize=2, label=m, color=colors[m])
        ax.set_xticks([i + 0.4 - w / 2 for i in range(len(days))], days, rotation=60, fontsize=7)
        ax.set_title(title)
    axs[0, 0].legend(fontsize=7)
    save(fig, out, "1_tong_hop.png")


# ------------------------------------------------------------ 2. convergence
def _mean_band(traces, xcol, grid):
    """Interpolate each seed's F_best onto a common grid; keep the last value after stopping."""
    Y = np.array([np.interp(grid, t[xcol], t["F_best"]) for t in traces])
    return Y.mean(axis=0), Y.std(axis=0)


def chart_convergence(runs, out, colors):
    for day in sorted({r["meta"]["day"] for r in runs}):
        fig, axs = plt.subplots(1, 2, figsize=(13, 4))
        for m in colors:
            traces = [pd.DataFrame(r["stage2"]["trace"]) for r in runs
                      if r["meta"]["day"] == day and r["meta"]["method"] == m and r["stage2"]["trace"]]
            if not traces:
                continue
            for ax, xcol in zip(axs, ["iter", "sec"]):
                grid = np.linspace(0, max(t[xcol].max() for t in traces), 200)
                mu, sd = _mean_band(traces, xcol, grid)
                ax.plot(grid, mu, color=colors[m], label=f"{m} (n={len(traces)})")
                ax.fill_between(grid, mu - sd, mu + sd, color=colors[m], alpha=0.2)
                for t in traces:
                    ax.plot(t[xcol], t["F_best"], color=colors[m], lw=0.5, alpha=0.3)
        for ax, lab in zip(axs, ["iteration (stage 2)", "seconds (stage 2)"]):
            ax.set_xlabel(lab)
            ax.set_ylabel("F_best")
            ax.legend(fontsize=7)
        fig.suptitle(f"Convergence {day}: mean ± std over seeds")
        save(fig, out, f"2_hoi_tu_{day}.png")


# ------------------------------------------------------------ 3. operator
def chart_operators(runs, out, colors):
    methods = [m for m in colors if any(r["meta"]["method"] == m for r in runs)]
    fig, axs = plt.subplots(len(methods), 3, figsize=(16, 3.5 * len(methods)), squeeze=False)
    for i, m in enumerate(methods):
        for j, kind in enumerate(["destroy", "repair", "degree"]):
            tot = {}
            for r in runs:
                if r["meta"]["method"] != m:
                    continue
                for name, c in r["stage2"]["operators"][kind].items():
                    t = tot.setdefault(name, dict.fromkeys(OUTCOMES, 0))
                    for k in OUTCOMES:
                        t[k] += c.get(k, 0)
            df = pd.DataFrame(tot).T[OUTCOMES]
            share = 100 * df.sum(axis=1) / max(df.values.sum(), 1)
            df.div(df.sum(axis=1).clip(lower=1), axis=0).mul(100).plot.barh(
                stacked=True, ax=axs[i, j], legend=False)
            axs[i, j].set_yticks(range(len(df)), [f"{n} ({s:.0f}%)" for n, s in zip(df.index, share)],
                                 fontsize=7)
            axs[i, j].set_title(f"{m}: {kind} (% of outcomes; brackets: % of selections)", fontsize=9)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=len(OUTCOMES), fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(out, "3_operator.png"), dpi=120)
    plt.close(fig)


# ------------------------------------------------------------ 4. routes
def chart_routes(R, out, colors):
    methods, days = list(colors), sorted(R.day.unique())
    fig, axs = plt.subplots(1, 2, figsize=(15, 4))
    w = 0.8 / len(methods)
    for ax, col in zip(axs, ["load_pct", "duration"]):
        for j, m in enumerate(methods):
            data = [R[(R.day == d) & (R.method == m)][col].to_numpy() for d in days]
            pos = [i + j * w for i in range(len(days))]
            bp = ax.boxplot([x if len(x) else [np.nan] for x in data], positions=pos, widths=w * 0.9,
                            patch_artist=True, manage_ticks=False, flierprops={"markersize": 2})
            for b in bp["boxes"]:
                b.set_facecolor(colors[m])
                b.set_alpha(0.6)
            ax.plot([], [], color=colors[m], lw=6, alpha=0.6, label=m)
        ax.set_xticks([i + 0.4 - w / 2 for i in range(len(days))], days, rotation=60, fontsize=7)
        ax.set_title({"load_pct": "load % per route", "duration": "route duration (min)"}[col])
    axs[1].axhline(480, ls="--", c="r", lw=0.8, label="480 (overtime starts)")
    axs[1].axhline(720, ls=":", c="k", lw=0.8, label="720 (cap D23)")
    axs[1].legend(fontsize=7)
    save(fig, out, "4_tuyen.png")


# ------------------------------------------------------------ 5, 6. maps and Gantt
def route_palette(n):
    base = list(plt.get_cmap("tab20").colors)
    if n <= len(base):
        return base[:n]
    return [plt.get_cmap("hsv")(i / n) for i in range(n)]


def chart_map(p, r, day, m, out):
    fig, ax = plt.subplots(figsize=(7, 7))
    depot = None
    if "depot_lat" in r and r.depot_lat.notna().any():
        depot = (float(r.depot_lat.dropna().iloc[0]), float(r.depot_lng.dropna().iloc[0]))
    rids = sorted(p.route_id.unique())
    for (rid, q), col in zip(p.sort_values("seq").groupby("route_id"), route_palette(len(rids))):
        lat, lng = list(q.lat), list(q.lng)
        if depot:
            lat, lng = [depot[0]] + lat + [depot[0]], [depot[1]] + lng + [depot[1]]
        ax.plot(lng, lat, "-", color=col, lw=0.8)
        ax.plot(q.lng, q.lat, "o", color=col, ms=2.5)
    if depot:
        ax.plot(depot[1], depot[0], "k*", ms=14, label="depot")
        ax.legend(fontsize=7)
    lat0 = depot[0] if depot else float(p.lat.mean())
    ax.set_aspect(1.0 / math.cos(math.radians(lat0)))     # same km scale on both axes
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(f"Routes {day} – {m} ({len(rids)} vehicles)")
    save(fig, out, f"5_ban_do_{day}_{m}.png")


def chart_gantt(r, day, m, out):
    r = r.sort_values("departure")
    fig, ax = plt.subplots(figsize=(10, 0.28 * len(r) + 1.5))
    for i, x in enumerate(r.itertuples()):
        ax.barh(i, x.duration, left=x.departure, color=ROUTE_COLOR.get(x.type, "grey"))
        if x.duration > 480:
            ax.plot([x.departure + 480] * 2, [i - 0.4, i + 0.4], "k-", lw=1)
    handles = [Patch(color=c, label=t) for t, c in ROUTE_COLOR.items()]
    handles.append(plt.Line2D([], [], color="k", lw=1, label="480-min mark"))
    ax.legend(handles=handles, fontsize=7, loc="lower right")
    ax.set_xlabel("minutes from 00:00 (> 1440 = next day)")
    ax.set_ylabel("xe")
    ax.set_title(f"Driving times per vehicle {day} – {m}")
    save(fig, out, f"6_gantt_{day}_{m}.png")


def chart_maps(R, P, out):
    for (day, m), p in P.groupby(["day", "method"]):
        seed = p.seed.min()
        p = p[p.seed == seed]
        r = R[(R.day == day) & (R.method == m) & (R.seed == seed)]
        chart_map(p, r, day, m, out)
        chart_gantt(r, day, m, out)


# ------------------------------------------------------------ 7. stage 1
def chart_stage1(runs, out):
    """stage1.trace is the list of attempts to drop a vehicle: n_routes_try, iter_end, bank_end, success."""
    first = {}
    for r in runs:
        if r.get("stage1", {}).get("trace"):
            first.setdefault(r["meta"]["day"], (r["summary"].get("N0"), r["stage1"]["trace"]))
    if not first:
        return
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    for i, (day, (n0, tr)) in enumerate(sorted(first.items())):
        col = plt.get_cmap("tab10")(i % 10)
        xs, ns = [0], [n0 if n0 is not None else tr[0]["n_routes_try"] + 1]
        for a in tr:
            if a["success"]:
                xs.append(a["iter_end"])
                ns.append(a["n_routes_try"])
        xs.append(tr[-1]["iter_end"])
        ns.append(ns[-1])
        axs[0].step(xs, ns, where="post", color=col, label=day)
        for a in tr:
            axs[1].plot(a["iter_end"], a["bank_end"], "o" if a["success"] else "x", color=col)
        axs[1].plot([], [], "-", color=col, label=day)
    axs[0].set_ylabel("vehicles in the best feasible solution")
    axs[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axs[1].set_ylabel("bank at the end of each attempt (o: success, x: failure)")
    for ax in axs:
        ax.set_xlabel("iteration (stage 1)")
        ax.legend(fontsize=7)
    fig.suptitle("Stage 1: vehicle reduction (once per day, seed 0, D26)")
    save(fig, out, "7_giai_doan_1.png")


# ------------------------------------------------------------ tables
def table_summary(S, out):
    cols = [c for c, _ in METRICS] + ["sec"]
    g = S.groupby(["day", "method"])[cols].agg(["mean", "std", "count"])
    rows = []
    for (day, m), x in g.iterrows():
        row = {"day": day, "method": m, "n_seeds": int(x[(cols[0], "count")])}
        for c in cols:
            mu, sd = x[(c, "mean")], x[(c, "std")]
            row[c] = f"{mu:.2f} ± {0 if pd.isna(sd) else sd:.2f}"
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "tong_hop.csv"), index=False, encoding="utf-8-sig")


def wilcoxon(x, y):
    """Paired two-sided Wilcoxon signed-rank test (no scipy needed). Pairs with zero difference are dropped.
    n <= 25 without ties: exact p; otherwise normal approximation with tie correction.
    Return (n, W+, p)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[np.abs(d) > 1e-9]
    n = len(d)
    if n == 0:
        return 0, 0.0, 1.0
    rank = pd.Series(np.abs(d)).rank(method="average").to_numpy()
    w_plus = float(rank[d > 0].sum())
    ties = pd.Series(rank).value_counts()
    if n <= 25 and (ties == 1).all():
        total = n * (n + 1) // 2
        cnt = np.zeros(total + 1)
        cnt[0] = 1
        for k in range(1, n + 1):                       # number of subsets of {1..n} with sum = s
            cnt[k:] = cnt[k:] + cnt[:-k].copy()
        cdf = np.cumsum(cnt) / cnt.sum()
        w = int(round(w_plus))
        lo = cdf[w]
        hi = 1.0 - (cdf[w - 1] if w > 0 else 0.0)
        return n, w_plus, float(min(1.0, 2 * min(lo, hi)))
    mu = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - float(((ties ** 3) - ties).sum()) / 48
    z = (abs(w_plus - mu) - 0.5) / math.sqrt(max(var, 1e-12))
    return n, w_plus, float(math.erfc(max(z, 0.0) / math.sqrt(2)))


def table_wilcoxon(S, out):
    rows = []
    for a, b in itertools.combinations(sorted(S.method.unique()), 2):
        A = S[S.method == a].set_index(["instance", "seed"])
        B = S[S.method == b].set_index(["instance", "seed"])
        common = A.index.intersection(B.index)
        for col in ["F", "N", "splits", "km", "overtime"]:
            x, y = A.loc[common, col], B.loc[common, col]
            n, w, p = wilcoxon(x, y)
            rows.append({"A": a, "B": b, "metric": col, "pairs": len(common), "n_nonzero": n,
                         "mean_A": round(x.mean(), 3), "mean_B": round(y.mean(), 3),
                         "A_better": int((x < y).sum()), "B_better": int((x > y).sum()),
                         "W_plus": w, "p_value": round(p, 5)})
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out, "wilcoxon.csv"), index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", nargs="+", required=True,
                    help="one or more run folders, e.g. results/20261207-2240_baseline")
    ap.add_argument("--out", default=None, help="default <first run_dir>/figures")
    ap.add_argument("--days", nargs="*", default=None, help="plot only these days, e.g. 25.09.2026")
    ap.add_argument("--seeds", type=int, default=None, help="only use seeds below this value")
    a = ap.parse_args()
    a.out = a.out or os.path.join(a.run_dir[0], "figures")
    tables = os.path.join(a.out, "tables")
    os.makedirs(tables, exist_ok=True)
    S, R, P, runs = load(a.run_dir, a.days, a.seeds)
    if S.empty:
        print("No valid runs.")
        return
    colors = method_colors(sorted(S.method.unique()))
    chart_summary(S, a.out, colors)
    chart_convergence(runs, a.out, colors)
    chart_operators(runs, a.out, colors)
    chart_routes(R, a.out, colors)
    chart_maps(R, P, a.out)
    chart_stage1(runs, a.out)
    table_summary(S, tables)
    table_wilcoxon(S, tables)
    print("Figures written to", a.out)


if __name__ == "__main__":
    main()
