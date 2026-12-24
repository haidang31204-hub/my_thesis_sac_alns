"""
Load and filter results for Visualize (maps and charts).

Source: the run folders in results/ (each with summary.csv, routes.csv, stops.csv,
runs/*.json; see alns/vrp/outputs.py). Folders can be given with --run_dir; if empty,
all of results/ is scanned.

Filters: day (--days 21.09.2026 23.09.2026), seed (--seeds 0 2 4), method / baseline type
(--methods roulette random dsac_standalone dsac_gat). Only valid runs are used.
If the same (day, method, seed) appears in several folders (e.g. a rerun), the NEWEST folder is used
(folder names start with date-time) and a warning is printed.
"""
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # SAC-ALNS folder
VIS = os.path.dirname(os.path.abspath(__file__))                       # Visualize folder

METHOD_LABEL = {"roulette": "ALNS roulette", "random": "ALNS RAN (random)",
                "dsac_standalone": "DSAC", "dsac_gat": "DSAC-GAT"}



def thesis_dir():
    """Thesis figure folder: <Thesis>/Report/thesis_draft/figures. Falls back to Visualize/thesis if not found."""
    d = os.path.normpath(os.path.join(ROOT, "..", "..", "..", "Report", "thesis_draft"))
    if os.path.isdir(d):
        return os.path.join(d, "figures")
    print(f"[warning] {d} not found; writing to Visualize/thesis")
    return os.path.join(VIS, "thesis")


def add_selection_args(ap):
    """Data-selection options shared by maps.py and charts.py."""
    ap.add_argument("--run_dir", nargs="*", default=None,
                    help="run folder(s); empty = scan every folder in --results")
    ap.add_argument("--results", default=os.path.join(ROOT, "results"),
                    help="folder holding the run folders (default SAC-ALNS/results)")
    ap.add_argument("--days", nargs="*", default=None, help="e.g. 21.09.2026 23.09.2026; empty = all days")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="e.g. 0 1 2; empty = all seeds")
    ap.add_argument("--methods", nargs="*", default=None,
                    help="baseline / method type: roulette random dsac_standalone dsac_gat; "
                         "empty = all")
    ap.add_argument("--list", action="store_true", help="only list the available data and exit")
    return ap


def run_dirs(args):
    if args.run_dir:
        dirs = [os.path.abspath(d) for d in args.run_dir]
    else:
        dirs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.results, "*", "summary.csv")))
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "summary.csv"))]
    if not dirs:
        raise SystemExit(f"No result folders (summary.csv) found in {args.results}")
    return dirs


def _read(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
    T = pd.read_csv(p, encoding="utf-8-sig")
    T["run_dir"] = os.path.basename(d)
    return T


def load(args, need=("summary", "routes", "stops", "runs")):
    """Return the filtered (S, R, P, runs). S: summary, R: routes, P: stops, runs: list of per-run JSON."""
    dirs = run_dirs(args)
    S = pd.concat([t for t in (_read(d, "summary.csv") for d in dirs) if t is not None], ignore_index=True)
    if "valid" in S:
        bad = S[~S.valid.astype(bool)]
        if len(bad):
            print(f"Dropping {len(bad)} infeasible runs")
        S = S[S.valid.astype(bool)]
    S["day"] = S["day"].astype(str)
    if args.days:
        S = S[S.day.isin(args.days)]
    if args.seeds is not None:
        S = S[S.seed.isin(args.seeds)]
    if args.methods:
        S = S[S.method.isin(args.methods)]

    # the same (day, method, seed) in several folders: keep the newest folder
    S = S.sort_values("run_dir")
    dup = S.duplicated(["instance", "method", "seed"], keep="last")
    if dup.any():
        for _, r in S[dup].iterrows():
            print(f"[warning] {r.day} {r.method} seed {r.seed}: found in several folders, dropping the copy in {r.run_dir}")
        S = S[~dup]
    S = S.sort_values(["day", "method", "seed"]).reset_index(drop=True)
    keys = set(zip(S.instance, S.method, S.seed, S.run_dir))

    def keep(T):
        if T is None or T.empty:
            return T
        return T[[k in keys for k in zip(T.instance, T.method, T.seed, T.run_dir)]].reset_index(drop=True)

    used = sorted(set(S.run_dir))
    R = P = None
    if "routes" in need:
        R = keep(pd.concat([t for t in (_read(args_dir(dirs, u), "routes.csv") for u in used)
                            if t is not None], ignore_index=True)) if used else None
    if "stops" in need:
        tabs = [t for t in (_read(args_dir(dirs, u), "stops.csv") for u in used) if t is not None]
        P = keep(pd.concat(tabs, ignore_index=True)) if tabs else None
    runs = []
    if "runs" in need:
        for u in used:
            for f in sorted(glob.glob(os.path.join(args_dir(dirs, u), "runs", "*.json"))):
                j = json.load(open(f, encoding="utf-8"))
                m = j["meta"]
                if (m["instance"], m["method"], m["seed"], u) in keys:
                    runs.append(j)
    for T in (R, P):
        if T is not None and "day" in T:
            T["day"] = T["day"].astype(str)
    return S, R, P, runs


def args_dir(dirs, base):
    for d in dirs:
        if os.path.basename(d) == base:
            return d
    raise KeyError(base)


def print_available(S):
    if S.empty:
        print("No runs match the filters.")
        return
    print(f"{'day':12s} {'method':18s} seed (folder)")
    for (day, m), g in S.groupby(["day", "method"]):
        seeds = ", ".join(f"{s} ({d})" for s, d in zip(g.seed, g.run_dir))
        print(f"{day:12s} {m:18s} {seeds}")


def fmt_min(x):
    """Minutes from 00:00 of the delivery day -> 'HH:MM' (adds ' (+1)' for the next day)."""
    if x is None or pd.isna(x):
        return "-"
    x = float(x)
    day, rem = divmod(int(round(x)), 1440)
    s = f"{rem // 60:02d}:{rem % 60:02d}"
    return s + (f" (+{day})" if day else "")
