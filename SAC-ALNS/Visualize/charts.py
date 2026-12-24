"""
Report charts and tables (PNG / CSV). Reuses the plotting functions of plot_results.py and adds
day / seed / method filters; output goes to Visualize/charts/<name>/.

    # from the SAC-ALNS folder
    python -m Visualize.charts --list
    python -m Visualize.charts --name baseline                              # all days, seeds and methods
    python -m Visualize.charts --name so_sanh --methods roulette random dsac_standalone
    python -m Visualize.charts --name ngay_lon --days 21.09.2026 23.09.2026 --seeds 0 1 2
    python -m Visualize.charts --name baseline --static_maps               # also static PNG maps (straight lines)

Output in Visualize/charts/<name>/:
    1_tong_hop.png, 2_hoi_tu_<day>.png, 3_operator.png, 4_tuyen.png,
    6_gantt_<day>_<method>.png (lowest seed), 7_giai_doan_1.png,
    5_ban_do_<day>_<method>.png (only with --static_maps; interactive maps: Visualize.maps),
    tables/tong_hop.csv, tables/wilcoxon.csv, chon.txt (filters and folders used).
What each chart shows: see the docstring of plot_results.py.
"""
import argparse
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Visualize.common import ROOT, VIS, add_selection_args, load, print_available

sys.path.insert(0, ROOT)
import plot_results as pr      # noqa: E402  (plotting functions shared with plot_results.py)


def main():
    ap = add_selection_args(argparse.ArgumentParser(description=__doc__,
                                                    formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--name", default="tong_hop", help="subfolder name in Visualize/charts")
    ap.add_argument("--out", default=None, help="override the output folder (default Visualize/charts/<name>)")
    ap.add_argument("--static_maps", action="store_true",
                    help="also draw static PNG maps with straight lines (lowest seed per day / method)")
    args = ap.parse_args()

    S, R, P, runs = load(args)
    if args.list or S.empty:
        print_available(S)
        return
    out = args.out or os.path.join(VIS, "charts", args.name)
    tables = os.path.join(out, "tables")
    os.makedirs(tables, exist_ok=True)

    colors = pr.method_colors(sorted(S.method.unique()))
    pr.chart_summary(S, out, colors)
    pr.chart_convergence(runs, out, colors)
    pr.chart_operators(runs, out, colors)
    pr.chart_routes(R, out, colors)
    for (day, m), r in R.groupby(["day", "method"]):
        seed = r.seed.min()
        r = r[r.seed == seed]
        pr.chart_gantt(r, day, m, out)
        if args.static_maps and P is not None:
            pr.chart_map(P[(P.day == day) & (P.method == m) & (P.seed == seed)], r, day, m, out)
    pr.chart_stage1(runs, out)
    pr.table_summary(S, tables)
    pr.table_wilcoxon(S, tables)

    with open(os.path.join(out, "chon.txt"), "w", encoding="utf-8") as f:
        f.write(f"days: {args.days or 'all'}\nseeds: {args.seeds if args.seeds is not None else 'all'}\n"
                f"methods: {args.methods or 'all'}\nresult folders:\n")
        for d in sorted(set(S.run_dir)):
            f.write(f"  {d}\n")
        f.write(f"runs: {len(S)}\n")
    print(f"Plotted {len(S)} runs ({', '.join(sorted(S.method.unique()))}) to {out}")


if __name__ == "__main__":
    main()
