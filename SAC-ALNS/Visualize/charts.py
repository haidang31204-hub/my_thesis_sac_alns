"""
Chart và bảng báo cáo (PNG / CSV), dùng lại các hàm vẽ của plot_results.py nhưng thêm bộ lọc
ngày / seed / phương pháp và ghi vào Visualize/charts/<tên>/.

    # từ thư mục SAC-ALNS
    python -m Visualize.charts --list
    python -m Visualize.charts --name baseline                              # mọi ngày, mọi seed, mọi phương pháp
    python -m Visualize.charts --name so_sanh --methods roulette random dsac_standalone
    python -m Visualize.charts --name ngay_lon --days 21.09.2026 23.09.2026 --seeds 0 1 2
    python -m Visualize.charts --name baseline --static_maps               # thêm bản đồ PNG đường thẳng

Kết quả trong Visualize/charts/<tên>/:
    1_tong_hop.png, 2_hoi_tu_<ngày>.png, 3_operator.png, 4_tuyen.png,
    6_gantt_<ngày>_<phương pháp>.png (seed nhỏ nhất), 7_giai_doan_1.png,
    5_ban_do_<ngày>_<phương pháp>.png (chỉ khi --static_maps; bản đồ tương tác: Visualize.maps),
    tables/tong_hop.csv, tables/wilcoxon.csv, chon.txt (bộ lọc và thư mục đã dùng).
Ý nghĩa từng chart: docstring của plot_results.py.
"""
import argparse
import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Visualize.common import ROOT, VIS, add_selection_args, load, print_available

sys.path.insert(0, ROOT)
import plot_results as pr      # noqa: E402  (hàm vẽ dùng chung với plot_results.py)


def main():
    ap = add_selection_args(argparse.ArgumentParser(description=__doc__,
                                                    formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--name", default="tong_hop", help="tên thư mục con trong Visualize/charts")
    ap.add_argument("--out", default=None, help="ghi đè thư mục ra (mặc định Visualize/charts/<tên>)")
    ap.add_argument("--static_maps", action="store_true",
                    help="vẽ thêm bản đồ PNG đường thẳng (seed nhỏ nhất mỗi ngày / phương pháp)")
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
        f.write(f"ngày: {args.days or 'tất cả'}\nseed: {args.seeds if args.seeds is not None else 'tất cả'}\n"
                f"phương pháp: {args.methods or 'tất cả'}\nthư mục kết quả:\n")
        for d in sorted(set(S.run_dir)):
            f.write(f"  {d}\n")
        f.write(f"số lần chạy: {len(S)}\n")
    print(f"Đã vẽ {len(S)} lần chạy ({', '.join(sorted(S.method.unique()))}) vào {out}")


if __name__ == "__main__":
    main()
