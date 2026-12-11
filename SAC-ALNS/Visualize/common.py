"""
Đọc và lọc kết quả cho Visualize (bản đồ và chart).

Nguồn: các thư mục đợt chạy trong results/ (mỗi thư mục có summary.csv, routes.csv, stops.csv,
runs/*.json; xem alns/vrp/outputs.py). Có thể chỉ định thư mục bằng --run_dir, hoặc để trống thì
quét toàn bộ results/.

Lọc theo: ngày (--days 21.09.2026 23.09.2026), seed (--seeds 0 2 4), phương pháp / loại baseline
(--methods roulette random dsac_standalone dsac_gat). Chỉ lấy lần chạy hợp lệ (valid).
Nếu cùng (ngày, phương pháp, seed) có ở nhiều thư mục (vd chạy lại), lấy thư mục MỚI NHẤT
(tên thư mục bắt đầu bằng ngày-giờ) và in ra cảnh báo.
"""
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # thư mục SAC-ALNS
VIS = os.path.dirname(os.path.abspath(__file__))                       # thư mục Visualize

METHOD_LABEL = {"roulette": "ALNS roulette", "random": "ALNS RAN (ngẫu nhiên)",
                "dsac_standalone": "DSAC", "dsac_gat": "DSAC-GAT"}


def add_selection_args(ap):
    """Các tùy chọn chọn dữ liệu, dùng chung cho maps.py và charts.py."""
    ap.add_argument("--run_dir", nargs="*", default=None,
                    help="thư mục đợt chạy; bỏ trống = quét mọi thư mục trong --results")
    ap.add_argument("--results", default=os.path.join(ROOT, "results"),
                    help="thư mục chứa các đợt chạy (mặc định SAC-ALNS/results)")
    ap.add_argument("--days", nargs="*", default=None, help="vd 21.09.2026 23.09.2026; bỏ trống = mọi ngày")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="vd 0 1 2; bỏ trống = mọi seed")
    ap.add_argument("--methods", nargs="*", default=None,
                    help="loại baseline / phương pháp: roulette random dsac_standalone dsac_gat; "
                         "bỏ trống = tất cả")
    ap.add_argument("--list", action="store_true", help="chỉ liệt kê dữ liệu có sẵn rồi thoát")
    return ap


def run_dirs(args):
    if args.run_dir:
        dirs = [os.path.abspath(d) for d in args.run_dir]
    else:
        dirs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.results, "*", "summary.csv")))
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "summary.csv"))]
    if not dirs:
        raise SystemExit(f"Không tìm thấy thư mục kết quả nào (summary.csv) trong {args.results}")
    return dirs


def _read(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
    T = pd.read_csv(p, encoding="utf-8-sig")
    T["run_dir"] = os.path.basename(d)
    return T


def load(args, need=("summary", "routes", "stops", "runs")):
    """Trả (S, R, P, runs) đã lọc. S: summary, R: routes, P: stops, runs: list JSON từng lần chạy."""
    dirs = run_dirs(args)
    S = pd.concat([t for t in (_read(d, "summary.csv") for d in dirs) if t is not None], ignore_index=True)
    if "valid" in S:
        bad = S[~S.valid.astype(bool)]
        if len(bad):
            print(f"Bỏ {len(bad)} lần chạy không hợp lệ")
        S = S[S.valid.astype(bool)]
    S["day"] = S["day"].astype(str)
    if args.days:
        S = S[S.day.isin(args.days)]
    if args.seeds is not None:
        S = S[S.seed.isin(args.seeds)]
    if args.methods:
        S = S[S.method.isin(args.methods)]

    # trùng (ngày, phương pháp, seed) ở nhiều thư mục: giữ thư mục mới nhất
    S = S.sort_values("run_dir")
    dup = S.duplicated(["instance", "method", "seed"], keep="last")
    if dup.any():
        for _, r in S[dup].iterrows():
            print(f"[cảnh báo] {r.day} {r.method} seed {r.seed}: có ở nhiều thư mục, bỏ bản trong {r.run_dir}")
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
        print("Không có lần chạy nào khớp bộ lọc.")
        return
    print(f"{'ngày':12s} {'phương pháp':18s} seed (thư mục)")
    for (day, m), g in S.groupby(["day", "method"]):
        seeds = ", ".join(f"{s} ({d})" for s, d in zip(g.seed, g.run_dir))
        print(f"{day:12s} {m:18s} {seeds}")


def fmt_min(x):
    """Phút tính từ 00:00 ngày giao -> 'HH:MM' (thêm ' (+1)' nếu sang hôm sau)."""
    if x is None or pd.isna(x):
        return "-"
    x = float(x)
    day, rem = divmod(int(round(x)), 1440)
    s = f"{rem // 60:02d}:{rem % 60:02d}"
    return s + (f" (+{day})" if day else "")
