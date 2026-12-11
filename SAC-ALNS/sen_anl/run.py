"""
Chạy baseline roulette (cùng quy trình hai giai đoạn, cùng code `alns.vrp.twostage.run_days`) trên 8 ngày thật
với c_ot khác contract. Mọi thứ khác giữ nguyên (c_s, c_d, γ, dữ liệu, toán tử, SA, ngân sách).

c_ot nằm trong cả F1 (giai đoạn 1) lẫn F (giai đoạn 2) và chi phí chèn của repair (D21), nên giai đoạn 1 được tính
lại cho từng c_ot, cache riêng `sen_anl/stage1_cot<c>.pkl` (KHÔNG đụng `data/stage1_cache.pkl` của contract).
Kết quả: `sen_anl/results/<ngày-giờ>_cot<c>/` cùng định dạng với `results/` (summary.csv có N, splits, km, overtime…).
c_ot = 0,5 (contract hiện tại) không cần chạy: dùng baseline chính thức (`docs/alns.md` mục 3.9).

Chạy (từ thư mục SAC-ALNS):
    python -m sen_anl.run --c_ot 0.1 --seeds 5
    python -m sen_anl.run --c_ot 1.0 --seeds 5
    # chỉ vài ngày / chạy bù seed:  --days 21.09.2026 23.09.2026   --seed_start 3 --seeds 2
"""
import argparse
import copy
import os
import re

from alns.vrp.contract import load_config
from alns.vrp import outputs
from alns.vrp.twostage import load_real_days, run_days

HERE = os.path.dirname(os.path.abspath(__file__))


def with_overtime_weight(cfg, c_ot):
    """Bản sao cfg với objective.overtime = c_ot và objective.id đổi phần `_ot<giá trị>_` tương ứng,
    để contract_id, khóa cache giai đoạn 1 và mọi file kết quả ghi đúng c_ot đã dùng."""
    cfg = copy.deepcopy(cfg)
    obj = cfg["objective"]
    obj["overtime"] = float(c_ot)
    new_id, n = re.subn(r"_ot[0-9.]+_", f"_ot{float(c_ot):g}_", obj["id"])
    if n != 1:
        raise ValueError(f"không tìm thấy phần _ot..._ trong objective.id = {obj['id']}")
    obj["id"] = new_id
    return cfg


def main():
    ap = argparse.ArgumentParser(description="Baseline roulette với c_ot khác contract (độ nhạy)")
    ap.add_argument("--c_ot", type=float, nargs="+", required=True, help="vd 0.1 1.0")
    ap.add_argument("--config", default=os.path.join("config", "alns_contract.yaml"))
    ap.add_argument("--data", default=os.path.join("..", "Data", "Transcational Data"))
    ap.add_argument("--days", nargs="*", default=None, help="vd 21.09.2026; mặc định cả 8 ngày")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--iters", type=int, default=None, help="số vòng giai đoạn 2 (mặc định contract: 25.000)")
    ap.add_argument("--log_every", type=int, default=1000)
    ap.add_argument("--out_root", default=os.path.join(HERE, "results"))
    a = ap.parse_args()

    base = load_config(a.config)
    for c_ot in a.c_ot:
        if float(c_ot) == float(base["objective"]["overtime"]):
            print(f"[bỏ qua] c_ot = {c_ot:g} là giá trị của contract: dùng baseline chính thức (docs/alns.md 3.9)")
            continue
        cfg = with_overtime_weight(base, c_ot)
        cfg["search"]["log_every"] = a.log_every
        if a.iters is not None:
            cfg["search"]["stage2"]["iterations"] = a.iters
        real, orig_days = load_real_days(cfg, a.data, a.days)
        out_dir = outputs.default_out_dir(f"cot{c_ot:g}", root=a.out_root)
        files = outputs.OutputFiles(out_dir, "roulette", cfg)
        stage1 = os.path.join(HERE, f"stage1_cot{c_ot:g}.pkl")
        print(f"### c_ot = {c_ot:g}: objective.id = {cfg['objective']['id']} -> {out_dir}", flush=True)
        run_days(cfg, real, orig_days, files, "roulette", a.seeds, a.seed_start, stage1)
        print(f"Đã ghi vào {out_dir}")


if __name__ == "__main__":
    main()
