"""
Ma trận khoảng cách đường bộ (OSRM, km) cho toàn bộ điểm trong diem_giao_HCM.csv.

- Tính BỔ SUNG: chỉ gọi OSRM cho các ô còn thiếu (NaN). Thêm điểm mới vào thư viện
  thì chỉ phải tính hàng/cột của điểm mới.
- Lưu dần vào dist_osrm_km.npy, bị ngắt thì chạy lại để tiếp tục.
- Nếu đã có thư mục osrm_cache/ của lần chạy cũ (theo khối 50 điểm), dữ liệu được nạp lại, không gọi lại.

Chạy riêng:   python build_osrm_library.py
Hoặc pipeline gọi update_osrm(...) sau khi thêm điểm mới.
Thời gian chạy (phút) không lấy từ OSRM: dùng km / tốc độ (xem time_window_config.json).
"""
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

OSRM_URL = "https://router.project-osrm.org"
BLOCK = 50
PAUSE = 1.0
FILE = "dist_osrm_km.npy"


def _call(url, coords, src, dst):
    pts = sorted(set(src) | set(dst))
    pos = {p: i for i, p in enumerate(pts)}
    loc = ";".join(f"{coords[p][1]:.6f},{coords[p][0]:.6f}" for p in pts)  # lng,lat
    q = (f"{url}/table/v1/driving/{loc}?sources={';'.join(str(pos[s]) for s in src)}"
         f"&destinations={';'.join(str(pos[d]) for d in dst)}&annotations=distance")
    for attempt in range(6):
        try:
            r = requests.get(q, timeout=90)
            if r.status_code == 200 and r.json().get("code") == "Ok":
                return np.array(r.json()["distances"], float) / 1000
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("OSRM không phản hồi sau 6 lần thử")


def _from_old_cache(lib_dir, D):
    """Nạp kết quả từ osrm_cache/ cũ (khối 50 điểm theo point_id)."""
    n = 0
    for f in glob.glob(os.path.join(lib_dir, "osrm_cache", "*.npz")):
        a, b = map(int, os.path.basename(f)[:-4].split("_"))
        d = np.load(f)["d"] / 1000
        r0, c0 = a * 50, b * 50
        if r0 + d.shape[0] <= D.shape[0] and c0 + d.shape[1] <= D.shape[1]:
            D[r0:r0 + d.shape[0], c0:c0 + d.shape[1]] = d
            n += 1
    return n


def update_osrm(lib_dir, url=OSRM_URL, block=BLOCK, pause=PAUSE, log=print):
    lib = pd.read_csv(os.path.join(lib_dir, "diem_giao_HCM.csv")).sort_values("point_id")
    assert (lib.point_id.values == np.arange(len(lib))).all(), "point_id phải liên tục 0..N-1"
    coords = list(zip(lib.lat, lib.lng))
    n = len(coords)
    path = os.path.join(lib_dir, FILE)
    D = np.full((n, n), np.nan, np.float32)
    if os.path.exists(path):
        old = np.load(path)
        k = min(old.shape[0], n)
        D[:k, :k] = old[:k, :k]
    if os.path.isdir(os.path.join(lib_dir, "osrm_cache")) and np.isnan(D).sum() > n:
        log(f"  Nạp {_from_old_cache(lib_dir, D)} khối từ osrm_cache/ cũ")
    np.fill_diagonal(D, 0)
    blocks = [list(range(i, min(i + block, n))) for i in range(0, n, block)]
    todo = [(a, b) for a, bs in enumerate(blocks) for b, bd in enumerate(blocks)
            if np.isnan(D[np.ix_(bs, bd)]).any()]
    log(f"  Điểm: {n} | khối cần gọi OSRM: {len(todo)}")
    if not todo:
        np.save(path, D)
        log(f"  Ma trận đã đủ → {path}")
        return D
    try:
        r = requests.get(f"{url}/route/v1/driving/106.7,10.78;106.71,10.79?overview=false", timeout=30)
        log(f"  Kết nối OSRM: {r.status_code} {r.json().get('code')}")
    except Exception as e:
        np.save(path, D)
        raise RuntimeError(f"Không kết nối được OSRM ({url}): {e}")
    for i, (a, b) in enumerate(todo, 1):
        D[np.ix_(blocks[a], blocks[b])] = _call(url, coords, blocks[a], blocks[b])
        print(f"  Khối {i}/{len(todo)}", end="\r", flush=True)
        if i % 10 == 0:
            np.save(path, D)
        time.sleep(pause)
    np.fill_diagonal(D, 0)
    np.save(path, D)
    log(f"\n  Xong. Ô không có đường (NaN): {int(np.isnan(D).sum())} → {path}")
    return D


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    print("Thư mục:", here)
    try:
        update_osrm(here)
    except RuntimeError as e:
        sys.exit(str(e))
