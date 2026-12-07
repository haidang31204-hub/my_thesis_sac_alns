"""
Tiện ích đọc thư viện cho ALNS / GAT-DSAC.

Thư viện (thư mục Library):
    diem_giao_HCM.csv        point_id -> toạ độ (0 = nhà máy)
    khach_hang_HCM.csv       customer_key / customer_id -> point_id, loại khách, khung giờ
    time_window_config.json  giả định khung giờ, thời gian phục vụ, tốc độ
    dist_haversine_km.npy    ma trận đường chim bay (có sẵn)
    dist_osrm_km.npy / time_osrm_min.npy   (sau khi chạy build_osrm_library.py)

Quy tắc tra cứu: theo Customer ID. Khách nào có cùng ID thì lấy toạ độ của ID đó,
KHÔNG quan tâm toạ độ có trùng với khách khác hay không (2 ID chung toạ độ -> khoảng cách 0).
Nếu một ID có nhiều địa chỉ (mã gom nhiều cửa hàng), customer_key = "<ID>-P<point_id>".

Ví dụ:
    from load_instance import load, lookup, travel_time
    inst, D = load("../Instances/instance_21.09.2026.json")          # D[0] = nhà máy
    pid = lookup("7123617")                                            # -> point_id
    T = travel_time_matrix(D, [c['tw'] for c in inst['customers']])     # phút
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_cache = {}


def _csv(name):
    if name not in _cache:
        _cache[name] = pd.read_csv(os.path.join(HERE, name), dtype={"customer_id": str, "customer_key": str})
    return _cache[name]


def config():
    if "cfg" not in _cache:
        _cache["cfg"] = json.load(open(os.path.join(HERE, "time_window_config.json"), encoding="utf-8"))
    return _cache["cfg"]


def library(matrix="dist_haversine_km.npy"):
    if matrix not in _cache:
        _cache[matrix] = np.load(os.path.join(HERE, matrix))
    return _cache[matrix]


def lookup(customer_id, point_id=None):
    """Customer ID -> point_id. Nếu ID có nhiều địa chỉ thì cần truyền point_id hoặc dùng customer_key."""
    k = _csv("khach_hang_HCM.csv")
    rows = k[(k.customer_id == str(customer_id)) | (k.customer_key == str(customer_id))]
    if rows.empty:
        raise KeyError(f"Không có khách {customer_id} trong thư viện HCM")
    if point_id is not None:
        rows = rows[rows.point_id == point_id]
    if len(rows) > 1:
        raise ValueError(f"ID {customer_id} có {len(rows)} địa chỉ; dùng customer_key: {rows.customer_key.tolist()[:5]}...")
    return int(rows.point_id.iloc[0])


THU = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]


def _thu(day):
    """day: 'Thứ 2'..'Chủ nhật', số 0..6 (0 = Thứ 2), hoặc datetime.date / 'dd.mm.yyyy'."""
    import datetime as dt
    if isinstance(day, str) and day in THU:
        return day
    if isinstance(day, int):
        return THU[day]
    if isinstance(day, str):
        day = dt.datetime.strptime(day, "%d.%m.%Y").date()
    return THU[day.weekday()]


def get_tw(customer, day):
    """Time window của một khách trong một ngày.
    customer: Customer ID (ship-to) hoặc customer_key. Tra được cả ID bị trùng toạ độ.
    Trả về list các dict {customer_key, point_id, tw_start_min, tw_end_min, nhan_hang}
    (ID gom nhiều địa chỉ sẽ có nhiều dòng). Phút tính từ 00:00 của ngày đó; >1440 là sang hôm sau."""
    w = _csv("time_window_tuan.csv")
    rows = w[((w.customer_id == str(customer)) | (w.customer_key == str(customer))) & (w.thu == _thu(day))]
    if rows.empty:
        raise KeyError(f"Không có time window cho {customer}")
    return rows[["customer_key", "point_id", "loai_khach", "nhan_hang", "tw_start_min", "tw_end_min"]].to_dict("records")


def tw_matrix(customer_keys, day):
    """Mảng (n, 2) [start, end] theo đúng thứ tự customer_keys; khách không nhận hàng -> [nan, nan]."""
    w = _csv("time_window_tuan.csv")
    w = w[w.thu == _thu(day)].set_index("customer_key")
    return w.loc[list(customer_keys), ["tw_start_min", "tw_end_min"]].to_numpy(float)


def load(instance_file, matrix="dist_haversine_km.npy"):
    """Trả về (instance, ma trận con) theo thứ tự [nhà máy] + customers."""
    inst = json.load(open(instance_file, encoding="utf-8"))
    ids = [inst["depot"]["point_id"]] + [c["point_id"] for c in inst["customers"]]
    return inst, library(matrix)[np.ix_(ids, ids)]


def travel_time(D_km, night=True, haversine=True):
    """Thời gian chạy (phút) = km / tốc độ × 60. Đêm 50 km/h, ngày 30 km/h (xem config).
    haversine=True: nhân hệ số đường vòng (bỏ khi dùng dist_osrm_km.npy)."""
    c = config()["thoi_gian_chay"]
    v = c["km_h_ban_dem"] if night else c["km_h_ban_ngay"]
    f = c["he_so_duong_vong_khi_dung_haversine"] if haversine else 1.0
    return D_km * f / v * 60


def travel_time_matrix(D_km, tw, haversine=True):
    """Ma trận thời gian (phút) cho cả instance: tốc độ chọn theo khách ĐẾN.
    tw: mảng (n_khach, 2) theo thứ tự customers (không gồm depot). Khách có giờ mở >= 21:00
    (hoặc giờ đóng <= 06:00) dùng tốc độ đêm; còn lại tốc độ ngày. Cột 0 (về nhà máy) lấy tốc độ đêm
    nếu xe vừa giao khách đêm, tức theo khách xuất phát."""
    tw = np.asarray(tw, float)
    night_cust = (tw[:, 0] >= 21 * 60) | (tw[:, 1] <= 6 * 60)
    night_to = np.r_[False, night_cust]                       # theo điểm đến
    T = np.where(night_to[None, :], travel_time(D_km, True, haversine), travel_time(D_km, False, haversine))
    T[:, 0] = np.where(np.r_[False, night_cust], travel_time(D_km[:, 0], True, haversine),
                       travel_time(D_km[:, 0], False, haversine))  # về nhà máy theo điểm xuất phát
    return T


def sample(n_customers, rng=None, matrix="dist_haversine_km.npy", ty_le_ban_le=None,
           exclude_shared=True):
    """Sinh instance ngẫu nhiên cho training: chọn n khách (theo customer_key) từ thư viện.
    Trả về (bảng khách được chọn, ma trận con [nhà máy] + khách)."""
    rng = rng or np.random.default_rng()
    k = _csv("khach_hang_HCM.csv")
    if exclude_shared:
        k = k[~k.dung_chung_toa_do]
    if ty_le_ban_le is None:
        pick = k.sample(n_customers, random_state=rng.integers(1 << 31))
    else:
        nb = int(round(n_customers * ty_le_ban_le))
        pick = pd.concat([k[k.loai_khach == "Bán lẻ"].sample(nb, random_state=rng.integers(1 << 31)),
                          k[k.loai_khach != "Bán lẻ"].sample(n_customers - nb, random_state=rng.integers(1 << 31))])
    ids = [0] + pick.point_id.tolist()
    return pick.reset_index(drop=True), library(matrix)[np.ix_(ids, ids)]
