"""
PIPELINE: Daily Outbound Report (xlsx) → bảng DO → thư viện điểm/khách/khung giờ → instances ALNS.

Cách dùng (chạy từ đâu cũng được):
    python build_instances.py              # chạy đủ các bước, có tính bổ sung OSRM
    python build_instances.py --no-osrm    # bỏ qua bước OSRM (chỉ dùng haversine)
    python build_instances.py --days 26.09.2026 27.09.2026   # chỉ xuất instance các ngày này

Các bước
 1. Đọc sheet SAP + DATA của mọi file "Daily Outbound Report Version dd.mm.yyyy*.xlsx"
    trong Transcational Data (có cache, file không đổi thì không đọc lại).
 2. Lập bảng DO: bỏ dòng số lượng/volume = 0 và dòng volume bất thường; DO lặp nhiều ngày
    giữ ngày có khung (ngày xuất xe), không có khung thì giữ ngày cuối.
 3. Ghép toạ độ theo ship-to + tên cửa hàng; lọc TP.HCM cũ → Giữ / Loại / Cần toạ độ.
    DO chưa có toạ độ ghi ra Master Data/can_toa_do_moi.csv. Điền lat/lng rồi chép sang
    Master Data/toa_do_bo_sung.csv và chạy lại.
 4. Cập nhật thư viện CHỈ THÊM (không đổi point_id/customer_key cũ):
    diem_giao_HCM.csv, khach_hang_HCM.csv, time_window_tuan.csv, dist_haversine_km.npy.
 5. Tính bổ sung ma trận OSRM cho điểm mới (Library/build_osrm_library.py).
 6. Xuất instance_<ngày>.json, customers_<ngày>.csv, phan_bo_hang_<ngày>.csv, tong_hop_instances.csv.
 Báo cáo: Transcational Data/bao_cao_pipeline.txt
"""
import argparse
import datetime as dt
import glob
import json
import math
import os
import pickle
import re
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pipeline_utils import (chain_of, digits, hm_to_min, haversine_matrix, in_polygon,  # noqa: E402
                            is_other_province, load_polygon, loai_khach, norm_store, safe_global_name, similarity)

warnings.filterwarnings("ignore", category=UserWarning)
CFG = json.load(open(os.path.join(HERE, "config.json"), encoding="utf-8"))
P = {k: os.path.normpath(os.path.join(HERE, v)) for k, v in CFG["duong_dan"].items()}
THU = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def csv_out(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


# =========================================================== 1. đọc file đơn hàng
def file_date(path):
    m = re.search(r"(\d{2})\.(\d{2})\.(\d{4})", os.path.basename(path))
    return dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1))) if m else None


def read_report(path):
    os.makedirs(P["cache"], exist_ok=True)
    key = os.path.join(P["cache"], re.sub(r"[^\w.]", "_", os.path.basename(path)) + ".pkl")
    mt = os.path.getmtime(path)
    if os.path.exists(key):
        c = pickle.load(open(key, "rb"))
        if c["mtime"] == mt:
            return c["sap"], c["data"]
    x = pd.ExcelFile(path)
    sap = x.parse("SAP", dtype=str, usecols=lambda c: c in {
        "Delivery", "Ship-To Party", "Name of the ship-to party", "Storage Location",
        "Material", "Description", "Delivery quantity", "Volume"})
    sap = sap[sap["Delivery"].notna()]
    data = pd.DataFrame()
    if "DATA" in x.sheet_names:
        data = x.parse("DATA", dtype=str)
        keep = [c for c in ["DO", "KHUNG", "XE", "BIỂN SỐ XE", "GIỜ VÀO", "GIỜ RA", "LOẠI",
                            "SHIP-TO PARTY", "CUSTOMER NAME"] if c in data.columns]
        data = data[keep]
        data["DO"] = data["DO"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        data = data[data["DO"].str.match(r"^\d{10}$")].drop_duplicates("DO")
    pickle.dump({"mtime": mt, "sap": sap, "data": data}, open(key, "wb"))
    return sap, data


def step1_read():
    files = sorted(f for f in glob.glob(os.path.join(P["transactional"], CFG["mau_ten_file_don_hang"]))
                   if not os.path.basename(f).startswith("~$"))
    S, D = [], []
    for f in files:
        d = file_date(f)
        if d is None:
            log("  Bỏ qua (không đọc được ngày trong tên):", os.path.basename(f))
            continue
        print(f"  Đọc {os.path.basename(f)} ...", end=" ", flush=True)
        sap, data = read_report(f)
        print(f"{len(sap)} dòng SAP, {len(data)} DO trong DATA")
        sap = sap.assign(ngay=d)
        S.append(sap)
        if len(data):
            D.append(data.assign(ngay=d))
    log(f"1. Đọc {len(files)} file đơn hàng")
    return pd.concat(S, ignore_index=True), (pd.concat(D, ignore_index=True) if D else pd.DataFrame())


# =========================================================== 2. bảng DO
def step2_do_table(S, D):
    S = S.copy()
    S["q"] = pd.to_numeric(S["Delivery quantity"], errors="coerce")
    S["v"] = pd.to_numeric(S["Volume"], errors="coerce")
    n0 = len(S)
    S = S[(S.q > 0) & (S.v > 0)]
    bad = S[S.v > CFG["volume_dong_hang_toi_da_m3"]]
    if len(bad):
        log(f"  CẢNH BÁO: bỏ {len(bad)} dòng volume > {CFG['volume_dong_hang_toi_da_m3']} m³ "
            f"(DO: {', '.join(bad.Delivery.unique()[:10])})")
    S = S[S.v <= CFG["volume_dong_hang_toi_da_m3"]]
    log(f"2. Dòng hàng: {n0} → {len(S)} sau khi bỏ số lượng/volume = 0 và volume bất thường")
    do = S.groupby(["ngay", "Delivery"]).agg(
        ship=("Ship-To Party", "first"), ten_sap=("Name of the ship-to party", "first"),
        sloc=("Storage Location", "first"), so_dong=("v", "size"), volume=("v", "sum")).reset_index()
    if len(D):
        k = D.rename(columns={"DO": "Delivery"}).drop_duplicates(["ngay", "Delivery"])
        do = do.merge(k, on=["ngay", "Delivery"], how="left")
    for c in ["KHUNG", "XE", "BIỂN SỐ XE", "GIỜ VÀO", "GIỜ RA", "LOẠI", "CUSTOMER NAME"]:
        if c not in do.columns:
            do[c] = np.nan
    # DO lặp nhiều ngày
    do["co_khung"] = do["KHUNG"].notna()
    do = do.sort_values(["Delivery", "co_khung", "ngay"])
    last = do.groupby("Delivery").tail(1).index
    dup = (~do.index.isin(last)).sum()
    do = do.loc[last].sort_values(["ngay", "Delivery"]).reset_index(drop=True)
    log(f"   DO: {len(do)} (bỏ {dup} bản lặp ở ngày khác)")
    cov = do.groupby("ngay").co_khung.mean()
    for d, r in cov.items():
        if r < 0.9:
            log(f"   CẢNH BÁO: {d:%d.%m.%Y} chỉ {r:.0%} DO có trong sheet DATA (thiếu tên cửa hàng/khung)")
    do["ten_cua_hang"] = do["CUSTOMER NAME"].fillna(do["ten_sap"])
    return do, S


# =========================================================== 3. ghép toạ độ + phạm vi
def load_coord_sources():
    md = P["master_data"]
    det = pd.read_csv(os.path.join(md, "Customer_Coordinates_detail.csv"), dtype=str)
    det = det[det.X.notna() & det.Y.notna()]
    a = pd.DataFrame({"ship": det["Customer ID"], "ten": det["Tên khách hàng"],
                      "dia_chi": det.get("Địa chỉ"), "lat": det.Y.astype(float), "lng": det.X.astype(float),
                      "nguon": "Customer_Coordinates"})
    frames = [a]
    ex_p = os.path.join(md, "Customer_Coordinates_extra.csv")
    if os.path.exists(ex_p):
        ex = pd.read_csv(ex_p, dtype=str)
        ex = ex[ex.X.notna() & ex.Y.notna()]
        frames.append(pd.DataFrame({"ship": ex["Customer ID"], "ten": ex["Name"], "dia_chi": "",
                                    "lat": ex.Y.astype(float), "lng": ex.X.astype(float),
                                    "nguon": "Customer_Coordinates_extra"}))
    bs_p = os.path.join(md, "toa_do_bo_sung.csv")
    if not os.path.exists(bs_p):
        csv_out(pd.DataFrame(columns=["ship_to", "ten_cua_hang", "lat", "lng", "ghi_chu"]), bs_p)
    bs = pd.read_csv(bs_p, dtype=str)
    # toạ độ người dùng điền thẳng vào can_toa_do_moi.csv → tự chép sang toa_do_bo_sung.csv
    nc_p = os.path.join(md, "can_toa_do_moi.csv")
    if os.path.exists(nc_p):
        nc = pd.read_csv(nc_p, dtype=str)
        nc = nc[nc.lat.notna() & nc.lng.notna() & (nc.lat.str.strip() != "") & (nc.lng.str.strip() != "")]
        if len(nc):
            add = nc[["ship_to", "ten_cua_hang", "lat", "lng"]].assign(ghi_chu="từ can_toa_do_moi.csv")
            bs = pd.concat([bs, add]).drop_duplicates(["ship_to", "ten_cua_hang"], keep="last")
            csv_out(bs, bs_p)
            log(f"   Chép {len(add)} toạ độ đã điền từ can_toa_do_moi.csv sang toa_do_bo_sung.csv")
    bs = bs[bs.lat.notna() & bs.lng.notna()]
    if len(bs):
        frames.append(pd.DataFrame({"ship": bs.ship_to, "ten": bs.ten_cua_hang, "dia_chi": bs.get("ghi_chu", ""),
                                    "lat": bs.lat.astype(float), "lng": bs.lng.astype(float),
                                    "nguon": "toa_do_bo_sung"}))
    C = pd.concat(frames, ignore_index=True)
    C["lat"] = C.lat.round(6)
    C["lng"] = C.lng.round(6)
    C["nn"] = C.ten.map(norm_store)
    log(f"3. Nguồn toạ độ: {len(C)} dòng ({', '.join(f'{k}: {v}' for k, v in C.nguon.value_counts().items())})")
    return C


def match_coords(do, C):
    K = CFG["khop_ten_cua_hang"]
    by_ship = {k: g for k, g in C.groupby("ship")}
    by_name = C.groupby("nn").agg(n=("lat", lambda s: len(set(zip(s, C.loc[s.index, "lng"])))),
                                  lat=("lat", "first"), lng=("lng", "first"), ten=("ten", "first"))
    uniq_names = list(by_name[by_name.n == 1].index)
    import difflib

    def global_match(q):
        if not q or not safe_global_name(q, 4):   # tên công ty chung chung / bị cắt → không ghép toàn cục
            return None
        if q in by_name.index and by_name.loc[q, "n"] == 1:
            b = by_name.loc[q]
            return (b.lat, b.lng, b.ten, "Khớp tên chính xác (toàn bộ file toạ độ)", 1.0)
        if not safe_global_name(q, 8):
            return None
        cm = difflib.get_close_matches(q, uniq_names, n=2, cutoff=K["toan_bo_file_toa_do"])
        cm = [c for c in cm if digits(c) == digits(q)]
        if len(cm) == 1 or (len(cm) == 2 and similarity(q, cm[0]) - similarity(q, cm[1]) >= 0.04):
            b = by_name.loc[cm[0]]
            return (b.lat, b.lng, b.ten, "Khớp tên gần đúng (toàn bộ file toạ độ)", round(similarity(q, cm[0]), 3))
        return None

    out = []
    for r in do.itertuples():
        q = norm_store(r.ten_cua_hang) if isinstance(r.ten_cua_hang, str) else ""
        g = by_ship.get(r.ship)
        res = (None, None, None, "Chưa có toạ độ cho ship-to", None)
        if g is not None:
            pts = g.drop_duplicates(["lat", "lng"])
            bsg = g[(g.nguon == "toa_do_bo_sung") & (g.nn == q)]
            if len(bsg):
                b = bsg.iloc[0]
                res = (b.lat, b.lng, b.ten, "Toạ độ bổ sung", 1.0)
            elif len(pts) == 1:
                b = pts.iloc[0]
                sc = max(similarity(q, s) for s in g.nn) if q else None
                res = (b.lat, b.lng, b.ten, "Ship-to chỉ có 1 vị trí", None if sc is None else round(sc, 3))
                if q and sc < 0.6 and len(g) == 1:          # tên khác hẳn → ưu tiên tên trùng khớp ở nơi khác
                    gm = global_match(q)
                    res = gm if gm else (b.lat, b.lng, b.ten, "Ship-to chỉ có 1 vị trí (tên khác)", round(sc, 3))
            elif q:
                sc = g.nn.map(lambda s: similarity(q, s))
                g = g.assign(sc=sc).sort_values("sc", ascending=False)
                b = g.iloc[0]
                other = g[(g.lat != b.lat) | (g.lng != b.lng)].sc
                sec = other.max() if len(other) else 0
                if b.sc >= K["chac_chan"] and b.sc - sec >= K["cach_biet_chac_chan"]:
                    res = (b.lat, b.lng, b.ten, "Khớp tên cửa hàng", round(b.sc, 3))
                elif b.sc >= K["gan_dung"] and b.sc - sec >= K["cach_biet_gan_dung"]:
                    res = (b.lat, b.lng, b.ten, "Khớp tên (gần đúng)", round(b.sc, 3))
                else:
                    res = (None, None, None, "Mơ hồ: ship-to nhiều cửa hàng, tên không khớp rõ", round(b.sc, 3))
            else:
                res = (None, None, None, "Mơ hồ: ship-to nhiều cửa hàng, DO không có tên", None)
        if res[0] is None:
            gm = global_match(q)
            if gm:
                res = gm
        out.append(res)
    m = pd.DataFrame(out, columns=["lat", "lng", "ten_trong_file_toa_do", "cach_ghep", "diem_khop_ten"])
    return pd.concat([do.reset_index(drop=True), m], axis=1)


def step3_scope(do, C):
    do = match_coords(do, C)
    poly = load_polygon(os.path.join(HERE, "hcm_cu.geojson"))
    has = do.lat.notna()
    do["trong_HCM_cu"] = False
    do.loc[has, "trong_HCM_cu"] = in_polygon(do.loc[has, "lat"], do.loc[has, "lng"], poly)
    nhom, ly = [], []
    for r in do.itertuples():
        khung = r.KHUNG if isinstance(r.KHUNG, str) else ""
        if is_other_province(r.ten_cua_hang) or is_other_province(r.ten_trong_file_toa_do or ""):
            nhom.append("Loại"); ly.append("Cửa hàng tỉnh khác (mã tỉnh trong tên)")
        elif khung and not khung.startswith("HCM"):
            nhom.append("Loại"); ly.append(f"Khung tỉnh: {khung}")
        elif pd.notna(r.lat):
            if r.trong_HCM_cu:
                nhom.append("Giữ"); ly.append("Toạ độ trong TP.HCM cũ")
            else:
                nhom.append("Loại"); ly.append("Toạ độ ngoài TP.HCM cũ")
        else:
            nhom.append("Cần toạ độ"); ly.append(r.cach_ghep)
    do["nhom"], do["ly_do"] = nhom, ly
    for k, v in do.nhom.value_counts().items():
        log(f"   {k}: {v} DO")
    # danh sách cần toạ độ
    need = do[do.nhom == "Cần toạ độ"]
    nc = need.groupby(["ship", "ten_cua_hang"]).agg(
        so_DO=("Delivery", "size"), volume_m3=("volume", "sum"),
        ngay=("ngay", lambda s: ", ".join(sorted({d.strftime("%d.%m") for d in s}))),
        ly_do=("ly_do", "first")).reset_index().sort_values("volume_m3", ascending=False)
    nc = nc.rename(columns={"ship": "ship_to"})
    nc["lat"], nc["lng"] = "", ""
    nc["volume_m3"] = nc.volume_m3.round(3)
    csv_out(nc, os.path.join(P["master_data"], "can_toa_do_moi.csv"))
    log(f"   → {len(nc)} cửa hàng chưa có toạ độ: Master Data/can_toa_do_moi.csv")
    return do


# =========================================================== 4. thư viện (chỉ thêm)
def tw_profiles():
    cfg = json.load(open(os.path.join(P["library"], "time_window_config.json"), encoding="utf-8"))
    return cfg


def tw_for(cfg, loai, thu):
    w = cfg["tuan"][loai][thu]
    if w is None:
        return None
    a, b = hm_to_min(w[0]), hm_to_min(w[1])
    return w, (a, b if b > a else b + 1440)


def step4_library(do, C):
    L = P["library"]
    cfg = tw_profiles()
    dep = CFG["depot"]
    pts = pd.read_csv(os.path.join(L, "diem_giao_HCM.csv"))
    khach = pd.read_csv(os.path.join(L, "khach_hang_HCM.csv"), dtype={"customer_key": str, "customer_id": str})
    twt = pd.read_csv(os.path.join(L, "time_window_tuan.csv"), dtype={"customer_key": str, "customer_id": str})
    n_pts0, n_k0 = len(pts), len(khach)
    pkey = {(round(a, 6), round(b, 6)): int(i) for i, a, b in zip(pts.point_id, pts.lat, pts.lng)}
    poly = load_polygon(os.path.join(HERE, "hcm_cu.geojson"))

    # điểm mới: toạ độ trong HCM từ nguồn toạ độ + từ DO Giữ
    src = C[in_polygon(C.lat, C.lng, poly)][["lat", "lng", "ship", "ten"]]
    g = do[do.nhom == "Giữ"]
    cand = pd.concat([src, g.rename(columns={"ten_cua_hang": "ten"})[["lat", "lng", "ship", "ten"]]])
    new_rows = []
    for (la, ln), grp in cand.groupby(["lat", "lng"], sort=False):
        k = (round(la, 6), round(ln, 6))
        if k not in pkey:
            pid = len(pts) + len(new_rows)
            pkey[k] = pid
            new_rows.append(dict(point_id=pid, lat=k[0], lng=k[1], so_dong=len(grp),
                                 customer_ids="; ".join(dict.fromkeys(grp.ship)), STT="",
                                 ten=" | ".join(list(dict.fromkeys(grp.ten.astype(str)))[:5]),
                                 so_ten=grp.ten.nunique(), nghi_sai_tinh=False, precision="",
                                 ghi_chu="Thêm bởi pipeline"))
    if new_rows:
        pts = pd.concat([pts, pd.DataFrame(new_rows)], ignore_index=True)
    do["point_id"] = [pkey.get((round(a, 6), round(b, 6))) if pd.notna(a) else None for a, b in zip(do.lat, do.lng)]

    # khách mới (customer_key) – chỉ thêm
    existing = {(r.customer_id, int(r.point_id)): r.customer_key for r in khach.itertuples()}
    ids_multi = set(khach.customer_id[khach.duplicated("customer_id", keep=False)])
    new_k = []

    def key_for(ship, pid, ten, nguon):
        k = existing.get((ship, pid))
        if k:
            return k
        used_plain = ship in set(khach.customer_id) or any(x["customer_id"] == ship for x in new_k)
        k = f"{ship}-P{pid}" if (used_plain or ship in ids_multi) else ship
        existing[(ship, pid)] = k
        new_k.append(dict(customer_key=k, customer_id=ship, point_id=pid, lat=pts.lat[pid], lng=pts.lng[pid],
                          ten=ten, dia_chi="", STT="", loai_khach=loai_khach(ten), chuoi=chain_of(ten) or "",
                          nguon=nguon))
        return k

    for r in src.itertuples():
        key_for(r.ship, pkey[(round(r.lat, 6), round(r.lng, 6))], r.ten, "Nguồn toạ độ (pipeline)")
    do["customer_key"] = [key_for(s, int(p), t, "Ghép theo tên cửa hàng trong DO") if (n == "Giữ") else None
                          for s, p, t, n in zip(do.ship, do.point_id, do.ten_cua_hang, do.nhom)]
    if new_k:
        khach = pd.concat([khach, pd.DataFrame(new_k)], ignore_index=True)
    khach["so_diem_cua_ID"] = khach.groupby("customer_id").point_id.transform("nunique")
    khach["dung_chung_toa_do"] = khach.groupby("point_id").customer_id.transform("nunique") > 1
    # loại khách cho DO: theo tên cửa hàng trong DO, nếu không có thì theo thư viện
    kl = dict(zip(khach.customer_key, khach.loai_khach))
    do["loai_khach"] = [(("Bán lẻ" if chain_of(t) else kl.get(k, "NPP/Công ty")) if k else None)
                        for k, t in zip(do.customer_key, do.ten_cua_hang)]
    # đồng bộ loại khách DO → thư viện cho khách mới
    for k, lk in zip(do.customer_key, do.loai_khach):
        if k and kl.get(k) != lk and k in set(x["customer_key"] for x in new_k):
            khach.loc[khach.customer_key == k, "loai_khach"] = lk
    # khung giờ tuần cho khách mới
    have = set(twt.customer_key)
    add = []
    for r in khach[~khach.customer_key.isin(have)].itertuples():
        for i, thu in enumerate(THU):
            t = tw_for(cfg, r.loai_khach, thu)
            add.append(dict(customer_key=r.customer_key, customer_id=r.customer_id, point_id=r.point_id,
                            dung_chung_toa_do=r.dung_chung_toa_do, loai_khach=r.loai_khach, thu=thu, thu_so=i,
                            nhan_hang=t is not None, tw_start=t[0][0] if t else "", tw_end=t[0][1] if t else "",
                            tw_start_min=t[1][0] if t else "", tw_end_min=t[1][1] if t else ""))
    if add:
        twt = pd.concat([twt, pd.DataFrame(add)], ignore_index=True)
    csv_out(pts, os.path.join(L, "diem_giao_HCM.csv"))
    csv_out(khach, os.path.join(L, "khach_hang_HCM.csv"))
    csv_out(twt, os.path.join(L, "time_window_tuan.csv"))
    np.save(os.path.join(L, "dist_haversine_km.npy"), haversine_matrix(pts.lat, pts.lng))
    assert abs(pts.lat[0] - dep["lat"]) < 1e-5 and abs(pts.lng[0] - dep["lng"]) < 1e-5, "point_id 0 phải là nhà máy"
    log(f"4. Thư viện: điểm {n_pts0} → {len(pts)} | khách {n_k0} → {len(khach)} | khung giờ tuần {len(twt)} dòng")
    return do, len(new_rows)


# =========================================================== 5. OSRM
def step5_osrm(skip):
    if skip:
        log("5. Bỏ qua OSRM (--no-osrm)")
        return
    sys.path.insert(0, P["library"])
    from build_osrm_library import update_osrm
    log("5. Cập nhật ma trận OSRM")
    try:
        o = CFG["osrm"]
        update_osrm(P["library"], url=o["url"], block=o["khoi"], pause=o["nghi_giay"], log=log)
    except Exception as e:
        log(f"   CẢNH BÁO: OSRM chưa cập nhật được ({e}). Instance vẫn dùng được với haversine; chạy lại sau.")


# =========================================================== 6. instances
def step6_instances(do, S, only_days=None):
    I = P["instances"]
    os.makedirs(I, exist_ok=True)
    cfg = tw_profiles()
    sv = cfg["service_time"]
    CAP = CFG["suc_chua_xe_m3"]
    dep = CFG["depot"]
    g = do[do.nhom == "Giữ"]
    L = S.merge(g[["ngay", "Delivery", "customer_key", "ship", "point_id", "ten_cua_hang", "loai_khach", "LOẠI"]],
                on=["ngay", "Delivery"])
    summ = []
    for d, x in L.groupby("ngay"):
        D = d.strftime("%d.%m.%Y")
        if only_days and D not in only_days:
            continue
        thu = THU[d.weekday()]
        cust, alloc = [], []
        nodes = x.groupby("customer_key")
        for nid, key in enumerate(nodes.v.sum().sort_values(ascending=False).index, 1):
            y = nodes.get_group(key)
            tot = y.v.sum()
            items = []
            for do_id, vv in y.groupby("Delivery").v.sum().items():
                rows = y[y.Delivery == do_id]
                if vv <= CAP or tot <= CAP:
                    items.append((vv, rows))
                else:
                    items += [(r.v, y.loc[[i]]) for i, r in rows.iterrows()]
            items.sort(key=lambda z: -z[0])
            bins = []
            for vv, rows in items:
                for b in bins:
                    if b["v"] + vv <= CAP + 1e-9:
                        b["v"] += vv
                        b["rows"].append(rows)
                        break
                else:
                    bins.append({"v": vv, "rows": [rows]})
            lk = y.loai_khach.iloc[0]
            t = tw_for(cfg, lk, thu)
            if t is None:
                log(f"   CẢNH BÁO {D}: {key} ({lk}) không nhận hàng {thu} – vẫn đưa vào, tw = [0, 0]")
                tw = (0, 0)
            else:
                tw = t[1]
            for j, b in enumerate(bins):
                cid = len(cust) + 1
                r = pd.concat(b["rows"])
                cust.append(dict(id=cid, customer_key=key, customer_id=y.ship.iloc[0], point_id=int(y.point_id.iloc[0]),
                                 node_goc=nid, phan=f"P{j + 1}/{len(bins)}",
                                 ten=" | ".join(dict.fromkeys(y.ten_cua_hang.astype(str))),
                                 loai_khach=lk, chuoi=chain_of(y.ten_cua_hang.iloc[0]) or "",
                                 demand_m3=round(b["v"], 3), tw_start_min=tw[0], tw_end_min=tw[1],
                                 service_min=round(sv["co_dinh_phut"] + sv["phut_moi_m3"] * b["v"], 1),
                                 so_DO=r.Delivery.nunique(), DO="; ".join(dict.fromkeys(r.Delivery)), so_dong=len(r),
                                 loai_hang=", ".join(sorted(set(y["LOẠI"].dropna())))))
                for rr in r.itertuples():
                    alloc.append(dict(customer_id_instance=cid, customer_key=key, Delivery=rr.Delivery,
                                      Material=rr.Material, So_luong=rr.q, Volume_m3=rr.v))
        c = pd.DataFrame(cust)
        a = pd.DataFrame(alloc)
        c["dung_chung_toa_do"] = c.groupby("point_id").customer_key.transform("nunique") > 1
        csv_out(c, os.path.join(I, f"customers_{D}.csv"))
        csv_out(a, os.path.join(I, f"phan_bo_hang_{D}.csv"))
        inst = dict(name=f"HCM_{D}", date=D, thu=thu,
                    library="../Library/diem_giao_HCM.csv", customer_library="../Library/khach_hang_HCM.csv",
                    time_window_config="../Library/time_window_config.json",
                    depot=dict(id=0, point_id=0, lat=dep["lat"], lng=dep["lng"], ten=dep["ten"], tw_start_min=0,
                               tw_end_min=2880),
                    vehicle_capacity_m3=CAP, num_vehicles="unlimited", allocation_file=f"phan_bo_hang_{D}.csv",
                    customers=[dict(id=int(r.id), customer_key=r.customer_key, customer_id=r.customer_id,
                                    point_id=int(r.point_id), demand=r.demand_m3,
                                    tw=[int(r.tw_start_min), int(r.tw_end_min)], service_min=r.service_min,
                                    loai_khach=r.loai_khach, node_goc=int(r.node_goc)) for r in c.itertuples()])
        json.dump(inst, open(os.path.join(I, f"instance_{D}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        summ.append(dict(Ngay=D, Thu=thu, Khach_ID=c.customer_key.nunique(), Khach_sau_chia=len(c),
                         Ban_le=int((c.loai_khach == "Bán lẻ").sum()), NPP_Cty=int((c.loai_khach != "Bán lẻ").sum()),
                         Tong_m3=round(c.demand_m3.sum(), 1), So_xe_toi_thieu=math.ceil(c.demand_m3.sum() / CAP)))
    s = pd.DataFrame(summ)
    th = os.path.join(I, "tong_hop_instances.csv")
    if only_days and os.path.exists(th):
        old = pd.read_csv(th, dtype={"Ngay": str})
        s = pd.concat([old[~old.Ngay.isin(s.Ngay)], s]).sort_values("Ngay")
    csv_out(s, th)
    log(f"6. Xuất {len(summ)} instance → {I}")
    log(s.to_string(index=False))


# =========================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-osrm", action="store_true")
    ap.add_argument("--days", nargs="*", help="chỉ xuất instance các ngày dd.mm.yyyy")
    a = ap.parse_args()
    log(f"=== PIPELINE {dt.datetime.now():%d/%m/%Y %H:%M} ===")
    for k in ["transactional", "master_data", "library"]:
        if not os.path.isdir(P[k]):
            sys.exit(f"Không thấy thư mục {k}: {P[k]}")
    S, Dt = step1_read()
    do, S = step2_do_table(S, Dt)
    C = load_coord_sources()
    do = step3_scope(do, C)
    do, n_new = step4_library(do, C)
    step5_osrm(a.no_osrm)
    step6_instances(do, S, a.days)
    out = do.copy()
    out["ngay"] = out.ngay.map(lambda d: d.strftime("%d.%m.%Y"))
    out["dua_vao_instance"] = out.nhom == "Giữ"
    csv_out(out.drop(columns=["co_khung"]), os.path.join(P["transactional"], "DO_matching_HCM.csv"))
    open(os.path.join(P["transactional"], "bao_cao_pipeline.txt"), "w", encoding="utf-8").write("\n".join(LOG))
    log("Xong. Bảng DO: DO_matching_HCM.csv | Báo cáo: bao_cao_pipeline.txt")


if __name__ == "__main__":
    main()
