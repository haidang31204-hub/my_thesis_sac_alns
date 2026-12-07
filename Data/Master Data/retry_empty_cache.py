import json
import os
import re
import time
from pathlib import Path
import pandas as pd
import requests

# ================= CẤU HÌNH =================
BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "Customer Location - Updrive - Dia chi khach hang.csv"  # Đổi đúng tên file gốc của bạn
CACHE_FILE = BASE_DIR / "geocode_cache.json"
OUTPUT_CSV = BASE_DIR / "Customer_Coordinates.csv"

HEADERS = {"User-Agent": "ThesisVRPTW_RetryGeocoder/1.0 (contact: thesis@example.com)"}
CHECKPOINT_EVERY = 20
# ============================================

# Ánh xạ tên tỉnh sau sáp nhập -> các tỉnh cũ tương ứng (để fallback cho OSM)
MERGED_PROVINCE_FALLBACK = {
    "dong nai": ["Bình Phước"],
    "đồng nai": ["Bình Phước"],
    "lam dong": ["Bình Thuận", "Đắk Nông"],
    "lâm đồng": ["Bình Thuận", "Đắk Nông"],
    "ho chi minh": ["Bình Dương", "Bà Rịa - Vũng Tàu"],
    "hồ chí minh": ["Bình Dương", "Bà Rịa - Vũng Tàu"],
    "vinh long": ["Bến Tre", "Trà Vinh"],
    "vĩnh long": ["Bến Tre", "Trà Vinh"],
    "dong thap": ["Tiền Giang"],
    "đồng tháp": ["Tiền Giang"],
    "can tho": ["Hậu Giang", "Sóc Trăng"],
    "cần thơ": ["Hậu Giang", "Sóc Trăng"],
    "an giang": ["Kiên Giang"],
    "ca mau": ["Bạc Liêu"],
    "cà mau": ["Bạc Liêu"],
    "tay ninh": ["Long An"],
    "tây ninh": ["Long An"],
    "khanh hoa": ["Ninh Thuận"],
    "khánh hòa": ["Ninh Thuận"],
    "dak lak": ["Phú Yên"],
    "đắk lắk": ["Phú Yên"],
    "gia lai": ["Bình Định"],
    "quang ngai": ["Kon Tum"],
    "quảng ngãi": ["Kon Tum"],
    "da nang": ["Quảng Nam"],
    "đà nẵng": ["Quảng Nam"],
}

def is_valid_vn(lat: float, lon: float) -> bool:
    return (8.1 <= lat <= 23.4) and (102.1 <= lon <= 109.5)

def save_cache_atomic(cache: dict, path: Path):
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def clean_base(q: str) -> str:
    s = re.sub(r"(,?\s*vi[eệ]t\s*nam)+$", "", q.strip(), flags=re.IGNORECASE)
    s = re.sub(r"Ho\s*ChiMinh", "Hồ Chí Minh", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip(" ,-")

def strip_house_number(part: str) -> str:
    # Bỏ "Số 50", "92/44/25", "Lô A1", "SH11-12"... ở đầu tên đường
    return re.sub(
        r"^(?:s[ố]|l[ô]|c[ă]n|t[ầ]ng|t[ò]a|block|sh|kios|đ[ư][ờ]ng)?\s*[\dA-Za-z./-]+\s+",
        "",
        part.strip(),
        flags=re.IGNORECASE,
    ).strip(" ,-")

def build_fallback_candidates(raw_query: str) -> list[str]:
    base = clean_base(raw_query)
    parts = [p.strip() for p in base.split(",") if p.strip()]
    if not parts:
        return []

    # Lọc bỏ các phần cấp quá nhỏ mà OSM ít index (Thôn, Ấp, Tổ, Khu phố, Khóm)
    no_hamlet = [
        p for p in parts
        if not re.match(r"^(th[ô]n|[ấ]p|t[ổ]|khu\s*ph[ố]|kp\.?|kh[ó]m)\b", p, flags=re.IGNORECASE)
    ]
    if not no_hamlet:
        no_hamlet = parts

    candidates = []

    # Mức 1: Bỏ số nhà/hẻm ở phần đầu + bỏ Thôn/Ấp
    m1 = [strip_house_number(no_hamlet[0])] + no_hamlet[1:]
    candidates.append(", ".join([p for p in m1 if p]) + ", Việt Nam")

    # Mức 2: Bỏ tên đường, chỉ giữ từ Phường/Xã trở lên
    if len(no_hamlet) >= 2:
        candidates.append(", ".join(no_hamlet[1:]) + ", Việt Nam")

    # Mức 3: Nếu Tỉnh nằm trong danh sách sáp nhập -> thử thay bằng tên Tỉnh cũ
    last_part_clean = re.sub(r"^(t[ỉ]nh|tp\.?|th[à]nh\s*ph[ố])\s+", "", no_hamlet[-1], flags=re.IGNORECASE).strip().lower()
    if last_part_clean in MERGED_PROVINCE_FALLBACK:
        for old_prov in MERGED_PROVINCE_FALLBACK[last_part_clean]:
            # 3a: Tên đường (đã bỏ số nhà) + Xã/Phường + Tỉnh cũ
            m3a = [strip_house_number(no_hamlet[0])] + no_hamlet[1:-1] + [old_prov]
            candidates.append(", ".join([p for p in m3a if p]) + ", Việt Nam")
            # 3b: Chỉ Xã/Phường (bỏ chữ Xa/Phuong) + Tỉnh cũ
            if len(no_hamlet) >= 2:
                ward = re.sub(r"^(x[ã]|ph[ư][ờ]ng|th[ị]\s*tr[ấ]n|tt\.?)\s+", "", no_hamlet[-2], flags=re.IGNORECASE).strip()
                candidates.append(f"{ward}, {old_prov}, Việt Nam")

    return list(dict.fromkeys(candidates))

def query_nominatim(q: str):
    time.sleep(1.1)  # Tuân thủ giới hạn 1 req/s của Nominatim
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": q, "format": "json", "limit": 1, "countrycodes": "vn"},
            headers=HEADERS,
            timeout=10,
        )
        if r.status_code == 200 and r.json():
            item = r.json()[0]
            lat, lon = float(item["lat"]), float(item["lon"])
            if is_valid_vn(lat, lon):
                return {"x": lon, "y": lat}
    except Exception as e:
        print(f"[LỖI MẠNG] {e}")
    return None

def main():
    if not CACHE_FILE.exists():
        print("Không tìm thấy geocode_cache.json!")
        return

    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        cache = json.load(f)

    empty_keys = [k for k, v in cache.items() if not v or str(v.get("x", "")).strip() == ""]
    print(f"Tổng số khóa đang trống cần vét lại: {len(empty_keys)} / {len(cache)}")

    recovered = 0
    try:
        for idx, key in enumerate(empty_keys, 1):
            cands = build_fallback_candidates(key)
            found = None
            for cand in cands:
                found = query_nominatim(cand)
                if found:
                    cache[key] = found
                    recovered += 1
                    print(f"[{idx}/{len(empty_keys)}] KHỚP: {cand} -> ({found['x']:.5f}, {found['y']:.5f})")
                    break
            if not found:
                print(f"[{idx}/{len(empty_keys)}] VẪN RỖNG: {key[:70]}...")

            if idx % CHECKPOINT_EVERY == 0 or idx == len(empty_keys):
                save_cache_atomic(cache, CACHE_FILE)
    except KeyboardInterrupt:
        print("\nĐã dừng bằng Ctrl+C. Đang lưu checkpoint...")
        save_cache_atomic(cache, CACHE_FILE)

    print(f"\nHoàn tất vét lỗi! Khôi phục thêm được: {recovered}/{len(empty_keys)} truy vấn.")
    print("Hãy chạy lại geocode_customers.py (sẽ mất ~1 giây vì đọc toàn bộ từ cache) để cập nhật file Customer_Coordinates.csv.")

if __name__ == "__main__":
    main()