import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import requests
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "Customer Location - Updrive - Dia chi khach hang.csv"
OUTPUT_CSV = BASE_DIR / "Customer_Coordinates.csv"
CACHE_FILE = BASE_DIR / "geocode_cache.json"

PROVIDER = "PHOTON"        # Chọn: "GOONG", "GOOGLE", hoặc "PHOTON" (miễn phí)
API_KEY = "YOUR_API_KEY"  # Bỏ qua nếu dùng PHOTON
MAX_WORKERS = 5
CHECKPOINT_EVERY = 50     # Lưu cache JSON mỗi 50 truy vấn
EXPORT_CSV_EVERY = 200    # Cập nhật file CSV mỗi 200 truy vấn
# ============================================

def clean_address(raw_addr: str) -> str:
    if not isinstance(raw_addr, str):
        return ""
    s = raw_addr.strip()
    s = re.sub(r"Ho\s*ChiMinh", "Hồ Chí Minh", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTP\.?\s*HCM\b", "TP. Hồ Chí Minh", s, flags=re.IGNORECASE)
    s = re.sub(r"(TĐS|TBĐS|TBĐ|Thửa đất số|Tờ bản đồ số)\s*[\d\w/-]+[,\s]*", "", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip(" ,-")

def build_search_query(name: str, addr: str) -> str:
    clean_addr = clean_address(addr)
    name_upper = str(name).upper().strip()
    if len(clean_addr) < 22 or "," not in clean_addr:
        clean_name = re.sub(r"^(WM\+|VM\+|WIN|WM|VM)\s*(VCP|VC\+)?\s*[A-Z]{3}\s*", "", str(name)).strip()
        if any(k in name_upper for k in ("WM", "VM", "WIN")):
            return f"WinMart {clean_name}, {clean_addr}, Việt Nam"
        if "BHX" in name_upper:
            return f"Bách Hóa Xanh {clean_name}, {clean_addr}, Việt Nam"
        return f"{name}, {clean_addr}, Việt Nam"
    if clean_addr.count(",") == 1:
        if name_upper.startswith(("WM+", "VM+", "WIN")):
            return f"WinMart+ {clean_addr}, Việt Nam"
        if name_upper.startswith("BHX"):
            return f"Bách Hóa Xanh {clean_addr}, Việt Nam"
    return f"{clean_addr}, Việt Nam" if "việt nam" not in clean_addr.lower() else clean_addr

def is_valid_vn_coord(lat: float, lon: float) -> bool:
    return (8.1 <= lat <= 23.4) and (102.1 <= lon <= 109.5)

def save_cache_atomic(cache: dict, path: str):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)

def export_csv_snapshot(df_valid: pd.DataFrame, customer_ids: pd.Series, cache: dict, path: str):
    out_df = pd.DataFrame({
        "STT": range(1, len(df_valid) + 1),
        "Customer ID": customer_ids.values,
        "X": df_valid["search_query"].map(lambda q: cache.get(q, {}).get("x", "")),
        "Y": df_valid["search_query"].map(lambda q: cache.get(q, {}).get("y", "")),
    })
    tmp_csv = f"{path}.tmp"
    out_df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
    os.replace(tmp_csv, path)
HEADERS = {"User-Agent": "ThesisVRPTWGeocoder/1.0 (contact: thesis@example.com)"}
def geocode_single(query: str):
    try:
        if PROVIDER == "GOONG":
            r = requests.get(
                "https://rsapi.goong.io/geocode",
                params={"address": query, "api_key": API_KEY},
                headers=HEADERS,
                timeout=10,
            )
            if r.status_code != 200:
                print(f"[LỖI GOONG {r.status_code}] {r.text[:150]}")
                return None
            data = r.json()
            if data.get("results"):
                loc = data["results"][0]["geometry"]["location"]
                lat, lon = float(loc["lat"]), float(loc["lng"])
                if is_valid_vn_coord(lat, lon):
                    return {"x": lon, "y": lat}
            return {"x": "", "y": ""}

        elif PROVIDER == "PHOTON":
            time.sleep(1.1)
            r = requests.get(
                "https://photon.komoot.io/api/",
                params={"q": query, "limit": 1},
                headers=HEADERS,
                timeout=10,
            )
            if r.status_code != 200:
                print(f"[LỖI PHOTON {r.status_code}] {r.text[:150]}")
                return None
            data = r.json()
            if data.get("features"):
                lon, lat = data["features"][0]["geometry"]["coordinates"]
                if is_valid_vn_coord(float(lat), float(lon)):
                    return {"x": float(lon), "y": float(lat)}
            return {"x": "", "y": ""}
    except Exception as e:
        print(f"[EXCEPTION] {e}")
        return None

def main():
    df = pd.read_csv(INPUT_CSV)
    df_valid = df[df["Dòng Masterdata"].notna()].copy()
    df_valid["search_query"] = df_valid.apply(
        lambda r: build_search_query(r["Tên khách hàng gốc"], r["Địa chỉ tổng hợp"]), axis=1
    )
    customer_ids = df_valid["Mã khách hàng"].apply(
        lambda x: str(int(x)) if pd.notna(x) and isinstance(x, float) and x.is_integer() else str(x).strip()
    )

    # Tự động đọc lại checkpoint cũ nếu có
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)

    unique_queries = [q for q in df_valid["search_query"].unique() if q not in cache]
    total_unique = df_valid["search_query"].nunique()
    print(f"Đã có sẵn trong cache: {total_unique - len(unique_queries)}/{total_unique} | Cần chạy tiếp: {len(unique_queries)}")

    if not unique_queries:
        export_csv_snapshot(df_valid, customer_ids, cache, OUTPUT_CSV)
        print(f"Đã hoàn tất 100%! Kết quả nằm tại {OUTPUT_CSV}.")
        return

    workers = 1 if PROVIDER == "PHOTON" else MAX_WORKERS
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(geocode_single, q): q for q in unique_queries}
            for idx, future in enumerate(as_completed(futures), 1):
                q = futures[future]
                res = future.result()
                if res is not None:
                    cache[q] = res

                if idx % CHECKPOINT_EVERY == 0 or idx == len(unique_queries):
                    save_cache_atomic(cache, CACHE_FILE)
                    print(f"[Checkpoint] Đã lưu cache: {idx}/{len(unique_queries)} truy vấn mới...")

                if idx % EXPORT_CSV_EVERY == 0 or idx == len(unique_queries):
                    export_csv_snapshot(df_valid, customer_ids, cache, OUTPUT_CSV)
                    print(f"[CSV] Đã cập nhật tiến độ ra {OUTPUT_CSV}")
    except KeyboardInterrupt:
        print("\nĐã nhận lệnh dừng (Ctrl+C). Đang lưu checkpoint khẩn cấp...")
        save_cache_atomic(cache, CACHE_FILE)
        export_csv_snapshot(df_valid, customer_ids, cache, OUTPUT_CSV)
        print("Đã lưu an toàn! Chạy lại lệnh python để tiếp tục từ điểm dừng.")

if __name__ == "__main__":
    main()