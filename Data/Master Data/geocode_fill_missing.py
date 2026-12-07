# -*- coding: utf-8 -*-
"""
geocode_fill_missing.py
=======================
Điền nốt toạ độ X (kinh độ), Y (vĩ độ) còn trống sau khi đã chạy
geocode_customers.py và retry_empty_cache.py.

Dùng CHUNG geocode_cache.json (khóa = search_query do geocode_customers.py tạo),
nên sau khi chạy xong, Customer_Coordinates.csv vẫn giữ đúng định dạng cũ.

Các phương pháp được thử lần lượt cho mỗi truy vấn còn rỗng:
  1. Chuẩn hóa địa chỉ: mở rộng viết tắt (P., Q., TP., KCN, KDC...), bỏ Tầng/Lô/Block/Shop...
  2. Địa giới hành chính trước/sau 1/7/2025: thử cả tên tỉnh mới và tỉnh cũ, bỏ cấp quận/huyện.
  3. Tìm theo POI: tên chuỗi (WinMart, Bách Hóa Xanh, GO!, Co.op, Lotte, Aeon...)
     và địa danh trong địa chỉ (chung cư, KCN, khu dân cư, chợ, Vincom...).
  4. Nhiều nhà cung cấp: Goong / Vietmap / Google (nếu có key) -> Photon -> Nominatim.
  5. Hạ dần độ chi tiết: địa chỉ -> tên đường -> phường/xã -> quận/huyện (tùy chọn).
  6. Kiểm tra: trong lãnh thổ VN, đúng tỉnh, loại kết quả quá thô (cấp tỉnh/quận),
     đánh dấu điểm dùng chung quá nhiều & điểm lệch xa các khách cùng tỉnh.
  7. Tra tay: xuất manual_review.csv (kèm link Google Maps); điền X,Y rồi lưu thành
     manual_coords.csv, chạy lại script là được nạp vào cache.

Ngoài ra: các mã Ship-To có trong đơn hàng (Transcational Data/Processed) nhưng
không có trong file địa chỉ sẽ được tìm theo tên cửa hàng và ghi ra
Customer_Coordinates_extra.csv.

Chạy:  python geocode_fill_missing.py
Dừng giữa chừng bằng Ctrl+C: cache được lưu, chạy lại sẽ tiếp tục.
"""
import json
import math
import os
import re
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import requests

# ================= CẤU HÌNH =================
BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "Customer Location - Updrive - Dia chi khach hang.csv"
OUTPUT_CSV = BASE_DIR / "Customer_Coordinates.csv"
CACHE_FILE = BASE_DIR / "geocode_cache.json"
RAW_CACHE_FILE = BASE_DIR / "geocode_raw_cache.json"        # cache từng lần gọi API (để chạy tiếp)
DETAIL_CSV = BASE_DIR / "Customer_Coordinates_detail.csv"    # X,Y + độ chính xác + nguồn + cờ cảnh báo
EXTRA_CSV = BASE_DIR / "Customer_Coordinates_extra.csv"      # mã Ship-To không có trong file địa chỉ
MANUAL_REVIEW_CSV = BASE_DIR / "manual_review.csv"           # danh sách cần tra tay
MANUAL_COORDS_CSV = BASE_DIR / "manual_coords.csv"           # bạn điền X,Y tra tay vào đây

# Thư mục đơn hàng đã xử lý (để ưu tiên các khách thực sự có giao hàng)
TRANS_PROCESSED_DIR = BASE_DIR.parent / "Transcational Data" / "Processed"

# API key (để trống "" nếu không có -> tự bỏ qua nhà cung cấp đó)
GOONG_API_KEY = os.environ.get("GOONG_API_KEY", "")
VIETMAP_API_KEY = os.environ.get("VIETMAP_API_KEY", "")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")

# Thứ tự thử nhà cung cấp (nhà cung cấp không có key sẽ tự bị bỏ qua)
PROVIDER_ORDER = ["GOONG", "VIETMAP", "GOOGLE", "PHOTON", "NOMINATIM"]

# Khoảng nghỉ tối thiểu giữa 2 lần gọi cùng 1 nhà cung cấp (giây)
RATE_LIMIT = {"GOONG": 0.1, "VIETMAP": 0.1, "GOOGLE": 0.05, "PHOTON": 1.0, "NOMINATIM": 1.1}

ACCEPT_DISTRICT_LEVEL = True   # Cho phép lấy tâm quận/huyện cũ khi mọi cách khác thất bại
MAX_CANDIDATES_PER_KEY = 14    # Giới hạn số biến thể truy vấn cho mỗi địa chỉ
SHARED_POINT_LIMIT = 5         # >= ngần này địa chỉ khác nhau cùng 1 toạ độ -> gắn cờ
FAR_FROM_PEERS_KM = 60         # lệch quá xa trung vị các khách cùng tỉnh -> gắn cờ
RETRY_SHARED_POINTS = False    # True: thử geocode lại các điểm bị dùng chung quá nhiều
CHECKPOINT_EVERY = 20
HEADERS = {"User-Agent": "ThesisVRPTW_FillMissing/1.0 (contact: thesis@example.com)"}
# ============================================

# Dùng lại đúng hàm tạo khóa cache của script gốc để khóa khớp 100%
sys.path.insert(0, str(BASE_DIR))
from geocode_customers import build_search_query  # noqa: E402

PRECISION_RANK = {"manual": 6, "address": 5, "poi": 4, "street": 3, "ward": 2, "district": 1, "": 0}


# ---------------------------------------------------------------------------
# 1. Danh mục tỉnh: sáp nhập 1/7/2025 (63 -> 34). Khóa = tỉnh mới, giá trị = tỉnh cũ gộp vào.
#    (Hãy đối chiếu lại với văn bản chính thức nếu cần dùng cho luận văn.)
# ---------------------------------------------------------------------------
NEW_TO_OLD = {
    "Hà Nội": [], "Huế": ["Thừa Thiên Huế"], "Lai Châu": [], "Điện Biên": [], "Sơn La": [],
    "Lạng Sơn": [], "Quảng Ninh": [], "Thanh Hóa": [], "Nghệ An": [], "Hà Tĩnh": [], "Cao Bằng": [],
    "Tuyên Quang": ["Hà Giang"], "Lào Cai": ["Yên Bái"], "Thái Nguyên": ["Bắc Kạn"],
    "Phú Thọ": ["Vĩnh Phúc", "Hòa Bình"], "Bắc Ninh": ["Bắc Giang"], "Hưng Yên": ["Thái Bình"],
    "Hải Phòng": ["Hải Dương"], "Ninh Bình": ["Hà Nam", "Nam Định"], "Quảng Trị": ["Quảng Bình"],
    "Đà Nẵng": ["Quảng Nam"], "Quảng Ngãi": ["Kon Tum"], "Gia Lai": ["Bình Định"],
    "Khánh Hòa": ["Ninh Thuận"], "Lâm Đồng": ["Đắk Nông", "Bình Thuận"], "Đắk Lắk": ["Phú Yên"],
    "Hồ Chí Minh": ["Bình Dương", "Bà Rịa - Vũng Tàu"], "Đồng Nai": ["Bình Phước"],
    "Tây Ninh": ["Long An"], "Cần Thơ": ["Sóc Trăng", "Hậu Giang"],
    "Vĩnh Long": ["Bến Tre", "Trà Vinh"], "Đồng Tháp": ["Tiền Giang"], "Cà Mau": ["Bạc Liêu"],
    "An Giang": ["Kiên Giang"],
}
# Tên gọi khác (không dấu, chữ thường) -> tên chuẩn
PROVINCE_ALIASES = {
    "ho chi minh": "Hồ Chí Minh", "hcm": "Hồ Chí Minh", "tphcm": "Hồ Chí Minh", "sai gon": "Hồ Chí Minh",
    "ba ria vung tau": "Bà Rịa - Vũng Tàu", "vung tau": "Bà Rịa - Vũng Tàu",
    "thua thien hue": "Thừa Thiên Huế", "dak lak": "Đắk Lắk", "dak nong": "Đắk Nông",
    "ha noi": "Hà Nội", "hanoi": "Hà Nội",
}
# Vùng trong MT_Customer -> tỉnh (chỉ dùng khi tên vùng là 1 tỉnh)
REGION_TO_PROVINCE = {"ho chi minh": "Hồ Chí Minh", "hcm": "Hồ Chí Minh", "ha noi": "Hà Nội", "an giang": "An Giang"}


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def norm(s: str) -> str:
    s = strip_accents(s).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


OLD_TO_NEW = {}
ALL_PROVINCES = {}            # norm(name) -> tên chuẩn
for new, olds in NEW_TO_OLD.items():
    ALL_PROVINCES[norm(new)] = new
    OLD_TO_NEW[new] = new
    for o in olds:
        ALL_PROVINCES[norm(o)] = o
        OLD_TO_NEW[o] = new
for k, v in PROVINCE_ALIASES.items():
    ALL_PROVINCES[k] = v


def province_group(p: str) -> list[str]:
    """Tất cả tên (mới + cũ) thuộc cùng tỉnh mới với p."""
    if not p:
        return []
    new = OLD_TO_NEW.get(p, p)
    return [new] + NEW_TO_OLD.get(new, [])


def detect_province(text: str) -> str:
    """Tìm tên tỉnh xuất hiện SAU CÙNG trong chuỗi địa chỉ."""
    t = " " + norm(text) + " "
    best, pos = "", -1
    for key, name in ALL_PROVINCES.items():
        i = t.rfind(" " + key + " ")
        if i > pos:
            best, pos = name, i
    return best


# ---------------------------------------------------------------------------
# 2. Chuẩn hóa & tách địa chỉ
# ---------------------------------------------------------------------------
ABBREV = [
    (r"\bTP\.?\s*HCM\b", "Thành phố Hồ Chí Minh"),
    (r"\bHo\s*Chi\s*Minh\b|\bHoChiMinh\b", "Hồ Chí Minh"),
    (r"(?<![\w])P\.?\s*(\d{1,2})\b", r"Phường \1"),
    (r"(?<![\w])Q\.?\s*(\d{1,2})\b", r"Quận \1"),
    (r"(?<![\w])P\.\s*", "Phường "), (r"(?<![\w])Q\.\s*", "Quận "),
    (r"(?<![\w])TP\.?\s+|(?<![\w])Tp\.\s*|(?<![\w])TP\.", "Thành phố "),
    (r"(?<![\w])TX\.\s*", "Thị xã "), (r"(?<![\w])TT\.\s*", "Thị trấn "),
    (r"(?<![\w])H\.\s*", "Huyện "), (r"(?<![\w])X\.\s*", "Xã "),
    (r"\bKCN\b", "Khu công nghiệp"), (r"\bKDC\b\.?", "Khu dân cư"), (r"\bKĐT\b", "Khu đô thị"),
    (r"\bKP\b\.?", "Khu phố"), (r"\bCC\b", "Chung cư"), (r"\bQL\b\.?\s*", "Quốc lộ "),
    (r"(?<![\w])Đ\.\s*", "Đường "),
]
JUNK_PART = re.compile(
    r"^(t[ầâ]ng|l[ầâ]u|ph[òo]ng|l[ôo]\b|block|shop|kiot|kios|ki[-\s]?[ốo]t|c[ăa]n h[ộo]|s[àa]n|"
    r"nh[àa] kho|kho\b|t[òo]a|kh[ốo]i|gian h[àa]ng|sh\d|officetel|th[ửu]a|t[ờo] b[ảa]n)",
    re.IGNORECASE)
HAMLET_PART = re.compile(r"^(t[ổo]\b|[ấa]p\b|th[ôo]n\b|x[óo]m\b|khu ph[ốo]|kh[óo]m\b|khu\s*\d)", re.IGNORECASE)
WARD_PART = re.compile(r"^(ph[ưu][ờo]ng|x[ãa]|th[ịi] tr[ấa]n)\b", re.IGNORECASE)
DISTRICT_PART = re.compile(r"^(qu[ậa]n|huy[ệe]n|th[ịi] x[ãa])\b", re.IGNORECASE)
CITY_PART = re.compile(r"^(th[àa]nh ph[ốo]|t[ỉi]nh)\b", re.IGNORECASE)
LANDMARK = re.compile(
    r"(chung c[ưu]|khu d[âa]n c[ưu]|khu c[ôo]ng nghi[ệe]p|c[ụu]m c[ôo]ng nghi[ệe]p|khu [đd][ôo] th[ịi]|"
    r"vincom|ch[ợo] |trung t[âa]m th[ưu][ơo]ng m[ạa]i|t[òo]a nh[àa]|khu t[áa]i [đd][ịi]nh c[ưu]|"
    r"si[êe]u th[ịi]|b[ệe]nh vi[ệe]n|tr[ưu][ờo]ng )", re.IGNORECASE)
HOUSE_NO = re.compile(r"^(?:s[ốo]\s*)?[\w]*\d[\w./\-–]*(?:\s*[-–,]\s*[\w]*\d[\w./\-]*)*\s+", re.IGNORECASE)

CHAINS = [
    (re.compile(r"^(WM\+|VM\+|WIN\b|WINMART|VINMART|WM\b|VM\b)", re.I), "WinMart"),
    (re.compile(r"^BHX|B[AÁ]CH H[OÓ]A XANH", re.I), "Bách Hóa Xanh"),
    (re.compile(r"\bGO!|\bBIG ?C\b", re.I), "GO!"),
    (re.compile(r"CO\.?OP ?MART|COOPMART|CO\.?OP ?FOOD|COOPFOOD", re.I), "Co.opmart"),
    (re.compile(r"\bLOTTE\b", re.I), "Lotte Mart"),
    (re.compile(r"\bAEON\b", re.I), "AEON"),
    (re.compile(r"\bTOPS( MARKET)?\b", re.I), "Tops Market"),
    (re.compile(r"\bEMART\b", re.I), "Emart"),
    (re.compile(r"MEGA ?MARKET|\bMM\b", re.I), "MM Mega Market"),
    (re.compile(r"\bSATRA\b", re.I), "Satra"),
    (re.compile(r"CIRCLE ?K", re.I), "Circle K"),
    (re.compile(r"FAMILY ?MART", re.I), "FamilyMart"),
    (re.compile(r"MINISTOP", re.I), "Ministop"),
]


def expand_abbrev(s: str) -> str:
    s = str(s or "")
    s = re.sub(r"(,?\s*vi[eệ]t\s*nam\.?)+\s*$", "", s.strip(), flags=re.IGNORECASE)
    for pat, rep in ABBREV:
        s = re.sub(pat, rep, s)
    # "Quận 4. Thành phố" -> "Quận 4, Thành phố"
    s = re.sub(r"\.\s+(?=(Phường|Xã|Quận|Huyện|Thị xã|Thành phố|Tỉnh)\b)", ", ", s)
    return re.sub(r"\s+", " ", s).strip(" ,.-")


def split_address(addr: str) -> dict:
    s = expand_abbrev(addr)
    parts = [p.strip(" .") for p in re.split(r"[,;]", s) if p.strip(" .")]
    info = {"street": "", "ward": "", "district": "", "province": "", "landmarks": [], "clean": s}
    info["province"] = detect_province(s)
    for p in parts:
        if WARD_PART.match(p) and not info["ward"]:
            info["ward"] = p
        elif DISTRICT_PART.match(p) and not info["district"]:
            info["district"] = p
        elif CITY_PART.match(p):
            name = CITY_PART.sub("", p).strip()
            if norm(name) not in ALL_PROVINCES and not info["district"]:
                info["district"] = p            # thành phố trực thuộc tỉnh cũ (Thủ Dầu Một, Biên Hòa...)
        elif norm(p) in ALL_PROVINCES:
            continue
        elif LANDMARK.search(p) and not JUNK_PART.match(p):
            info["landmarks"].append(HOUSE_NO.sub("", p).strip())
        elif JUNK_PART.match(p) or HAMLET_PART.match(p):
            continue
        elif not info["street"]:
            st = HOUSE_NO.sub("", p).strip()
            if st and not re.fullmatch(r"[\w./\-–]*\d[\w./\-–]*", st):
                info["street"] = st
    return info


def detect_chain(name: str):
    for pat, chain in CHAINS:
        if pat.search(str(name or "")):
            return chain
    return None


# Mã vùng trong tên cửa hàng (BHX_QNA_..., WM+ HCM ...) -> tỉnh
NAME_REGION_CODES = {
    "HCM": "Hồ Chí Minh", "HNI": "Hà Nội", "HN": "Hà Nội", "QNA": "Quảng Nam", "CTH": "Cần Thơ",
    "BDU": "Bình Dương", "HPH": "Hải Phòng", "DNA": "Đà Nẵng", "DNI": "Đồng Nai", "LAN": "Long An",
    "BRV": "Bà Rịa - Vũng Tàu", "TGI": "Tiền Giang", "AGI": "An Giang", "KGI": "Kiên Giang",
    "VLO": "Vĩnh Long", "BTR": "Bến Tre", "STR": "Sóc Trăng", "CMA": "Cà Mau", "KHA": "Khánh Hòa",
}


def province_from_name(name: str) -> str:
    p = detect_province(name)
    if p:
        return p
    for tok in re.findall(r"[A-Z]{2,3}", str(name or "")):
        if tok in NAME_REGION_CODES:
            return NAME_REGION_CODES[tok]
    return ""


def clean_store_name(name: str) -> str:
    s = str(name or "")
    s = re.sub(r"^BHX_[A-Z]{2,3}_[A-Z0-9]{2,4}\s*-?\s*", "", s)           # BHX_CTH_TNO - ...
    s = re.sub(r"^(WM\+|VM\+|WIN|WM|VM|VIN|BHX)[_\s]*([A-Z]{2,3}\b)?[_\s-]*", "", s)
    s = re.sub(r"(?i)giao\s*h[aà]ng\s*t[aạ]i|si[eê]u\s*th[iị]|go!|big\s*c\b|kho\s*dc\b", " ", s)
    for pat, _ in CHAINS:                       # bỏ tên chuỗi lặp lại trong tên cửa hàng
        s = pat.sub(" ", s)
    return re.sub(r"[\s_-]+", " ", s).strip()


def build_candidates(name: str, addr: str, province_hint: str = "") -> list[tuple[str, str, str]]:
    """Trả về danh sách (truy vấn, độ chính xác mong đợi, tỉnh kỳ vọng, chuỗi bắt buộc), từ chi tiết đến tổng quát."""
    info = split_address(addr) if addr else {"street": "", "ward": "", "district": "", "province": "",
                                               "landmarks": [], "clean": ""}
    written = info["province"] or province_hint                 # tỉnh như đang ghi trong địa chỉ
    new = OLD_TO_NEW.get(written, written)
    ward, dist, street = info["ward"], info["district"], info["street"]
    if dist and written:
        # Địa chỉ kiểu CŨ (còn quận/huyện): giữ nguyên tỉnh đã ghi, sau đó thử tên tỉnh mới
        provs = [written] + ([new] if new != written else [])
    elif written:
        # Địa chỉ kiểu MỚI (không còn quận/huyện): tỉnh mới trước, các tỉnh cũ để dự phòng
        provs = list(dict.fromkeys([written, new] + NEW_TO_OLD.get(new, [])))
    else:
        provs = [""]
    ward_bare = WARD_PART.sub("", ward).strip()
    chain = detect_chain(name)
    c = []

    ward_token = norm(ward_bare if ward_bare and not ward_bare.isdigit() else ward)

    def add(q, prec, must=""):
        """must: chuỗi bắt buộc phải có trong kết quả trả về (tên phường/xã)."""
        q = re.sub(r"(,\s*)+", ", ", q).strip(" ,")
        if q and len(q) > 3:
            c.append((q + ", Việt Nam", prec, written, must))

    # (a) địa chỉ đầy đủ đã chuẩn hóa
    if street or ward:
        if dist:
            add(", ".join(x for x in [street, ward, dist, written] if x), "address")
        for p in provs:
            add(", ".join(x for x in [street, ward, p] if x), "address", ward_token if ward else "")
    # (b) POI: tên chuỗi + tên đường / tên cửa hàng / phường
    if chain:
        store = clean_store_name(name)
        for p in provs[:2]:
            if street:
                add(f"{chain} {street}, {p}", "poi")
            if store and norm(store) != norm(street):
                add(f"{chain} {store}, {p}", "poi")
            if ward:
                add(f"{chain}, {ward}, {p}", "poi", ward_token)
    # (c) địa danh trong địa chỉ: chung cư, KCN, khu dân cư, chợ...
    for lm in info["landmarks"][:2]:
        for p in provs[:2]:
            add(f"{lm}, {p}", "poi")
    # (d) tên khách hàng là tên cửa hàng (không phải "Công ty ...")
    if name and not chain and not re.match(r"^(cong ty|cty|dntn|doanh nghiep|ho kinh doanh)",
                                           strip_accents(name).lower()):
        add(f"{name}, {provs[0]}", "poi")
    generic_street = bool(re.match(r"(?i)^(đường|duong)?\s*(số|so)?\s*\d+[a-z]?$", street))
    # (e) chỉ tên đường (bỏ qua tên chung chung như "Đường số 5" nếu không có phường)
    if street and not (generic_street and not ward):
        if dist:
            add(f"{street}, {dist}, {written}", "street")
        for p in provs[:2]:                     # không ghép tên đường với tỉnh cũ khác (dễ trùng tên đường)
            if not generic_street:
                add(f"{street}, {p}", "street")
    # (f) phường/xã
    if ward:
        if dist:
            add(f"{ward}, {dist}, {written}", "ward")
        for p in provs:
            if not ward_bare.isdigit():          # "Phường 5, HCM" quá mơ hồ nếu thiếu quận
                add(f"{ward}, {p}", "ward", ward_token)
            if ward_bare and not ward_bare.isdigit():
                add(f"{ward_bare}, {p}", "ward", ward_token)
    # (g) quận/huyện cũ (tùy chọn, độ chính xác thấp)
    if ACCEPT_DISTRICT_LEVEL and dist:
        add(f"{dist}, {written}", "district")
    seen, out = set(), []
    for item in c:
        if item[0] not in seen:
            seen.add(item[0])
            out.append(item)
    return out[:MAX_CANDIDATES_PER_KEY]


# ---------------------------------------------------------------------------
# 3. Nhà cung cấp (mỗi hàm trả về list kết quả {lat, lon, text, type})
# ---------------------------------------------------------------------------
_last_call = defaultdict(float)
_locks = defaultdict(threading.Lock)


def _wait(provider):
    with _locks[provider]:
        dt = time.time() - _last_call[provider]
        if dt < RATE_LIMIT[provider]:
            time.sleep(RATE_LIMIT[provider] - dt)
        _last_call[provider] = time.time()


def _get(url, params, provider, headers=None):
    _wait(provider)
    r = requests.get(url, params=params, headers=headers or HEADERS, timeout=15)
    if r.status_code == 429:
        print(f"  [{provider}] bị giới hạn (429) - nghỉ 30 giây")
        time.sleep(30)
        return None
    if r.status_code != 200:
        print(f"  [{provider} {r.status_code}] {r.text[:120]}")
        return None
    return r.json()


def q_photon(q):
    d = _get("https://photon.komoot.io/api/", {"q": q, "limit": 3}, "PHOTON")
    out = []
    for f in (d or {}).get("features", []):
        lon, lat = f["geometry"]["coordinates"]
        pr = f.get("properties", {})
        out.append({"lat": lat, "lon": lon, "type": pr.get("type", ""),
                    "text": " ".join(str(v) for v in pr.values() if isinstance(v, str))})
    return out


def q_nominatim(q):
    d = _get("https://nominatim.openstreetmap.org/search",
             {"q": q, "format": "jsonv2", "limit": 3, "countrycodes": "vn", "addressdetails": 1}, "NOMINATIM")
    out = []
    for it in d or []:
        out.append({"lat": float(it["lat"]), "lon": float(it["lon"]),
                    "type": it.get("addresstype") or it.get("type", ""),
                    "text": it.get("display_name", "") + " " + " ".join(map(str, (it.get("address") or {}).values()))})
    return out


def q_goong(q):
    d = _get("https://rsapi.goong.io/geocode", {"address": q, "api_key": GOONG_API_KEY}, "GOONG")
    out = []
    for it in (d or {}).get("results", [])[:3]:
        loc = it["geometry"]["location"]
        out.append({"lat": float(loc["lat"]), "lon": float(loc["lng"]), "type": "goong",
                    "text": it.get("formatted_address", "") + " " + json.dumps(it.get("compound", {}), ensure_ascii=False)})
    return out


def q_vietmap(q):
    # search/v3 -> ref_id, place/v3 -> lat/lng (kiểm tra lại tài liệu Vietmap nếu API thay đổi)
    d = _get("https://maps.vietmap.vn/api/search/v3", {"apikey": VIETMAP_API_KEY, "text": q}, "VIETMAP")
    out = []
    for it in (d or [])[:2]:
        ref = it.get("ref_id")
        if not ref:
            continue
        p = _get("https://maps.vietmap.vn/api/place/v3", {"apikey": VIETMAP_API_KEY, "refid": ref}, "VIETMAP")
        if p and "lat" in p:
            out.append({"lat": float(p["lat"]), "lon": float(p["lng"]), "type": "vietmap",
                        "text": f"{p.get('display', '')} {p.get('city', '')} {it.get('address', '')}"})
    return out


GOOGLE_TYPE = {"ROOFTOP": "house", "RANGE_INTERPOLATED": "street", "GEOMETRIC_CENTER": "street", "APPROXIMATE": "area"}


def q_google(q):
    d = _get("https://maps.googleapis.com/maps/api/geocode/json",
             {"address": q, "key": GOOGLE_API_KEY, "region": "vn", "components": "country:VN"}, "GOOGLE")
    out = []
    for it in (d or {}).get("results", [])[:3]:
        loc = it["geometry"]["location"]
        gtypes = set(it.get("types", []))
        t = "state" if gtypes & {"administrative_area_level_1", "country"} else \
            "county" if "administrative_area_level_2" in gtypes else GOOGLE_TYPE.get(it["geometry"].get("location_type"), "")
        out.append({"lat": loc["lat"], "lon": loc["lng"], "type": t, "text": it.get("formatted_address", "")})
    return out


PROVIDERS = {"GOONG": (q_goong, GOONG_API_KEY), "VIETMAP": (q_vietmap, VIETMAP_API_KEY),
             "GOOGLE": (q_google, GOOGLE_API_KEY), "PHOTON": (q_photon, "free"), "NOMINATIM": (q_nominatim, "free")}
ACTIVE_PROVIDERS = [p for p in PROVIDER_ORDER if PROVIDERS[p][1]]

# ---------------------------------------------------------------------------
# 4. Kiểm tra kết quả
# ---------------------------------------------------------------------------
ALWAYS_TOO_COARSE = {"country", "state", "region", "province", "county"}
COARSE_FOR_DETAIL = ALWAYS_TOO_COARSE | {"city", "town", "municipality", "city_district", "district", "area",
                                         "suburb", "quarter", "village", "administrative"}


def is_valid_vn(lat, lon):
    return 8.1 <= lat <= 23.4 and 102.1 <= lon <= 109.5


def accept(res, expected_prec, expected_prov, must=""):
    if not is_valid_vn(res["lat"], res["lon"]):
        return False
    txt_all = " " + norm(res.get("text", "")) + " "
    if must and txt_all.strip() and (" " + must + " ") not in txt_all:
        return False        # kết quả không nằm trong đúng phường/xã đã ghi
    t = str(res.get("type", "")).lower()
    if t in ALWAYS_TOO_COARSE:
        return False
    if expected_prec in ("address", "poi", "street") and t in COARSE_FOR_DETAIL:
        return False
    if expected_prec == "ward" and t in {"city", "town", "municipality"}:
        return False
    if expected_prov:   # kết quả phải nằm trong tỉnh mới hoặc 1 tỉnh cũ tương ứng
        txt = " " + norm(res.get("text", "")) + " "
        names = [norm(p) for p in province_group(expected_prov)]
        if norm(expected_prov) in ("ho chi minh",):
            names += ["hcm", "sai gon", "saigon"]
        if txt.strip() and not any(" " + n + " " in txt for n in names):
            return False
    return True


def haversine(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a[1], a[0], b[1], b[0]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


# ---------------------------------------------------------------------------
# 5. Cache
# ---------------------------------------------------------------------------
def load_json(path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_json_atomic(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def is_empty(v):
    return not v or str(v.get("x", "")).strip() == ""


def geocode_candidates(cands, raw_cache):
    """Thử lần lượt từng biến thể x từng nhà cung cấp; trả về kết quả đầu tiên hợp lệ."""
    for q, prec, prov, must in cands:
        for pname in ACTIVE_PROVIDERS:
            rk = f"{pname}|{q}"
            if rk not in raw_cache:
                try:
                    raw_cache[rk] = PROVIDERS[pname][0](q)
                except Exception as e:      # lỗi mạng: không lưu, lần sau thử lại
                    print(f"  [{pname} EXCEPTION] {e}")
                    continue
                if raw_cache[rk] is None:
                    del raw_cache[rk]
                    continue
            for res in raw_cache.get(rk) or []:
                if accept(res, prec, prov, must):
                    return {"x": float(res["lon"]), "y": float(res["lat"]), "precision": prec,
                            "source": pname, "matched_query": q}
    return None


# ---------------------------------------------------------------------------
# 6. Dữ liệu đầu vào
# ---------------------------------------------------------------------------
def clean_id(x):
    if pd.isna(x):
        return ""
    s = str(x).strip()
    return s[:-2] if s.endswith(".0") else s


def load_master():
    df = pd.read_csv(INPUT_CSV)
    df = df[df["Dòng Masterdata"].notna()].copy()
    df["search_query"] = df.apply(lambda r: build_search_query(r["Tên khách hàng gốc"], r["Địa chỉ tổng hợp"]), axis=1)
    df["Customer ID"] = df["Mã khách hàng"].map(clean_id)
    return df


def load_transaction_customers():
    """Mã Ship-To + tên từ các file đơn hàng đã xử lý."""
    rows = []
    for f in sorted(TRANS_PROCESSED_DIR.glob("*.xlsx")) if TRANS_PROCESSED_DIR.exists() else []:
        try:
            d = pd.read_excel(f, dtype=str, usecols=["Ship-To Party", "Name of the ship-to party"])
            rows.append(d)
        except Exception as e:
            print(f"[BỎ QUA] {f.name}: {e}")
    if not rows:
        return pd.DataFrame(columns=["Customer ID", "Name"])
    d = pd.concat(rows).dropna().drop_duplicates("Ship-To Party")
    return d.rename(columns={"Ship-To Party": "Customer ID", "Name of the ship-to party": "Name"})


def apply_manual(cache, extra):
    """Nạp manual_coords.csv (cột: search_query hoặc Customer ID, X, Y)."""
    if not MANUAL_COORDS_CSV.exists():
        return 0
    m = pd.read_csv(MANUAL_COORDS_CSV, dtype=str)
    n = 0
    for _, r in m.iterrows():
        try:
            x, y = float(str(r.get("X", "")).replace(",", ".")), float(str(r.get("Y", "")).replace(",", "."))
        except ValueError:
            continue
        if not is_valid_vn(y, x):
            print(f"[MANUAL] Bỏ qua toạ độ ngoài VN: {r.to_dict()}")
            continue
        val = {"x": x, "y": y, "precision": "manual", "source": "MANUAL", "matched_query": ""}
        key = str(r.get("search_query", "") or "").strip()
        if key and key != "nan":
            cache[key] = val
            n += 1
        elif str(r.get("Customer ID", "")).strip():
            extra[clean_id(r["Customer ID"])] = val
            n += 1
    return n


# ---------------------------------------------------------------------------
# 7. Đánh giá chất lượng toàn bộ toạ độ
# ---------------------------------------------------------------------------
def quality_flags(df, cache):
    key_coord = {k: (float(v["x"]), float(v["y"])) for k, v in cache.items() if not is_empty(v)}
    # (a) 1 toạ độ dùng cho nhiều địa chỉ khác nhau
    coord_keys = defaultdict(set)
    for k, c in key_coord.items():
        coord_keys[(round(c[0], 6), round(c[1], 6))].add(k)
    shared = {k for ks in coord_keys.values() if len(ks) >= SHARED_POINT_LIMIT for k in ks}
    # (b) lệch xa trung vị các khách cùng tỉnh
    prov_of = {q: OLD_TO_NEW.get(detect_province(q), detect_province(q)) for q in key_coord}
    groups = defaultdict(list)
    for q, p in prov_of.items():
        if p:
            groups[p].append(key_coord[q])
    med = {p: (sorted(x for x, _ in pts)[len(pts) // 2], sorted(y for _, y in pts)[len(pts) // 2])
           for p, pts in groups.items() if len(pts) >= 5}
    flags = {}
    for q, c in key_coord.items():
        f = []
        if q in shared:
            f.append(f"shared_point_x{len(coord_keys[(round(c[0], 6), round(c[1], 6))])}")
        p = prov_of.get(q)
        if p in med and haversine(c, med[p]) > FAR_FROM_PEERS_KM:
            f.append(f"far_from_{norm(p).replace(' ', '_')}_{haversine(c, med[p]):.0f}km")
        flags[q] = ";".join(f)
    return flags, shared


# ---------------------------------------------------------------------------
# 8. Chương trình chính
# ---------------------------------------------------------------------------
def main():
    print("Nhà cung cấp đang dùng:", ", ".join(ACTIVE_PROVIDERS))
    df = load_master()
    cache = load_json(CACHE_FILE)
    raw_cache = load_json(RAW_CACHE_FILE)
    extra_cache = load_json(BASE_DIR / "geocode_extra_cache.json")
    trans = load_transaction_customers()
    trans_ids = set(trans["Customer ID"])

    n_manual = apply_manual(cache, extra_cache)
    if n_manual:
        print(f"Đã nạp {n_manual} toạ độ tra tay từ {MANUAL_COORDS_CSV.name}")

    # Thông tin cho mỗi khóa cache: tên + địa chỉ gốc + có trong đơn hàng không
    key_info = {}
    for _, r in df.iterrows():
        k = r["search_query"]
        info = key_info.setdefault(k, {"name": r["Tên khách hàng gốc"], "addr": r["Địa chỉ tổng hợp"],
                                       "region": r.get("Khu vực gốc", ""), "ids": set()})
        info["ids"].add(r["Customer ID"])

    todo = [k for k in key_info if is_empty(cache.get(k))]
    if RETRY_SHARED_POINTS:
        _, shared = quality_flags(df, cache)
        todo += [k for k in key_info if k in shared and cache.get(k, {}).get("precision") != "manual"]
    # Ưu tiên khóa có khách hàng xuất hiện trong đơn hàng
    todo.sort(key=lambda k: 0 if key_info[k]["ids"] & trans_ids else 1)
    n_pri = sum(1 for k in todo if key_info[k]["ids"] & trans_ids)
    print(f"Khóa cần xử lý: {len(todo)} (trong đó {n_pri} khóa có khách xuất hiện trong đơn hàng)")

    # Mã Ship-To trong đơn hàng nhưng không có trong file địa chỉ
    master_ids = set(df["Customer ID"])
    extra_todo = trans[~trans["Customer ID"].isin(master_ids)]
    extra_todo = extra_todo[[is_empty(extra_cache.get(i)) for i in extra_todo["Customer ID"]]]
    print(f"Mã Ship-To không có trong file địa chỉ, cần tìm theo tên: {len(extra_todo)}")

    found = 0
    stats = Counter()
    try:
        for i, k in enumerate(todo, 1):
            info = key_info[k]
            region_hint = REGION_TO_PROVINCE.get(norm(info["region"]), "") or province_from_name(info["name"])
            cands = build_candidates(info["name"], info["addr"], region_hint)
            res = geocode_candidates(cands, raw_cache)
            old = cache.get(k)
            if res and (is_empty(old) or PRECISION_RANK[res["precision"]] >= PRECISION_RANK["street"]):
                cache[k] = res
                found += 1
                stats[res["precision"]] += 1
                print(f"[{i}/{len(todo)}] {res['precision']:8s} {res['source']:9s} {res['matched_query'][:80]}")
            else:
                print(f"[{i}/{len(todo)}] VẪN RỖNG: {k[:80]}")
            if i % CHECKPOINT_EVERY == 0:
                save_json_atomic(cache, CACHE_FILE)
                save_json_atomic(raw_cache, RAW_CACHE_FILE)

        for j, (_, r) in enumerate(extra_todo.iterrows(), 1):
            cands = build_candidates(r["Name"], "", province_from_name(r["Name"]))
            res = geocode_candidates(cands, raw_cache) if cands else None
            if res:
                extra_cache[r["Customer ID"]] = res
                print(f"[extra {j}/{len(extra_todo)}] {res['precision']} {res['matched_query'][:80]}")
            else:
                print(f"[extra {j}/{len(extra_todo)}] KHÔNG TÌM ĐƯỢC: {r['Name']}")
    except KeyboardInterrupt:
        print("\nĐã dừng bằng Ctrl+C. Đang lưu...")
    finally:
        save_json_atomic(cache, CACHE_FILE)
        save_json_atomic(raw_cache, RAW_CACHE_FILE)
        save_json_atomic(extra_cache, BASE_DIR / "geocode_extra_cache.json")

    export_all(df, cache, extra_cache, trans, trans_ids)
    print(f"\nTìm thêm được: {found}/{len(todo)} khóa  | theo độ chính xác: {dict(stats)}")


def export_all(df, cache, extra_cache, trans, trans_ids):
    flags, _ = quality_flags(df, cache)
    # (1) Customer_Coordinates.csv: giữ đúng định dạng của geocode_customers.py
    out = pd.DataFrame({
        "STT": range(1, len(df) + 1),
        "Customer ID": df["Customer ID"].values,
        "X": df["search_query"].map(lambda q: cache.get(q, {}).get("x", "")).values,
        "Y": df["search_query"].map(lambda q: cache.get(q, {}).get("y", "")).values,
    })
    out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    # (2) bản chi tiết
    det = out.copy()
    det["Tên khách hàng"] = df["Tên khách hàng gốc"].values
    det["Địa chỉ"] = df["Địa chỉ tổng hợp"].values
    det["search_query"] = df["search_query"].values
    det["precision"] = det["search_query"].map(lambda q: cache.get(q, {}).get("precision", "" if is_empty(cache.get(q)) else "v1_chua_ro"))
    det["source"] = det["search_query"].map(lambda q: cache.get(q, {}).get("source", "" if is_empty(cache.get(q)) else "geocode_customers/retry (v1)"))
    det["matched_query"] = det["search_query"].map(lambda q: cache.get(q, {}).get("matched_query", ""))
    det["flags"] = det["search_query"].map(lambda q: flags.get(q, ""))
    det["in_orders"] = det["Customer ID"].isin(trans_ids)
    det.to_csv(DETAIL_CSV, index=False, encoding="utf-8-sig")
    # (3) mã chỉ có trong đơn hàng
    master_ids = set(df["Customer ID"])
    ex = trans[~trans["Customer ID"].isin(master_ids)].copy()
    ex["X"] = ex["Customer ID"].map(lambda i: extra_cache.get(i, {}).get("x", ""))
    ex["Y"] = ex["Customer ID"].map(lambda i: extra_cache.get(i, {}).get("y", ""))
    ex["precision"] = ex["Customer ID"].map(lambda i: extra_cache.get(i, {}).get("precision", ""))
    ex["matched_query"] = ex["Customer ID"].map(lambda i: extra_cache.get(i, {}).get("matched_query", ""))
    ex.to_csv(EXTRA_CSV, index=False, encoding="utf-8-sig")
    # (4) danh sách tra tay: còn rỗng, hoặc chỉ tới mức quận/huyện, hoặc bị gắn cờ
    need = det[(det["X"] == "") | (det["precision"] == "district") | (det["flags"] != "")].copy()
    need = need.drop_duplicates("search_query")
    need["Google Maps"] = need["Địa chỉ"].map(
        lambda a: "https://www.google.com/maps/search/?api=1&query=" + requests.utils.quote(str(a)))
    need["Lý do"] = need.apply(lambda r: "chưa có toạ độ" if r["X"] == "" else (r["flags"] or "chỉ tới quận/huyện"), axis=1)
    need = need.sort_values(["in_orders", "Lý do"], ascending=[False, True])
    cols = ["search_query", "Customer ID", "Tên khách hàng", "Địa chỉ", "Lý do", "in_orders", "Google Maps", "X", "Y"]
    ex_need = ex[ex["X"] == ""].rename(columns={"Name": "Tên khách hàng"})
    ex_need = ex_need.assign(search_query="", **{"Địa chỉ": "", "Lý do": "không có trong file địa chỉ", "in_orders": True,
                                                  "Google Maps": ex_need["Tên khách hàng"].map(
                                                      lambda n: "https://www.google.com/maps/search/?api=1&query=" + requests.utils.quote(str(n)))})
    manual = pd.concat([need[cols], ex_need[cols]], ignore_index=True)
    manual["X"], manual["Y"] = "", ""      # để trống cho bạn điền
    manual.to_csv(MANUAL_REVIEW_CSV, index=False, encoding="utf-8-sig")

    filled = (out["X"] != "").sum()
    in_orders = det[det["in_orders"]]
    print("\n========== TỔNG KẾT ==========")
    print(f"Customer_Coordinates.csv : {filled}/{len(out)} dòng có toạ độ")
    print(f"Khách có trong đơn hàng  : {(in_orders['X'] != '').sum()}/{len(in_orders)} dòng có toạ độ")
    print(f"Mã chỉ có trong đơn hàng : {(ex['X'] != '').sum()}/{len(ex)} có toạ độ -> {EXTRA_CSV.name}")
    print(f"Cần tra tay / kiểm tra   : {len(manual)} dòng -> {MANUAL_REVIEW_CSV.name}")
    print(f"  Điền X (kinh độ), Y (vĩ độ) vào file đó, lưu thành {MANUAL_COORDS_CSV.name} rồi chạy lại script.")


if __name__ == "__main__":
    main()
