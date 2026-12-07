"""Hàm dùng chung cho pipeline (chỉ cần numpy/pandas, không cần shapely/rapidfuzz)."""
import difflib
import json
import re
import unicodedata

import numpy as np

# ---------------------------------------------------------------- chuẩn hoá chữ
def norm(s):
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "D").lower()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def norm_store(s):
    """Tên cửa hàng đã bỏ tiền tố chuỗi + mã tỉnh, để so khớp."""
    s = norm(s)
    s = re.sub(r"^(wm vcp|wm vc|wm|win|vm|vin ad|go|bhx)\s+", "", s)
    s = re.sub(r"^(hcm|bdg|vtu)\s+", "", s)
    return s


def _ratio(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def similarity(a, b):
    """max(ratio, token-set ratio) – gần với rapidfuzz.token_set_ratio."""
    ta, tb = set(a.split()), set(b.split())
    inter = " ".join(sorted(ta & tb))
    s2 = (inter + " " + " ".join(sorted(ta - tb))).strip()
    s3 = (inter + " " + " ".join(sorted(tb - ta))).strip()
    ts = max(_ratio(inter, s2), _ratio(inter, s3), _ratio(s2, s3)) if inter else 0.0
    return max(_ratio(a, b), ts)


def digits(s):
    return re.findall(r"\d+", s)


GENERIC = re.compile(r"^(cong ty|cty|cn|chi nhanh|doanh nghiep|dntn|ho kinh doanh|hkd)\b")


def safe_global_name(q, min_len=8):
    """Tên đủ đặc trưng để so khớp với toàn bộ file toạ độ (không phải tên công ty chung chung)."""
    return len(q) >= min_len and not GENERIC.match(q)


# ---------------------------------------------------------------- loại khách / mã tỉnh
CHAINS = [
    (r"^(wm|win|vm|vin ad|winmart|vinmart)\b", "WinMart"),
    (r"\bgo\b|big c|bigc", "GO!/BigC"),
    (r"co ?op|coopmart|coop", "Co.op"),
    (r"^bhx|bach hoa xanh", "Bách Hóa Xanh"),
    (r"lotte", "Lotte"),
    (r"aeon", "AEON"),
    (r"mega|^mm |^mt ", "MM Mega"),
    (r"tops market|tops ", "Tops Market"),
    (r"satra", "Satra"),
    (r"e ?mart", "Emart"),
    (r"circle k|family ?mart|ministop|gs25|7 eleven|sieu thi|mini ?mart|cua hang", "Bán lẻ khác"),
]


def chain_of(name):
    s = norm(name)
    for pat, lab in CHAINS:
        if re.search(pat, s):
            return lab
    return None


def loai_khach(name):
    return "Bán lẻ" if chain_of(name) else "NPP/Công ty"


IN_HCM_CODES = {"HCM"}
_CODE_RE = re.compile(r"^(?:WM\+|WM VC\+|WM VCP|WM|WIN|VM\+|VIN AD|GO!)\s+([A-Z]{3})\b")
_BHX_RE = re.compile(r"BHX_([A-Z]{3})_")


def province_code(name):
    """Mã tỉnh trong tên cửa hàng (WM+ CTO ..., BHX_LAN_...). None nếu không có."""
    name = str(name)
    m = _CODE_RE.match(name) or _BHX_RE.search(name)
    return m.group(1) if m else None


OTHER_PROVINCES = ["an giang", "ba ria", "vung tau", "bac giang", "bac kan", "bac lieu", "bac ninh", "ben tre",
    "binh dinh", "binh duong", "binh phuoc", "binh thuan", "ca mau", "can tho", "cao bang", "da nang", "dak lak",
    "dak nong", "dien bien", "dong nai", "dong thap", "gia lai", "ha giang", "ha nam", "ha noi", "ha tinh",
    "hai duong", "hai phong", "hau giang", "hoa binh", "hung yen", "khanh hoa", "kien giang", "kon tum", "lai chau",
    "lam dong", "lang son", "lao cai", "long an", "nam dinh", "nghe an", "ninh binh", "ninh thuan", "phu tho",
    "phu yen", "quang binh", "quang nam", "quang ngai", "quang ninh", "quang tri", "soc trang", "son la", "tay ninh",
    "thai binh", "thai nguyen", "thanh hoa", "hue", "tien giang", "tra vinh", "tuyen quang", "vinh long",
    "vinh phuc", "yen bai"]
_CN_RE = re.compile(r"^(cn|chi nhanh|kho|kho dc|dc)\s+(" + "|".join(OTHER_PROVINCES) + r")\b")


def is_other_province(name):
    """Mã tỉnh khác trong tên (WM+ CTO…, BHX_LAN_…) hoặc tên chi nhánh tỉnh (CN HAU GIANG…)."""
    c = province_code(name)
    if c is not None and c not in IN_HCM_CODES:
        return True
    return bool(_CN_RE.match(norm(name)))


# ---------------------------------------------------------------- hình học
def load_polygon(path):
    g = json.load(open(path, encoding="utf-8"))["features"][0]["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    return [[np.asarray(r, float) for r in p] for p in polys]


def _in_ring(x, y, ring):
    xs, ys = ring[:, 0], ring[:, 1]
    x1, y1 = xs[:-1], ys[:-1]
    x2, y2 = xs[1:], ys[1:]
    inside = np.zeros(len(x), bool)
    for a, b, c, d in zip(x1, y1, x2, y2):
        cond = ((b > y) != (d > y)) & (x < (c - a) * (y - b) / (d - b + 1e-300) + a)
        inside ^= cond
    return inside


def in_polygon(lat, lng, polys):
    """Điểm (lat, lng) có nằm trong đa giác (lng, lat) không. Hỗ trợ lỗ."""
    lat = np.asarray(lat, float)
    lng = np.asarray(lng, float)
    res = np.zeros(len(lat), bool)
    for p in polys:
        r = _in_ring(lng, lat, p[0])
        for hole in p[1:]:
            r &= ~_in_ring(lng, lat, hole)
        res |= r
    return res


def haversine_matrix(lat, lng):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lng, float))
    h = (np.sin((la[None] - la[:, None]) / 2) ** 2
         + np.cos(la[:, None]) * np.cos(la[None]) * np.sin((lo[None] - lo[:, None]) / 2) ** 2)
    return (2 * 6371.0088 * np.arcsin(np.sqrt(h))).astype(np.float32)


def hm_to_min(s):
    h, m = map(int, s.split(":"))
    return h * 60 + m
