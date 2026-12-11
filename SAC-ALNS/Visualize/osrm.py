"""
Hình dạng đường đi thật của một tuyến, lấy từ OSRM và lưu cache.

Mỗi tuyến gửi MỘT yêu cầu /route với mọi điểm theo thứ tự (nhà máy → các điểm giao → nhà máy),
overview=full, geometries=geojson. Kết quả (danh sách [lat, lng] và km theo OSRM) lưu trong
Visualize/cache/osrm_routes.json, khóa = chuỗi toạ độ làm tròn 6 chữ số, nên mỗi tuyến chỉ
gọi OSRM một lần; vẽ lại, đổi seed hay phương pháp có cùng tuyến đều đọc từ cache.

Máy chủ mặc định là bản demo công khai https://router.project-osrm.org (cùng máy chủ đã dùng
để dựng ma trận km, Data/Transcational Data/Library/build_osrm_library.py). Bản demo giới hạn
tần suất, nên mặc định nghỉ 1 giây giữa hai lần gọi và thử lại 3 lần. Gọi thất bại (mất mạng,
bị chặn) thì trả None: bản đồ vẽ đường thẳng nét đứt cho tuyến đó, không dừng chương trình.
"""
import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_URL = "https://router.project-osrm.org"
MAX_POINTS = 90          # tuyến dài hơn được chia nhiều đoạn (bản demo giới hạn số điểm mỗi yêu cầu)


class OsrmRouteCache:

    def __init__(self, path, url=DEFAULT_URL, pause=1.0, retries=3, timeout=30, offline=False):
        self.path = path
        self.url = url.rstrip("/")
        self.pause = pause
        self.retries = retries
        self.timeout = timeout
        self.offline = offline
        self.data = {}
        self.n_called = self.n_cached = self.n_failed = 0
        self._fail_streak = 0          # 3 lần lỗi liên tiếp -> coi như mất mạng, chuyển sang offline
        self._last = 0.0
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)

    @staticmethod
    def _key(points):
        return ";".join(f"{lat:.6f},{lng:.6f}" for lat, lng in points)

    def get(self, points):
        """points: [(lat, lng), ...] theo thứ tự đi. Trả {'coords': [[lat, lng], ...], 'km': float}
        hoặc None nếu không lấy được."""
        pts = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]  # bỏ điểm trùng liền kề
        if len(pts) < 2:
            return None
        key = self._key(pts)
        if key in self.data:
            self.n_cached += 1
            return self.data[key]
        if self.offline:
            return None
        coords, km = [], 0.0
        for a in range(0, len(pts) - 1, MAX_POINTS - 1):              # các đoạn nối tiếp nhau
            seg = pts[a:a + MAX_POINTS]
            res = self._call(seg)
            if res is None:
                self.n_failed += 1
                self._fail_streak += 1
                if self._fail_streak >= 3:
                    print("  [OSRM] 3 tuyến liên tiếp không lấy được: chuyển sang chỉ dùng cache "
                          "(các tuyến còn lại vẽ thẳng). Kiểm tra mạng hoặc --osrm_url rồi chạy lại.")
                    self.offline = True
                return None
            self._fail_streak = 0
            coords.extend(res["coords"] if not coords else res["coords"][1:])
            km += res["km"]
        out = {"coords": coords, "km": round(km, 3)}
        self.data[key] = out
        self.n_called += 1
        return out

    def _call(self, pts):
        loc = ";".join(f"{lng:.6f},{lat:.6f}" for lat, lng in pts)    # OSRM nhận lng,lat
        url = (f"{self.url}/route/v1/driving/{loc}"
               "?overview=full&geometries=geojson&steps=false&continue_straight=false")
        for attempt in range(self.retries):
            wait = self.pause - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "SAC-ALNS-thesis-visualize"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    j = json.loads(r.read().decode("utf-8"))
                if j.get("code") != "Ok" or not j.get("routes"):
                    raise ValueError(j.get("code"))
                route = j["routes"][0]
                coords = [[lat, lng] for lng, lat in route["geometry"]["coordinates"]]
                return {"coords": coords, "km": route["distance"] / 1000.0}
            except (urllib.error.URLError, TimeoutError, ValueError, OSError) as e:
                if attempt == self.retries - 1:
                    print(f"  [OSRM] lỗi sau {self.retries} lần thử: {e}")
                    return None
                time.sleep(2.0 * (attempt + 1))
        return None

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f)
        os.replace(tmp, self.path)
