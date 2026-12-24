"""
Real road geometry of a route, fetched from OSRM and cached.

Each route sends ONE /route request with all points in order (depot → delivery points → depot),
overview=full, geometries=geojson. The result (list of [lat, lng] and OSRM km) is stored in
Visualize/cache/osrm_routes.json, keyed by the coordinate string rounded to 6 digits, so each route
calls OSRM only once; replotting, or another seed or method with the same route, reads from the cache.

The default server is the public demo https://router.project-osrm.org (the same server used
to build the km matrix, Data/Transcational Data/Library/build_osrm_library.py). The demo is rate-limited,
so by default there is a 1-second pause between calls and 3 retries. A failed call (no network,
blocked) returns None: the map draws a dashed straight line for that route and the program continues.
"""
import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_URL = "https://router.project-osrm.org"
MAX_POINTS = 90          # longer routes are split into several segments (the demo limits points per request)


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
        self._fail_streak = 0          # 3 failures in a row -> assume offline, switch to cache only
        self._last = 0.0
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)

    @staticmethod
    def _key(points):
        return ";".join(f"{lat:.6f},{lng:.6f}" for lat, lng in points)

    def get(self, points):
        """points: [(lat, lng), ...] in driving order. Return {'coords': [[lat, lng], ...], 'km': float}
        or None if unavailable."""
        pts = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]  # drop consecutive duplicates
        if len(pts) < 2:
            return None
        key = self._key(pts)
        if key in self.data:
            self.n_cached += 1
            return self.data[key]
        if self.offline:
            return None
        coords, km = [], 0.0
        for a in range(0, len(pts) - 1, MAX_POINTS - 1):              # consecutive segments
            seg = pts[a:a + MAX_POINTS]
            res = self._call(seg)
            if res is None:
                self.n_failed += 1
                self._fail_streak += 1
                if self._fail_streak >= 3:
                    print("  [OSRM] 3 routes in a row failed: switching to cache only "
                          "(remaining routes drawn as straight lines). Check the network or --osrm_url and rerun.")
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
        loc = ";".join(f"{lng:.6f},{lat:.6f}" for lat, lng in pts)    # OSRM expects lng,lat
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
                    print(f"  [OSRM] failed after {self.retries} attempts: {e}")
                    return None
                time.sleep(2.0 * (attempt + 1))
        return None

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f)
        os.replace(tmp, self.path)
