"""
Bản đồ tuyến tương tác (HTML, folium) với đường đi thật theo OSRM.

    # từ thư mục SAC-ALNS
    python -m Visualize.maps --list                                   # xem có những ngày / phương pháp / seed nào
    python -m Visualize.maps --days 21.09.2026 --seeds 0 --methods roulette
    python -m Visualize.maps --days 19.09.2026 23.09.2026 --seeds 0 1 --methods roulette random
    python -m Visualize.maps --run_dir results/<đợt DSAC> --seeds 0  # chỉ một thư mục kết quả
    python -m Visualize.maps --days 23.09.2026 --seeds 0 --route_type retail   # chỉ tuyến bán lẻ
    python -m Visualize.maps --no_osrm ...                            # không gọi OSRM, vẽ đường thẳng

Mỗi (ngày, phương pháp, seed) ra một file:
    Visualize/maps/<ngày>/<phương pháp>_seed<k>.html
và Visualize/maps/index.html liệt kê mọi bản đồ đã vẽ. Mở bằng trình duyệt (cần Internet để
tải nền bản đồ). Nền mặc định là Esri; nền OpenStreetMap chỉ hiện khi mở qua http:
    python -m http.server 8000 --directory Visualize/maps   rồi mở http://localhost:8000

Trong bản đồ:
    - mỗi tuyến là một lớp, bật / tắt trong bảng lớp bên phải; nhóm "Tuyến NPP" / "Tuyến bán lẻ"
      để bật tắt cả loại; màu khác nhau cho từng xe;
    - đường liền = đường đi thật theo OSRM; nét đứt = không lấy được OSRM, vẽ thẳng;
    - chấm tròn = một lần ghé (các phần liền kề của cùng khách / cùng địa chỉ gộp làm một, D20 / D28):
      chấm lớn viền đen = NPP / công ty, chấm nhỏ = bán lẻ; bấm vào để xem khách, giờ đến, chờ,
      phục vụ, m³, cửa sổ giờ;
    - bấm vào tuyến để xem km (mô hình và OSRM), giờ đi / về, thời lượng, overtime, tải;
    - ô tóm tắt góc trái: F, số xe, km, overtime, số lần tách của lần chạy.
"""
import argparse
import html
import os
import sys

import folium
from folium import plugins
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Visualize.common import (VIS, METHOD_LABEL, add_selection_args, fmt_min, load,
                              print_available)
from Visualize.osrm import DEFAULT_URL, OsrmRouteCache

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2",
           "#17becf", "#bcbd22", "#7f7f7f", "#393b79", "#ad494a", "#637939", "#e6550d",
           "#7b4173", "#3182bd", "#31a354", "#756bb1", "#843c39", "#de9ed6", "#6baed6",
           "#fd8d3c", "#74c476", "#9e9ac8", "#e7969c", "#a55194", "#5254a3", "#8ca252",
           "#bd9e39", "#d6616b"]
TYPE_LABEL = {"npp": "NPP", "retail": "bán lẻ", "mixed": "lẫn"}


def visits_of(stops):
    """Gộp các dòng liền kề cùng point_id (phần của khách D20 / nhiều mã cùng địa chỉ D28)
    thành một lần ghé."""
    out = []
    for _, s in stops.sort_values("seq").iterrows():
        if out and out[-1]["point_id"] == s.point_id:
            v = out[-1]
            v["qty"] += s.qty_m3
            v["parts"] += 1
            v["service"] += s.service
            v["customers"].add(str(s.customer_key))
            v["end"] = s.start + s.service
            continue
        out.append({"point_id": s.point_id, "lat": s.lat, "lng": s.lng, "retail": bool(s.is_retail),
                    "qty": s.qty_m3, "parts": 1, "arrival": s.arrival, "start": s.start,
                    "wait": s.waiting, "service": s.service, "end": s.start + s.service,
                    "tw": (s.tw_open, s.tw_close), "customers": {str(s.customer_key)}})
    return out


def table(rows):
    cells = "".join(f"<tr><td style='padding-right:8px;color:#555'>{html.escape(str(k))}</td>"
                    f"<td><b>{html.escape(str(v))}</b></td></tr>" for k, v in rows)
    return f"<table style='font-size:12px'>{cells}</table>"


def summary_box(srow, n_routes_drawn, osrm_stats):
    m = srow.method
    rows = [("Ngày", f"{srow.day} ({srow.get('weekday', '')})"),
            ("Phương pháp", METHOD_LABEL.get(m, m)), ("Seed", srow.seed),
            ("F", f"{srow.F:,.2f}"), ("Số xe (cận dưới)", f"{srow.N} ({srow.get('lb', '-')})"),
            ("km", f"{srow.km:,.1f}"), ("Overtime (phút)", f"{srow.overtime:,.0f}"),
            ("Số lần tách", srow.get("splits", "-")),
            ("% cải thiện so GĐ1", f"{srow.get('improvement_pct', float('nan')):.1f}"),
            ("Vòng GĐ2", f"{int(srow.get('iters_stage2', 0)):,} ({srow.get('stop_reason_stage2', '')})"),
            ("Thư mục", srow.run_dir), ("Tuyến đang vẽ", n_routes_drawn),
            ("Đường OSRM", osrm_stats)]
    return (f"<div style='position:fixed;top:10px;left:55px;z-index:9999;background:white;"
            f"padding:8px 10px;border:1px solid #999;border-radius:4px;box-shadow:0 1px 4px #0003'>"
            f"<div style='font-weight:bold;margin-bottom:4px'>Kết quả tuyến</div>{table(rows)}"
            f"<div style='font-size:11px;margin-top:6px;color:#444'>"
            f"● lớn viền đen = NPP / công ty &nbsp; ● nhỏ = bán lẻ<br>"
            f"đường liền = OSRM, nét đứt = đường thẳng (không lấy được OSRM)</div></div>")


def draw_map(srow, R, P, osrm, args):
    routes = R.sort_values("route_id")
    if args.route_type != "all":
        routes = routes[routes.type == args.route_type]
    if args.routes:
        routes = routes[routes.route_id.isin(args.routes)]
    depot = (float(R.depot_lat.dropna().iloc[0]), float(R.depot_lng.dropna().iloc[0]))
    fmap = folium.Map(location=depot, zoom_start=11, tiles=None, control_scale=True)
    # Nền mặc định là Esri: máy chủ ảnh của OpenStreetMap chặn (403 "Access blocked") trang mở trực
    # tiếp từ file (file://, không có Referer). OSM vẫn để làm lựa chọn, dùng được khi mở bản đồ qua
    # http (python -m http.server, xem Visualize/README.md).
    esri = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
    folium.TileLayer(esri.format("World_Street_Map"), name="Đường phố (Esri)",
                     attr="Tiles © Esri — Esri, HERE, Garmin, USGS, © OpenStreetMap contributors",
                     max_zoom=19, show=True).add_to(fmap)
    folium.TileLayer(esri.format("Canvas/World_Light_Gray_Base"), name="Nền xám nhạt (Esri)",
                     attr="Tiles © Esri — Esri, HERE, Garmin, © OpenStreetMap contributors",
                     max_zoom=16, show=False).add_to(fmap)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap (chỉ khi mở qua http)", show=False).add_to(fmap)
    plugins.Fullscreen().add_to(fmap)

    folium.Marker(depot, tooltip="Nhà máy (depot)",
                  icon=folium.Icon(color="black", icon="industry", prefix="fa")).add_to(fmap)

    parent = {t: folium.FeatureGroup(name=f"Tuyến {TYPE_LABEL.get(t, t)}", show=True).add_to(fmap)
              for t in sorted(set(routes.type))}
    n_osrm = n_line = 0
    for i, (_, r) in enumerate(routes.iterrows()):
        col = PALETTE[int(r.route_id) % len(PALETTE)]
        vis = visits_of(P[P.route_id == r.route_id])
        pts = [depot] + [(v["lat"], v["lng"]) for v in vis] + [depot]
        geo = None if args.no_osrm else osrm.get(pts)
        label = (f"Xe {int(r.route_id)} · {TYPE_LABEL.get(r.type, r.type)} · {len(vis)} lần ghé · "
                 f"{r.km:.1f} km")
        grp = plugins.FeatureGroupSubGroup(parent[r.type], name=label, show=True)
        fmap.add_child(grp)
        info = table([("Xe", int(r.route_id)), ("Loại", TYPE_LABEL.get(r.type, r.type)),
                      ("Lần ghé / khách", f"{int(r.n_visits)} / {int(r.n_customers)}"),
                      ("Tải", f"{r.load_m3:.2f} m³ ({r.load_pct:.0f}%)"),
                      ("km (mô hình)", f"{r.km:.1f}"),
                      ("km (OSRM hình vẽ)", f"{geo['km']:.1f}" if geo else "-"),
                      ("Rời nhà máy", fmt_min(r.departure)), ("Về nhà máy", fmt_min(r["return"])),
                      ("Thời lượng", f"{r.duration:.0f} phút"), ("Overtime", f"{r.overtime:.0f} phút"),
                      ("Chạy / chờ / phục vụ", f"{r.drive:.0f} / {r.wait:.0f} / {r.service:.0f} phút"),
                      ("Khách bị tách", int(r.split_customers))])
        if geo:
            n_osrm += 1
            line = folium.PolyLine(geo["coords"], color=col, weight=4, opacity=0.85)
        else:
            n_line += 1
            line = folium.PolyLine(pts, color=col, weight=3, opacity=0.85, dash_array="6 6")
        line.add_child(folium.Popup(info, max_width=360))
        line.add_child(folium.Tooltip(label))
        line.add_to(grp)
        if args.arrows:
            plugins.PolyLineTextPath(line, "      ►      ", repeat=True, offset=5,
                                     attributes={"fill": col, "font-size": "12"}).add_to(grp)
        for k, v in enumerate(vis, 1):
            vinfo = table([("Xe / thứ tự", f"{int(r.route_id)} / {k}"),
                           ("Khách", ", ".join(sorted(v["customers"]))),
                           ("Loại", "bán lẻ" if v["retail"] else "NPP / công ty"),
                           ("m³", f"{v['qty']:.3f}" + (f" ({v['parts']} phần)" if v["parts"] > 1 else "")),
                           ("Đến", fmt_min(v["arrival"])), ("Bắt đầu phục vụ", fmt_min(v["start"])),
                           ("Chờ", f"{v['wait']:.0f} phút"), ("Phục vụ", f"{v['service']:.0f} phút"),
                           ("Xong", fmt_min(v["end"])),
                           ("Cửa sổ giờ", f"{fmt_min(v['tw'][0])} – {fmt_min(v['tw'][1])}")])
            folium.CircleMarker(
                (v["lat"], v["lng"]), radius=4 if v["retail"] else 7, color="black" if not v["retail"] else col,
                weight=2 if not v["retail"] else 1, fill=True, fill_color=col, fill_opacity=0.9,
                tooltip=f"Xe {int(r.route_id)} · điểm {k} · đến {fmt_min(v['arrival'])}",
                popup=folium.Popup(vinfo, max_width=380)).add_to(grp)
    folium.LayerControl(collapsed=False).add_to(fmap)
    osrm_stats = "tắt (--no_osrm)" if args.no_osrm else f"{n_osrm} tuyến OSRM, {n_line} tuyến vẽ thẳng"
    fmap.get_root().html.add_child(folium.Element(summary_box(srow, len(routes), osrm_stats)))
    fmap.get_root().header.add_child(folium.Element(
        f"<title>{srow.day} · {METHOD_LABEL.get(srow.method, srow.method)} · seed {srow.seed}</title>"))
    return fmap, n_osrm, n_line


def write_index(root):
    items = []
    for day in sorted(os.listdir(root)):
        d = os.path.join(root, day)
        if not os.path.isdir(d):
            continue
        files = sorted(f for f in os.listdir(d) if f.endswith(".html"))
        links = "".join(f"<li><a href='{day}/{f}'>{html.escape(f[:-5])}</a></li>" for f in files)
        items.append(f"<h3>{html.escape(day)}</h3><ul>{links}</ul>")
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Bản đồ tuyến</title></head>"
            "<body style='font-family:sans-serif'><h2>Bản đồ tuyến (Visualize/maps)</h2>"
            + "".join(items) + "</body></html>")
    with open(os.path.join(root, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)


def main():
    ap = add_selection_args(argparse.ArgumentParser(description=__doc__,
                                                    formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--out", default=os.path.join(VIS, "maps"), help="mặc định Visualize/maps")
    ap.add_argument("--route_type", choices=["all", "npp", "retail"], default="all",
                    help="chỉ vẽ tuyến NPP hoặc tuyến bán lẻ (ngày lớn dễ nhìn hơn)")
    ap.add_argument("--routes", nargs="*", type=int, default=None, help="chỉ vẽ các xe này, vd 0 3 7")
    ap.add_argument("--arrows", action="store_true", help="thêm mũi tên chiều đi trên tuyến")
    ap.add_argument("--no_osrm", action="store_true", help="không gọi OSRM, vẽ đường thẳng")
    ap.add_argument("--osrm_url", default=DEFAULT_URL, help="máy chủ OSRM (mặc định bản demo công khai)")
    ap.add_argument("--osrm_cache", default=os.path.join(VIS, "cache", "osrm_routes.json"))
    ap.add_argument("--offline", action="store_true",
                    help="chỉ dùng cache OSRM đã có, không gọi mạng (tuyến chưa có trong cache vẽ thẳng)")
    args = ap.parse_args()

    S, R, P, _ = load(args, need=("summary", "routes", "stops"))
    if args.list or S.empty:
        print_available(S)
        return
    if P is None or P.empty:
        raise SystemExit("Các thư mục đã chọn không có stops.csv")
    osrm = OsrmRouteCache(args.osrm_cache, url=args.osrm_url, offline=args.offline)
    print(f"Vẽ {len(S)} bản đồ vào {args.out}")
    try:
        for _, srow in S.iterrows():
            key = (srow.instance, srow.method, srow.seed, srow.run_dir)
            sel = lambda T: T[(T.instance == key[0]) & (T.method == key[1]) & (T.seed == key[2])
                              & (T.run_dir == key[3])]
            r, p = sel(R), sel(P)
            if r.empty or p.empty:
                print(f"  bỏ {srow.day} {srow.method} seed {srow.seed}: thiếu routes / stops")
                continue
            fmap, n_osrm, n_line = draw_map(srow, r, p, osrm, args)
            d = os.path.join(args.out, str(srow.day))
            os.makedirs(d, exist_ok=True)
            suffix = "" if args.route_type == "all" else f"_{args.route_type}"
            path = os.path.join(d, f"{srow.method}_seed{srow.seed}{suffix}.html")
            fmap.save(path)
            osrm.save()                    # lưu cache sau mỗi bản đồ (dừng giữa chừng không mất)
            print(f"  {srow.day} {srow.method} seed {srow.seed}: {len(r)} tuyến "
                  f"({n_osrm} OSRM, {n_line} thẳng) -> {os.path.relpath(path)}")
    finally:
        osrm.save()
        write_index(args.out)
    print(f"OSRM: gọi mới {osrm.n_called}, lấy từ cache {osrm.n_cached}, lỗi {osrm.n_failed}. "
          f"Mở {os.path.join(args.out, 'index.html')}")


if __name__ == "__main__":
    main()
