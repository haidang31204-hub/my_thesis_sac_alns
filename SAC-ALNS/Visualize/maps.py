"""
Interactive route maps (HTML, folium) with real road geometry from OSRM.

    # from the SAC-ALNS folder
    python -m Visualize.maps --list                                   # list the available days / methods / seeds
    python -m Visualize.maps --days 21.09.2026 --seeds 0 --methods roulette
    python -m Visualize.maps --days 19.09.2026 23.09.2026 --seeds 0 1 --methods roulette random
    python -m Visualize.maps --run_dir results/<DSAC run> --seeds 0  # a single result folder
    python -m Visualize.maps --days 23.09.2026 --seeds 0 --route_type retail   # retail routes only
    python -m Visualize.maps --no_osrm ...                            # no OSRM calls, straight lines

One file per (day, method, seed):
    Visualize/maps/<day>/<method>_seed<k>.html
plus Visualize/maps/index.html listing every map. Open in a browser (Internet is needed for the
base map tiles). The default base map is Esri; the OpenStreetMap base map only loads over http:
    python -m http.server 8000 --directory Visualize/maps   then open http://localhost:8000

On the map:
    - each route is a layer that can be toggled in the layer panel on the right; the groups "NPP routes" / "retail routes"
      toggle a whole type; each vehicle has its own colour;
    - solid line = real road from OSRM; dashed = OSRM unavailable, straight line;
    - circle = one visit (consecutive parts of the same customer / address merged into one, D20 / D28):
      large with black outline = NPP / company, small = retail; click to see customer, arrival, waiting,
      service, m³, time window;
    - click a route to see km (model and OSRM), departure / return, duration, overtime, load;
    - summary box at the top left: F, vehicles, km, overtime and splits of the run.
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
TYPE_LABEL = {"npp": "NPP", "retail": "retail", "mixed": "mixed"}


def visits_of(stops):
    """Merge consecutive rows with the same point_id (customer parts D20 / several ids at one address D28)
    into one visit."""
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
    rows = [("Day", f"{srow.day} ({srow.get('weekday', '')})"),
            ("Method", METHOD_LABEL.get(m, m)), ("Seed", srow.seed),
            ("F", f"{srow.F:,.2f}"), ("Vehicles (lower bound)", f"{srow.N} ({srow.get('lb', '-')})"),
            ("km", f"{srow.km:,.1f}"), ("Overtime (min)", f"{srow.overtime:,.0f}"),
            ("Splits", srow.get("splits", "-")),
            ("% improvement over stage 1", f"{srow.get('improvement_pct', float('nan')):.1f}"),
            ("Stage-2 iterations", f"{int(srow.get('iters_stage2', 0)):,} ({srow.get('stop_reason_stage2', '')})"),
            ("Folder", srow.run_dir), ("Routes drawn", n_routes_drawn),
            ("OSRM geometry", osrm_stats)]
    return (f"<div style='position:fixed;top:10px;left:55px;z-index:9999;background:white;"
            f"padding:8px 10px;border:1px solid #999;border-radius:4px;box-shadow:0 1px 4px #0003'>"
            f"<div style='font-weight:bold;margin-bottom:4px'>Route results</div>{table(rows)}"
            f"<div style='font-size:11px;margin-top:6px;color:#444'>"
            f"● large, black outline = NPP / company &nbsp; ● small = retail<br>"
            f"solid = OSRM, dashed = straight line (OSRM unavailable)</div></div>")


def draw_map(srow, R, P, osrm, args):
    routes = R.sort_values("route_id")
    if args.route_type != "all":
        routes = routes[routes.type == args.route_type]
    if args.routes:
        routes = routes[routes.route_id.isin(args.routes)]
    depot = (float(R.depot_lat.dropna().iloc[0]), float(R.depot_lng.dropna().iloc[0]))
    fmap = folium.Map(location=depot, zoom_start=11, tiles=None, control_scale=True)
    # The default base map is Esri: the OpenStreetMap tile server blocks (403 "Access blocked") pages opened directly
    # from a file (file://, no Referer). OSM is kept as an option and works when the map is opened over
    # http (python -m http.server, xem Visualize/README.md).
    esri = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
    folium.TileLayer(esri.format("World_Street_Map"), name="Streets (Esri)",
                     attr="Tiles © Esri — Esri, HERE, Garmin, USGS, © OpenStreetMap contributors",
                     max_zoom=19, show=True).add_to(fmap)
    folium.TileLayer(esri.format("Canvas/World_Light_Gray_Base"), name="Light gray (Esri)",
                     attr="Tiles © Esri — Esri, HERE, Garmin, © OpenStreetMap contributors",
                     max_zoom=16, show=False).add_to(fmap)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap (http only)", show=False).add_to(fmap)
    plugins.Fullscreen().add_to(fmap)

    folium.Marker(depot, tooltip="Depot",
                  icon=folium.Icon(color="black", icon="industry", prefix="fa")).add_to(fmap)

    parent = {t: folium.FeatureGroup(name=f"{TYPE_LABEL.get(t, t)} routes", show=True).add_to(fmap)
              for t in sorted(set(routes.type))}
    n_osrm = n_line = 0
    for i, (_, r) in enumerate(routes.iterrows()):
        col = PALETTE[int(r.route_id) % len(PALETTE)]
        vis = visits_of(P[P.route_id == r.route_id])
        pts = [depot] + [(v["lat"], v["lng"]) for v in vis] + [depot]
        geo = None if args.no_osrm else osrm.get(pts)
        label = (f"Vehicle {int(r.route_id)} · {TYPE_LABEL.get(r.type, r.type)} · {len(vis)} visits · "
                 f"{r.km:.1f} km")
        grp = plugins.FeatureGroupSubGroup(parent[r.type], name=label, show=True)
        fmap.add_child(grp)
        info = table([("Vehicle", int(r.route_id)), ("Type", TYPE_LABEL.get(r.type, r.type)),
                      ("Visits / customers", f"{int(r.n_visits)} / {int(r.n_customers)}"),
                      ("Load", f"{r.load_m3:.2f} m³ ({r.load_pct:.0f}%)"),
                      ("km (model)", f"{r.km:.1f}"),
                      ("km (OSRM drawn)", f"{geo['km']:.1f}" if geo else "-"),
                      ("Leaves depot", fmt_min(r.departure)), ("Returns to depot", fmt_min(r["return"])),
                      ("Duration", f"{r.duration:.0f} min"), ("Overtime", f"{r.overtime:.0f} min"),
                      ("Drive / wait / service", f"{r.drive:.0f} / {r.wait:.0f} / {r.service:.0f} min"),
                      ("Split customers", int(r.split_customers))])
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
            vinfo = table([("Vehicle / position", f"{int(r.route_id)} / {k}"),
                           ("Customer", ", ".join(sorted(v["customers"]))),
                           ("Type", "retail" if v["retail"] else "NPP / company"),
                           ("m³", f"{v['qty']:.3f}" + (f" ({v['parts']} parts)" if v["parts"] > 1 else "")),
                           ("Arrival", fmt_min(v["arrival"])), ("Service start", fmt_min(v["start"])),
                           ("Wait", f"{v['wait']:.0f} min"), ("Service", f"{v['service']:.0f} min"),
                           ("Xong", fmt_min(v["end"])),
                           ("Time window", f"{fmt_min(v['tw'][0])} – {fmt_min(v['tw'][1])}")])
            folium.CircleMarker(
                (v["lat"], v["lng"]), radius=4 if v["retail"] else 7, color="black" if not v["retail"] else col,
                weight=2 if not v["retail"] else 1, fill=True, fill_color=col, fill_opacity=0.9,
                tooltip=f"Vehicle {int(r.route_id)} · stop {k} · arrival {fmt_min(v['arrival'])}",
                popup=folium.Popup(vinfo, max_width=380)).add_to(grp)
    folium.LayerControl(collapsed=False).add_to(fmap)
    osrm_stats = "off (--no_osrm)" if args.no_osrm else f"{n_osrm} OSRM routes, {n_line} straight-line routes"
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
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Route maps</title></head>"
            "<body style='font-family:sans-serif'><h2>Route maps (Visualize/maps)</h2>"
            + "".join(items) + "</body></html>")
    with open(os.path.join(root, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)


def main():
    ap = add_selection_args(argparse.ArgumentParser(description=__doc__,
                                                    formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--out", default=os.path.join(VIS, "maps"), help="default Visualize/maps")
    ap.add_argument("--route_type", choices=["all", "npp", "retail"], default="all",
                    help="only draw NPP or retail routes (easier to read on large days)")
    ap.add_argument("--routes", nargs="*", type=int, default=None, help="only draw these vehicles, e.g. 0 3 7")
    ap.add_argument("--arrows", action="store_true", help="add direction arrows on the routes")
    ap.add_argument("--no_osrm", action="store_true", help="no OSRM calls, draw straight lines")
    ap.add_argument("--osrm_url", default=DEFAULT_URL, help="OSRM server (default: the public demo)")
    ap.add_argument("--osrm_cache", default=os.path.join(VIS, "cache", "osrm_routes.json"))
    ap.add_argument("--offline", action="store_true",
                    help="only use the existing OSRM cache, no network calls (routes not in the cache are drawn straight)")
    args = ap.parse_args()

    S, R, P, _ = load(args, need=("summary", "routes", "stops"))
    if args.list or S.empty:
        print_available(S)
        return
    if P is None or P.empty:
        raise SystemExit("The selected folders have no stops.csv")
    osrm = OsrmRouteCache(args.osrm_cache, url=args.osrm_url, offline=args.offline)
    print(f"Drawing {len(S)} maps to {args.out}")
    try:
        for _, srow in S.iterrows():
            key = (srow.instance, srow.method, srow.seed, srow.run_dir)
            sel = lambda T: T[(T.instance == key[0]) & (T.method == key[1]) & (T.seed == key[2])
                              & (T.run_dir == key[3])]
            r, p = sel(R), sel(P)
            if r.empty or p.empty:
                print(f"  skipping {srow.day} {srow.method} seed {srow.seed}: routes / stops missing")
                continue
            fmap, n_osrm, n_line = draw_map(srow, r, p, osrm, args)
            d = os.path.join(args.out, str(srow.day))
            os.makedirs(d, exist_ok=True)
            suffix = "" if args.route_type == "all" else f"_{args.route_type}"
            path = os.path.join(d, f"{srow.method}_seed{srow.seed}{suffix}.html")
            fmap.save(path)
            osrm.save()                    # save the OSRM cache after each map (nothing lost if interrupted)
            print(f"  {srow.day} {srow.method} seed {srow.seed}: {len(r)} routes "
                  f"({n_osrm} OSRM, {n_line} straight) -> {os.path.relpath(path)}")
    finally:
        osrm.save()
        write_index(args.out)
    print(f"OSRM: {osrm.n_called} new calls, {osrm.n_cached} from cache, {osrm.n_failed} failed. "
          f"Open {os.path.join(args.out, 'index.html')}")


if __name__ == "__main__":
    main()
