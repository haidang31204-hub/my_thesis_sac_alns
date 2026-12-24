# Visualize: route maps and figures

Reads the result folders in `results/` (written by `alns.vrp.twostage` and `sacd.evaluate`) and produces interactive
route maps, report charts and the figures of the thesis. Run every module from the `SAC-ALNS` folder; each one lists
its options with `--help`. The maps need folium, which is part of the project environment.

## Files

| File | Role |
|---|---|
| `maps.py` | Interactive route maps (HTML, folium) with road geometry from OSRM |
| `charts.py` | Report charts and tables built on the functions of `plot_results.py` |
| `thesis_*.py` | One script per group of thesis figures (flowchart, chapter 4, box plots, chapter 5) |
| `common.py` | Reading and filtering results, shared by the scripts |
| `osrm.py` | OSRM route geometry with a local cache |
| `thesis/` | Saved copies of the thesis figures |

The output folders `maps/`, `charts/` and `cache/` are generated and ignored by git.

## Selecting results

Maps and charts share the same filters: by day, seed, method (the `method` column of `summary.csv`) and result
folder; `--list` shows what is available. Only valid runs are used. When the same day, method and seed appear in
several folders (reruns, top-up runs), the newest folder wins and a warning is printed.

## Route maps

One HTML file per day, method and seed, plus an index page. A map shows the key numbers of the solution (objective,
vehicles, km, overtime, splits, improvement, iterations), lets the user switch base layers and show or hide
distributor routes, retail routes or single vehicles, and gives details for every visit and route in pop-ups. Visits
that belong together (parts of one customer, customers at one address) are drawn as one marker. Solid lines follow
the road network from OSRM; dashed lines are straight segments where no OSRM route was available. Routes can be
restricted to one type or a few vehicles, with optional direction arrows.

**Base maps.** The default tiles are from Esri. OpenStreetMap tiles are blocked for pages opened from a local file,
so that layer works only when the maps are served over HTTP (for example with Python's built-in `http.server`).

**OSRM.** By default the public OSRM demo server is used (the same server that produced the distance matrix), one
request per route with a pause between requests. Geometry is cached by the coordinate sequence of the route, so a
redraw, or another seed or method with the same route, does not call the server again. After three consecutive
failures the script switches to cache-only mode. `--offline` uses only the cache, `--no_osrm` draws straight lines,
and `--osrm_url` selects another server.

The km shown on the drawn road geometry can differ slightly from the model km, because the model matrix was built
earlier and fills missing cells with haversine distance × 1.35; both values appear in the route pop-up.

## Report charts

`charts.py --name <name>` writes a set of charts into `charts/<name>/`: summary, convergence, operator use, routes,
Gantt chart, stage 1, a summary table, Wilcoxon tests when at least two methods are selected, and a note of the
filters and folders used. `--static_maps` adds straight-line PNG maps. The meaning of each chart is described in the
docstring of `plot_results.py`.

## Thesis figures

The `thesis_*` scripts write into the report's figure folder by default (`--out` changes it). Scripts that reproduce
a table of the thesis use a fixed list of result folders, print the values they compute and refuse to draw when the
values differ from the table; update the lists in the script when the results change.
