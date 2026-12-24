"""
Feature order of the graph (schema routing_graph_v2_sparse).

Changing the order / dimensions / topology here = a new schema -> change SCHEMA_ID and pretrain the GAT again.

Sparse graph (docs/gat_suggest.md section 1, as in DAC-ALNS: static k-NN + dynamic route arcs):
    edge_index [2, E]  row 0 = sender node j, row 1 = receiver node i
    edge_attr  [E, EDGE_DIM]  features of edge j -> i
The edge set is the union of
    - a self-loop on every node
    - static k-NN by km: each node receives from its k nearest nodes (j -> i, j in kNN(i))
    - depot <-> every customer (both directions)
    - same customer (customer_key, parts D20) and same site (point_id, D28), both directions
    - the actual route arcs (a -> b) and their reverse (b -> a), which change with the solution
The depot is always index 0 of each graph.
"""

SCHEMA_ID = "routing_graph_v2_sparse"

NODE_FEATURES = [
    "is_depot",              # 0
    "dx_scaled",             # 1  (x_i - x_depot) / L_ref
    "dy_scaled",             # 2  (y_i - y_depot) / L_ref
    "demand_fraction",       # 3  q_i / Q
    "window_start_rel",      # 4  (e_i - D0) / H_ref
    "window_width",          # 5  (l_i - e_i) / H_ref
    "service_duration",      # 6  s_i / H_ref
    "service_start_rel",     # 7  (B_i - D0) / H_ref        (dynamic)
    "waiting",               # 8  W_i / H_ref                (dynamic)
    "start_slack",           # 9  (l_i - B_i) / H_ref        (dynamic)
    "route_position",        # 10 p_i / (L_r + 1)            (dynamic)
    "route_size_fraction",   # 11 L_r / n                    (dynamic)
    "route_load_fraction",   # 12 route load / Q             (dynamic)
    "prefix_load_fraction",  # 13 cumulative load up to i / Q (dynamic)
    "route_duration",        # 14 H_r / H_ref                (dynamic)
    "customer_splits",       # 15 vehicles visiting i's customer - 1  (dynamic, contributes to SPLIT)
    "route_overtime",        # 16 max(0, H_r - overtime_after) / H_ref   (dynamic)
    "duration_slack",        # 17 (max_duration - H_r) / H_ref           (dynamic, D23)
    "is_part",               # 18 1 if i's customer has several parts (D20)
    "site_shared",           # 19 1 if i's site has several customer ids (D28)
]

# Edge j -> i, features stored in edge_attr[e] with edge_index[:, e] = (j, i)
EDGE_FEATURES = [
    "distance_scaled",       # 0  distance[j, i] / L_ref
    "travel_time_scaled",    # 1  travel_time[j, i] / H_ref
    "is_knn",                # 2  1 if j is among the k nearest nodes of i (or a depot edge)
    "is_route_forward",      # 3  1 if j -> i is an actual arc of the route
    "is_route_reverse",      # 4  1 if i -> j is an actual arc of the route
    "is_self_loop",          # 5  1 if j == i
    "same_customer",         # 6  1 if j and i are two parts of the same customer
    "same_site",             # 7  1 if j and i share a site (point_id)
    "same_route",            # 8  1 if j and i are on the same route (dynamic)
]

NODE_DIM = len(NODE_FEATURES)
EDGE_DIM = len(EDGE_FEATURES)

# Continuous channels that may be standardised (boolean channels are left unchanged)
NODE_CONTINUOUS = list(range(1, 18))
EDGE_CONTINUOUS = [0, 1]

TOPOLOGY = "sparse: self + knn(k, km) + depot<->all + same_customer + same_site + route_arcs(both)"
EDGE_LAYOUT = "edge_index[:, e] = (src j, dst i); edge_attr[e] = edge j -> i"


def schema_dict():
    return {
        "schema_id": SCHEMA_ID,
        "node_features": NODE_FEATURES,
        "edge_features": EDGE_FEATURES,
        "edge_layout": EDGE_LAYOUT,
        "topology": TOPOLOGY,
        "depot_index": 0,
    }
