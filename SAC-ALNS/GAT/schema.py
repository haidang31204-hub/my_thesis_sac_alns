"""
Thứ tự feature của graph (schema routing_graph_v1_proposed).

Đổi thứ tự / số chiều ở đây = schema mới -> phải đổi SCHEMA_ID và train lại GAT.
"""

SCHEMA_ID = "routing_graph_v1_proposed"

NODE_FEATURES = [
    "is_depot",              # 0
    "dx_scaled",             # 1  (x_i - x_depot) / L_ref
    "dy_scaled",             # 2  (y_i - y_depot) / L_ref
    "demand_fraction",       # 3  q_i / Q
    "window_start_rel",      # 4  (e_i - D0) / H_ref
    "window_width",          # 5  (l_i - e_i) / H_ref
    "service_duration",      # 6  s_i / H_ref
    "service_start_rel",     # 7  (B_i - D0) / H_ref        (động)
    "waiting",               # 8  W_i / H_ref                (động)
    "start_slack",           # 9  (l_i - B_i) / H_ref        (động)
    "route_position",        # 10 p_i / (L_r + 1)            (động)
    "route_size_fraction",   # 11 L_r / n                    (động)
    "route_load_fraction",   # 12 tải route / Q              (động)
    "prefix_load_fraction",  # 13 tải cộng dồn tới i / Q     (động)
    "route_duration",        # 14 H_r / H_ref                (động)
]

# Cạnh j -> i được lưu tại edge_attr[i, j, :]  (hàng = node nhận, cột = node gửi)
EDGE_FEATURES = [
    "distance_scaled",       # 0  distance[j, i] / L_ref
    "travel_time_scaled",    # 1  travel_time[j, i] / H_ref
    "is_static_neighbor",    # 2  1 nếu j != i (complete graph)
    "is_route_forward",      # 3  1 nếu j -> i là cung thật trong route
    "is_route_reverse",      # 4  1 nếu i -> j là cung thật trong route
    "is_self_loop",          # 5  1 nếu j == i
]

NODE_DIM = len(NODE_FEATURES)
EDGE_DIM = len(EDGE_FEATURES)

# Kênh liên tục được phép standardize (kênh boolean giữ nguyên)
NODE_CONTINUOUS = list(range(1, NODE_DIM))
EDGE_CONTINUOUS = [0, 1]


def schema_dict():
    return {
        "schema_id": SCHEMA_ID,
        "node_features": NODE_FEATURES,
        "edge_features": EDGE_FEATURES,
        "edge_layout": "edge_attr[i, j] = edge j -> i",
        "topology": "complete_directed_with_explicit_self_loops",
        "depot_index": 0,
    }
