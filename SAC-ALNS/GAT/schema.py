"""
Thứ tự feature của graph (schema routing_graph_v2_sparse).

Đổi thứ tự / số chiều / topology ở đây = schema mới -> phải đổi SCHEMA_ID và pretrain lại GAT.

Graph thưa (docs/gat_suggest.md mục 1, giống DAC-ALNS: k-NN tĩnh + cung route động):
    edge_index [2, E]  hàng 0 = node gửi j, hàng 1 = node nhận i
    edge_attr  [E, EDGE_DIM]  đặc trưng của cạnh j -> i
Tập cạnh = hợp của
    - self-loop mọi node
    - k-NN tĩnh theo km: mỗi node nhận từ k node gần nhất (j -> i, j thuộc kNN(i))
    - depot <-> mọi khách (hai chiều)
    - cùng khách (customer_key, các phần D20) và cùng site (point_id, D28), hai chiều
    - cung thật của route (a -> b) và chiều ngược (b -> a), đổi theo nghiệm
Depot luôn ở index 0 của mỗi graph.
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
    "service_start_rel",     # 7  (B_i - D0) / H_ref        (động)
    "waiting",               # 8  W_i / H_ref                (động)
    "start_slack",           # 9  (l_i - B_i) / H_ref        (động)
    "route_position",        # 10 p_i / (L_r + 1)            (động)
    "route_size_fraction",   # 11 L_r / n                    (động)
    "route_load_fraction",   # 12 tải route / Q              (động)
    "prefix_load_fraction",  # 13 tải cộng dồn tới i / Q     (động)
    "route_duration",        # 14 H_r / H_ref                (động)
    "customer_splits",       # 15 số xe ghé khách của i - 1  (động, đóng góp vào SPLIT)
    "route_overtime",        # 16 max(0, H_r - overtime_after) / H_ref   (động)
    "duration_slack",        # 17 (max_duration - H_r) / H_ref           (động, D23)
    "is_part",               # 18 1 nếu khách của i có nhiều phần (D20)
    "site_shared",           # 19 1 nếu site của i có nhiều mã khách (D28)
]

# Cạnh j -> i, đặc trưng lưu ở edge_attr[e] với edge_index[:, e] = (j, i)
EDGE_FEATURES = [
    "distance_scaled",       # 0  distance[j, i] / L_ref
    "travel_time_scaled",    # 1  travel_time[j, i] / H_ref
    "is_knn",                # 2  1 nếu j thuộc k node gần nhất của i (hoặc cạnh depot)
    "is_route_forward",      # 3  1 nếu j -> i là cung thật trong route
    "is_route_reverse",      # 4  1 nếu i -> j là cung thật trong route
    "is_self_loop",          # 5  1 nếu j == i
    "same_customer",         # 6  1 nếu j, i là hai phần của cùng khách
    "same_site",             # 7  1 nếu j, i cùng site (point_id)
    "same_route",            # 8  1 nếu j, i nằm trên cùng một route (động)
]

NODE_DIM = len(NODE_FEATURES)
EDGE_DIM = len(EDGE_FEATURES)

# Kênh liên tục được phép standardize (kênh boolean giữ nguyên)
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
