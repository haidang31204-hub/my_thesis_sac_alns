"""
GraphBuilder: dựng graph từ (instance, nghiệm hoàn chỉnh).

Output là dict numpy (chưa chuẩn hóa thống kê):
    x          [N, 15]     node features, depot ở index 0
    edge_attr  [N, N, 6]   edge_attr[i, j] = cạnh j -> i
    n_nodes    N = n + 1
Không bao giờ dựng graph từ nghiệm partial (đã bị destroy).
"""
import numpy as np

from alns.vrp.routing import evaluate_schedule
from .schema import NODE_DIM, EDGE_DIM


class GraphBuilder:

    def __init__(self, L_ref=1.0, H_ref=None):
        self.L_ref = float(L_ref)
        self.H_ref = H_ref
        self._static_cache = {}

    def _h_ref(self, data):
        if self.H_ref is not None:
            return float(self.H_ref)
        tw = data["time_windows"]
        return max(float(tw[0][1] - tw[0][0]), 1e-6)

    def _static_parts(self, data):
        """Phần không phụ thuộc nghiệm: tính 1 lần cho mỗi instance."""
        key = id(data)
        if key in self._static_cache:
            return self._static_cache[key][1:]

        N = data["dimension"]
        H = self._h_ref(data)
        D0 = float(data["time_windows"][0][0])
        tw = np.asarray(data["time_windows"], dtype=np.float64)
        coord = np.asarray(data["node_coord"], dtype=np.float64)

        x = np.zeros((N, NODE_DIM), dtype=np.float32)
        x[0, 0] = 1.0                                         # is_depot
        x[1:, 1] = (coord[1:, 0] - coord[0, 0]) / self.L_ref
        x[1:, 2] = (coord[1:, 1] - coord[0, 1]) / self.L_ref
        x[1:, 3] = np.asarray(data["demand"])[1:] / data["capacity"]
        x[1:, 4] = (tw[1:, 0] - D0) / H
        x[1:, 5] = (tw[1:, 1] - tw[1:, 0]) / H
        x[1:, 6] = np.asarray(data["service_times"])[1:] / H

        e = np.zeros((N, N, EDGE_DIM), dtype=np.float32)
        # e[i, j] = cạnh j -> i  =>  dùng ma trận chuyển vị
        e[:, :, 0] = np.asarray(data["edge_weight"]).T / self.L_ref
        e[:, :, 1] = np.asarray(data["travel_times"]).T / H
        eye = np.eye(N, dtype=bool)
        e[:, :, 2] = (~eye).astype(np.float32)
        e[eye, 0] = 0.0
        e[eye, 1] = 0.0
        e[:, :, 5] = eye.astype(np.float32)

        # giữ tham chiếu tới data để id(data) không bị tái sử dụng
        self._static_cache[key] = (data, x, e, H, D0)
        return x, e, H, D0

    def build(self, data, routes, schedule=None):
        assert data.get("depot", 0) == 0, "Schema v1 requires depot index 0"
        x_static, e_static, H, D0 = self._static_parts(data)
        x = x_static.copy()
        e = e_static.copy()

        if schedule is None:
            schedule = evaluate_schedule(data, routes)

        n = data["dimension"] - 1
        Q = data["capacity"]
        tw = data["time_windows"]

        for info in schedule:
            route = info["route"]
            L = len(route)
            for pos, stop in enumerate(info["stops"], start=1):
                i = stop["node"]
                x[i, 7] = (stop["start"] - D0) / H
                x[i, 8] = stop["waiting"] / H
                x[i, 9] = (tw[i][1] - stop["start"]) / H
                x[i, 10] = pos / (L + 1)
                x[i, 11] = L / n
                x[i, 12] = info["load"] / Q
                x[i, 13] = stop["prefix_load"] / Q
                x[i, 14] = info["duration"] / H

            # cung thật của route: 0 -> c1 -> ... -> cL -> 0
            tour = [0] + list(route) + [0]
            for a, b in zip(tour[:-1], tour[1:]):
                e[b, a, 3] = 1.0          # a -> b là forward, lưu tại [dst=b, src=a]
                e[a, b, 4] = 1.0          # trên cạnh b -> a: cờ reverse

        return {"x": x, "edge_attr": e, "n_nodes": data["dimension"]}
