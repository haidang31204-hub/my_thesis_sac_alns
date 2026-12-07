"""Nghiệm VRPTW dùng cho ALNS: routes (không chứa depot), request bank, số route tối đa."""


class CvrptwState:
    """
    routes: list các list node (không chứa depot); unassigned: request bank / khách vừa bị xóa.
    Hàm mục tiêu và kiểm tra hợp lệ nằm ở alns/vrp/routing.py (objective_parts, validate_complete).
    """

    def __init__(self, routes, edge_weight, unassigned=None, max_routes=None):
        self.routes = routes
        self.unassigned = unassigned if unassigned is not None else []
        self.edge_weight = edge_weight
        # Số route tối đa repair được phép có (docs/alns.md D12).
        # None = mở route mới tự do (dựng nghiệm ban đầu).
        # Giai đoạn 1 / 2: = số xe đang thử / N*. Khách không chèn được thì ở lại `unassigned`
        # (request bank ở giai đoạn 1; ở giai đoạn 2 nghiệm đó bị validate_complete loại).
        self.max_routes = max_routes

    def copy(self):
        return CvrptwState(
            [list(r) for r in self.routes], self.edge_weight, self.unassigned.copy(),
            self.max_routes,
        )

    def can_open_route(self):
        return self.max_routes is None or len(self.routes) < self.max_routes
