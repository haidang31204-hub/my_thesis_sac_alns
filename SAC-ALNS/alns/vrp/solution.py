"""VRPTW solution used by ALNS: routes (without depot), request bank, route limit."""


class CvrptwState:
    """
    routes: list of node lists (without depot); unassigned: request bank / customers just removed.
    Objective and feasibility checks live in alns/vrp/routing.py (objective_parts, validate_complete).
    """

    def __init__(self, routes, edge_weight, unassigned=None, max_routes=None):
        self.routes = routes
        self.unassigned = unassigned if unassigned is not None else []
        self.edge_weight = edge_weight
        # Maximum number of routes repair may use (docs/alns.md D12).
        # None = new routes can be opened freely (building the initial solution).
        # Stage 1 / 2: = vehicle count being tried / N*. Customers that cannot be inserted stay in `unassigned`
        # (request bank in stage 1; in stage 2 such a solution is rejected by validate_complete).
        self.max_routes = max_routes

    def copy(self):
        return CvrptwState(
            [list(r) for r in self.routes], self.edge_weight, self.unassigned.copy(),
            self.max_routes,
        )

    def can_open_route(self):
        return self.max_routes is None or len(self.routes) < self.max_routes
