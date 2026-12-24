import numpy as np
from .solution import CvrptwState
from .repairopt import is_time_feasible
from .routing import site_groups, sites_contiguous


def neighbors(edge_weight, customer):
    """
    Return the nearest neighbors of the customer, excluding the depot.
    """
    locations = np.argsort(edge_weight[customer])
    return locations[locations != 0]


def clarke_wright_tw(data):
    """Clarke–Wright savings (parallel version) for VRPTW.
    saving(i, j) = d(0,i) + d(0,j) - d(i,j) in km (edge_weight). Merge only when i is the LAST node of one
    route and j is the FIRST node of another (routes are not reversed because of time windows); a merge is
    feasible if capacity, time windows / duration cap (is_time_feasible) and site contiguity (D28) hold.
    A customer still at the start or end of a route can be merged again."""
    dimension = data["dimension"]
    demand = data["demand"]
    capacity = data["capacity"]
    travel_times = data["travel_times"]
    dist = data["edge_weight"]
    site = site_groups(data)

    # 1. Initialize: create independent route for each customer
    routes = [[i] for i in range(1, dimension)]

    # 2. Calculate savings values
    savings = []
    for i in range(1, dimension):
        for j in range(i + 1, dimension):
            # join i (end of route) -> j (start of route): drop i->0 and 0->j, add i->j.
            # Each direction has its own saving (the km matrix is asymmetric).
            savings.append((dist[i][0] + dist[0][j] - dist[i][j], i, j))
            savings.append((dist[j][0] + dist[0][i] - dist[j][i], j, i))

    # Sort by savings values in descending order
    savings.sort(reverse=True)

    # 3. Merge routes based on savings values
    # Record route index for each customer
    customer_route = {i: idx for idx, route in enumerate(routes) for i in route}

    for saving, i, j in savings:
        if saving <= 0:
            break

        # Find routes containing i and j
        route_i = customer_route.get(i)
        route_j = customer_route.get(j)

        # If i and j are already in the same route or a point is not in any route
        if route_i is None or route_j is None or route_i == route_j:
            continue

        # Get two routes
        path_i = routes[route_i]
        path_j = routes[route_j]

        # Check if merged route satisfies capacity constraints
        total_demand = sum(demand[k] for k in path_i + path_j)
        if total_demand > capacity:
            continue

        # i ends its route, j starts its route: join route_i -> route_j
        merged = path_i + path_j if (path_i[-1] == i and path_j[0] == j) else None

        # D28: stops of the same site on one vehicle must be consecutive
        if merged and sites_contiguous(merged, site) and is_time_feasible(merged, data):
            # Update route
            routes[route_i] = merged
            routes[route_j] = []
            # Update customer route indices
            for customer in merged:
                customer_route[customer] = route_i

    # Remove empty routes and return results
    return CvrptwState([r for r in routes if r], travel_times)
