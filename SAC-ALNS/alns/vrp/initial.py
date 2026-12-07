import numpy as np
from .solution import CvrptwState
from .repairopt import is_time_feasible


def neighbors(edge_weight, customer):
    """
    Return the nearest neighbors of the customer, excluding the depot.
    """
    locations = np.argsort(edge_weight[customer])
    return locations[locations != 0]


def clarke_wright_tw(data):
    """
    VRPTW implementation of Clarke-Wright savings algorithm
    """
    dimension = data["dimension"]
    demand = data["demand"]
    capacity = data["capacity"]
    travel_times = data["travel_times"]

    # 1. Initialize: create independent route for each customer
    routes = [[i] for i in range(1, dimension)]

    # 2. Calculate savings values
    savings = []
    for i in range(1, dimension):
        for j in range(i + 1, dimension):
            # saving = cost(0,i) + cost(0,j) - cost(i,j)
            saving = travel_times[0][i] + travel_times[0][j] - travel_times[i][j]
            savings.append((saving, i, j))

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

        # Try different merge methods and check time window constraints
        merged = None
        if (
            path_i[-1] == i and path_j[0] == j
        ):  # i at end of route i, j at start of route j
            merged = path_i + path_j
        elif (
            path_i[0] == i and path_j[-1] == j
        ):  # i at start of route i, j at end of route j
            merged = path_j + path_i

        if merged and is_time_feasible(merged, data):
            # Update route
            routes[route_i] = merged
            routes[route_j] = []
            # Update customer route indices
            for customer in merged:
                customer_route[customer] = route_i
            customer_route[j] = None

    # Remove empty routes and return results
    return CvrptwState([r for r in routes if r], travel_times)
