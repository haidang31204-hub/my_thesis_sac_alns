"""
MILP of the VRPTW in the current contract (docs/alns.md; alns/vrp/routing.py).
Three-index model x[k,i,j]; the full formulation is in the GAT-DSAC-ALNS model and MILP cheatsheet, section 7.

    stage 1 (stage=1): min  γ·|bank| + c_d·km + c_ot·OT          vehicles <= N (no c_s)
    stage 2 (stage=2): min  c_s·SPLIT + c_d·km + c_ot·OT         vehicles <= N, every part served

`data` is a dict as in alns.vrp.routing (dimension, demand, time_windows, travel_times, edge_weight,
point_id, customer_key, service_fixed, capacity, max_duration). Node 0 is the depot.
"""
import pulp


def build_model(data, K, obj, stage=2, N=None, fixed_routes=None):
    """Return (problem, x, z, parts). obj: dict split/distance/overtime/gamma/overtime_after.
    fixed_routes: list of routes -> fix x to a given solution (for checking, see check_milp)."""
    n = data["dimension"] - 1
    P = list(range(1, n + 1))
    V = [0] + P
    q, tw = data["demand"], data["time_windows"]
    km, tau = data["edge_weight"], data["travel_times"]
    sigma, cap, hmax = float(data["service_fixed"]), float(data["capacity"]), data.get("max_duration")
    pid, ck = data["point_id"], data["customer_key"]

    sites, custs = {}, {}
    for j in P:
        sites.setdefault(int(pid[j]), []).append(j)
        custs.setdefault(ck[j], []).append(j)
    e = {j: float(tw[j][0]) for j in P}
    l = {j: float(tw[j][1]) for j in P}
    smax = {j: 2.0 * float(q[j]) + sigma for j in P}      # q is already in m³; service_times = 2·m³

    m = pulp.LpProblem("vrptw_milp", pulp.LpMinimize)
    Kr = range(K)
    x = {(k, i, j): pulp.LpVariable(f"x_{k}_{i}_{j}", cat="Binary")
         for k in Kr for i in V for j in V if i != j}
    B = {j: pulp.LpVariable(f"B_{j}", e[j], l[j]) for j in P}            # service start time
    R = {k: pulp.LpVariable(f"R_{k}", 0, float(tw[0][1])) for k in Kr}   # return time to depot
    OT = {k: pulp.LpVariable(f"OT_{k}", 0) for k in Kr}
    z = {j: pulp.LpVariable(f"z_{j}", cat="Binary") for j in P} if stage == 1 else {j: 0 for j in P}
    cid = {c: t for t, c in enumerate(custs)}
    u = {(c, k): pulp.LpVariable(f"u_{cid[c]}_{k}", cat="Binary") for c in custs for k in Kr}

    a = {k: pulp.lpSum(x[k, 0, j] for j in P) for k in Kr}
    y = {(k, j): pulp.lpSum(x[k, i, j] for i in V if i != j) for k in Kr for j in P}
    xa = {(i, j): pulp.lpSum(x[k, i, j] for k in Kr) for i in V for j in V if i != j}

    for j in P:                                                  # C1
        m += pulp.lpSum(y[k, j] for k in Kr) + z[j] == 1
    for k in Kr:
        m += a[k] <= 1                                           # C2
        m += pulp.lpSum(x[k, i, 0] for i in P) == a[k]
        for h in P:                                              # C3
            m += pulp.lpSum(x[k, i, h] for i in V if i != h) == pulp.lpSum(x[k, h, j] for j in V if j != h)
        m += pulp.lpSum(float(q[j]) * y[k, j] for j in P) <= cap  # C4
        for g, Pg in sites.items():                              # C6: site contiguity
            m += pulp.lpSum(x[k, i, j] for i in V if i not in Pg for j in Pg) <= 1
        if k + 1 < K:                                            # C5
            m += a[k] >= a[k + 1]
    if N is not None:
        m += pulp.lpSum(a[k] for k in Kr) <= N

    # service time: the 15 min only for the FIRST part of a same-site block (service_eff)
    s = {}
    for j in P:
        Pg = sites[int(pid[j])]
        s[j] = 2.0 * float(q[j]) + sigma * (1 - pulp.lpSum(xa[i, j] for i in Pg if i != j))
    for i in P:                                                  # C7
        for j in P:
            if i == j:
                continue
            M = l[i] + smax[i] + float(tau[i][j]) - e[j]
            if M > 0:
                m += B[j] >= B[i] + s[i] + float(tau[i][j]) - M * (1 - xa[i, j])
    S = {k: pulp.lpSum((e[j] - float(tau[0][j])) * x[k, 0, j] for j in P) for k in Kr}   # D4
    for k in Kr:
        for i in P:                                              # C8
            M = l[i] + smax[i] + float(tau[i][0])
            m += R[k] >= B[i] + s[i] + float(tau[i][0]) - M * (1 - x[k, i, 0])
        if hmax is not None:                                     # C9: D23
            m += R[k] - S[k] <= float(hmax)
        m += OT[k] >= R[k] - S[k] - float(obj.get("overtime_after", 480.0))
    for c, Pc in custs.items():                                  # C10
        for k in Kr:
            for j in Pc:
                m += u[c, k] >= y[k, j]

    dist = pulp.lpSum(float(km[i][j]) * x[k, i, j] for (k, i, j) in x)
    ot = pulp.lpSum(OT.values())
    if stage == 2:
        split = pulp.lpSum(u.values()) - len(custs)
        m += obj["split"] * split + obj["distance"] * dist + obj["overtime"] * ot
    else:
        m += obj["gamma"] * pulp.lpSum(z.values()) + obj["distance"] * dist + obj["overtime"] * ot

    if fixed_routes is not None:
        used = set()
        for k, r in enumerate(fixed_routes):
            seq = [0] + list(r) + [0]
            used.update((k, a_, b_) for a_, b_ in zip(seq, seq[1:]))
        for key, v in x.items():
            m += v == (1 if key in used else 0)
    return m, x, z, P


def decode(x, K, z=None):
    """Read routes (node lists without depot) and bank from a solved model."""
    routes = []
    for k in range(K):
        nxt = {i: j for (kk, i, j), v in x.items() if kk == k and (v.value() or 0) > 0.5}
        if 0 in nxt:
            r, c = [], nxt[0]
            while c != 0:
                r.append(c)
                c = nxt[c]
            routes.append(r)
    bank = [j for j, v in (z or {}).items() if hasattr(v, "value") and (v.value() or 0) > 0.5]
    return routes, bank


def solve(m, time_limit=None, threads=None, msg=False):
    """Solve with PuLP's CBC. Return (status, has_solution). Status: optimal | feasible | infeasible | none."""
    solver = pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, threads=threads)
    m.solve(solver)
    name = pulp.LpStatus[m.status]
    has = m.sol_status in (pulp.LpSolutionOptimal, pulp.LpSolutionIntegerFeasible) \
        if hasattr(m, "sol_status") else name == "Optimal"
    if name == "Infeasible":
        return "infeasible", False
    if has:
        return ("optimal" if m.sol_status == pulp.LpSolutionOptimal else "feasible (time limit)"), True
    return "none", False
