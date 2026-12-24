"""
Action registry and execution of one ALNS action (destroy, repair, degree).

action_id = (d_idx * |R| + r_idx) * |K| + k_idx

`OperatorBridge.try_action` runs destroy + repair on a COPY of the solution,
leaves the incumbent untouched, then checks the result with validate_complete.
Shared by GAT (pretraining labels), sacd (AlnsEnv) and the two-stage engine (twostage.py).

The route limit comes from state.max_routes (D12): in stage 2 it is N*, so repair may not
open new routes; customers that cannot be inserted stay unassigned and the candidate is rejected.
Stage 1 calls try_action(..., allow_bank=True): customers that cannot be inserted stay in the request bank.

Number of removed visits (D3, D19):  count = min(n, max(1, ceil(rho · n)), max_remove)
"""
import hashlib
import inspect
import json
import math

from .destroyopt import (
    create_random_customer_removal_operator,
    create_random_route_removal_operator,
    create_string_removal_operator,
    create_worst_removal_operator,
    create_sequence_removal_operator,
    create_related_removal_operator,
)
from .repairopt import (
    create_greedy_repair_operator,
    create_criticality_repair_operator,
    create_regret_repair_operator,
)
from .routing import validate_complete


DESTROY_FACTORIES = {
    "random_customer_removal": create_random_customer_removal_operator,
    "random_route_removal": create_random_route_removal_operator,
    "string_removal": create_string_removal_operator,
    "worst_removal": create_worst_removal_operator,
    "sequence_removal": create_sequence_removal_operator,
    "related_removal": create_related_removal_operator,
}

REPAIR_FACTORIES = {
    "greedy_repair": create_greedy_repair_operator,
    "criticality_repair": create_criticality_repair_operator,
    "regret_repair": create_regret_repair_operator,
}


class ActionRegistry:

    def __init__(self, destroy, repair, degrees):
        self.destroy = list(destroy)
        self.repair = list(repair)
        self.degrees = list(degrees)
        for name in self.destroy:
            assert name in DESTROY_FACTORIES, f"Unknown destroy operator: {name}"
        for name in self.repair:
            assert name in REPAIR_FACTORIES, f"Unknown repair operator: {name}"
        assert len(self.degrees) > 0

    @property
    def num_actions(self):
        return len(self.destroy) * len(self.repair) * len(self.degrees)

    def encode(self, d, r, k):
        return (d * len(self.repair) + r) * len(self.degrees) + k

    def decode(self, action_id):
        k = action_id % len(self.degrees)
        r = (action_id // len(self.degrees)) % len(self.repair)
        d = action_id // (len(self.degrees) * len(self.repair))
        return d, r, k

    def to_dict(self):
        return {"destroy": self.destroy, "repair": self.repair,
                "degrees": self.degrees}

    def registry_id(self):
        text = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg["destroy"], cfg["repair"], cfg["degrees"])


def _accepts_count(op):
    return "count" in inspect.signature(op).parameters


class OperatorBridge:
    """Operators of one instance, in registry order."""

    def __init__(self, data, registry, repair_max_tries=1, max_vehicles=None, max_remove=None,
                 objective=None):
        self.data = data
        self.registry = registry
        self.repair_max_tries = repair_max_tries
        self.max_vehicles = max_vehicles      # global hard limit (null = unlimited, D8)
        self.max_remove = max_remove          # cap on removed visits per iteration (D19, = 100)
        self.destroy_ops = [DESTROY_FACTORIES[n](data, max_remove=max_remove)
                            for n in registry.destroy]
        # objective weights used by repair to rank positions by Δkm + c_ot·ΔOT + c_s·ΔSPLIT (fastinsert)
        self.repair_ops = [REPAIR_FACTORIES[n](data, objective) for n in registry.repair]

        uses_degree = any(k is not None for k in registry.degrees)
        if uses_degree:
            for name, op in zip(registry.destroy, self.destroy_ops):
                if not _accepts_count(op):
                    raise ValueError(
                        f"Destroy operator '{name}' does not accept `count`. "
                        "Use degrees: [null] with legacy operators.")

    def removal_count(self, k_idx):
        rho = self.registry.degrees[k_idx]
        if rho is None:
            return None
        n = self.data["dimension"] - 1
        count = min(n, max(1, math.ceil(rho * n)))
        if self.max_remove is not None:
            count = min(count, int(self.max_remove))
        return count

    def apply(self, state, d, r, k, rng):
        """One destroy + repair on a copy, not yet validated."""
        destroyed = self.destroy_ops[d](state.copy(), rng, count=self.removal_count(k))
        return self.repair_ops[r](destroyed, rng)

    def try_action(self, state, action_id, rng, allow_bank=False):
        """Return (candidate or None, number of attempts). The candidate has passed validate_complete
        (vehicle limit = state.max_routes, or max_vehicles if tighter)."""
        d, r, k = self.registry.decode(action_id)
        limit = state.max_routes
        if self.max_vehicles is not None:
            limit = self.max_vehicles if limit is None else min(limit, self.max_vehicles)
        for attempt in range(1, self.repair_max_tries + 1):
            candidate = self.apply(state, d, r, k, rng)
            ok, _ = validate_complete(self.data, candidate, limit, allow_bank=allow_bank)
            if ok:
                return candidate, attempt
        return None, self.repair_max_tries
