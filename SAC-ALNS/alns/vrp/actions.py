"""
Action registry + thực thi một action ALNS (destroy, repair, degree).

action_id = (d_idx * |R| + r_idx) * |K| + k_idx

`OperatorBridge.try_action` chạy destroy + repair trên BẢN SAO của nghiệm,
không đụng incumbent, rồi kiểm tra bằng validate_complete. GAT (thu nhãn
pretrain), sacd (AlnsEnv) và engine hai giai đoạn (twostage.py) dùng chung.

Số route tối đa lấy từ state.max_routes (D12): giai đoạn 2 = N*, repair không được
mở thêm route; khách không chèn được thì ở lại unassigned và candidate bị loại.
Giai đoạn 1 gọi try_action(..., allow_bank=True): khách không chèn được ở lại request bank.

Số lần ghé bị xóa (D3, D19):  count = min(n, max(1, ceil(rho · n)), max_remove)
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
    """Gói operator của một instance theo đúng thứ tự registry."""

    def __init__(self, data, registry, repair_max_tries=1, max_vehicles=None, max_remove=None,
                 objective=None):
        self.data = data
        self.registry = registry
        self.repair_max_tries = repair_max_tries
        self.max_vehicles = max_vehicles      # giới hạn cứng chung (null = không giới hạn, D8)
        self.max_remove = max_remove          # trần số lần ghé bị xóa / vòng (D19, = 100)
        self.destroy_ops = [DESTROY_FACTORIES[n](data, max_remove=max_remove)
                            for n in registry.destroy]
        # objective: trọng số để repair chọn vị trí theo Δkm + c_ot·ΔOT + c_s·ΔSPLIT (fastinsert)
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
        """Một lần destroy + repair trên bản sao, chưa kiểm tra."""
        destroyed = self.destroy_ops[d](state.copy(), rng, count=self.removal_count(k))
        return self.repair_ops[r](destroyed, rng)

    def try_action(self, state, action_id, rng, allow_bank=False):
        """Trả (candidate hoặc None, số lần thử). Candidate đã qua validate_complete
        (giới hạn xe = state.max_routes, hoặc max_vehicles nếu chặt hơn)."""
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
