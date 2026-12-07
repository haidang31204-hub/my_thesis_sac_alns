"""
AlnsEnv: mỗi step = đúng 1 vòng ALNS hoàn chỉnh.

    action (d, r, k) -> destroy + repair (bounded retry) -> validator
    -> SA accept/reject -> reward -> cập nhật best -> hạ nhiệt 1 lần -> s_{t+1}

Reward:
    R = scale * [ F(S_t) - F(S_{t+1})
                  + beta_best   * 1(best mới so với best CŨ)
                  - lambda_fail * 1(repair thất bại) ]

ActionRegistry / OperatorBridge / objective lấy từ alns.vrp (routing contract),
nên chế độ standalone không phụ thuộc package GAT.

Hai giai đoạn (docs/alns.md D12): mỗi episode bắt đầu từ nghiệm của GIAI ĐOẠN 1
(alns.vrp.twostage.stage1_start, roulette, giống mọi phương pháp), số xe khóa ở N*.
DSAC chỉ chọn operator ở giai đoạn 2, F = c_s·SPLIT + km + c_ot·OT.
Repair không mở thêm route quá N*; không xếp hết khách thì action thất bại.
Nghiệm giai đoạn 1 được tính một lần cho mỗi instance (cache trong bộ nhớ, hoặc file
env.stage1_cache tạo bằng alns.vrp.twostage.build_stage1_cache).
"""
import numpy as np

from alns.vrp.actions import ActionRegistry, OperatorBridge
from alns.vrp.twostage import load_stage1_cache, stage1_start
from alns.vrp.routing import evaluate_schedule, objective_parts, validate_complete, sa_accept

from sacd.state import SearchContext, StateBuilder, build_phi, build_mask


class AlnsEnv:

    def __init__(self, instances, instance_ids, env_cfg, actions_cfg, objective_cfg,
                 state_builder=None, seed=0, sequential=False, search_cfg=None, data_cfg=None):
        self.instances = instances
        self.instance_ids = list(instance_ids)
        assert len(self.instance_ids) > 0, "AlnsEnv needs at least one instance"
        self.cfg = env_cfg
        self.actions_cfg = actions_cfg
        self.objective_cfg = objective_cfg
        self.registry = ActionRegistry.from_config(actions_cfg)
        self.state_builder = state_builder or StateBuilder()
        self.sequential = sequential          # True: duyệt instance theo thứ tự (dùng cho eval)
        self._next_idx = 0
        self.rng = np.random.default_rng(seed)

        self.M = env_cfg["horizon"]
        self.horizon_is_terminal = env_cfg["horizon_is_terminal"]
        self.reward_cfg = env_cfg["reward"]
        self.sa_cfg = env_cfg["sa"]
        self.ctx = SearchContext(self.M, env_cfg["history_window"],
                                 env_cfg["n_ref"], env_cfg["eps"])
        self._bridges = {}
        # cấu hình đầy đủ để chạy giai đoạn 1 (cùng contract với baseline)
        self.contract = {"actions": actions_cfg, "objective": objective_cfg, "search": search_cfg,
                         "data": data_cfg or {}}
        self._starts = {}
        self._stage1_file = None
        if search_cfg is not None:
            self._stage1_file = load_stage1_cache(env_cfg.get("stage1_cache"), self.contract)

    # ------------------------------------------------------------------ API
    @property
    def num_actions(self):
        return self.registry.num_actions

    @property
    def obs_dim(self):
        return self.state_builder.obs_dim

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self, instance_id=None):
        """Trả (obs, mask)."""
        iid = instance_id if instance_id is not None else self._pick_instance()
        data = self.instances[iid]
        state = self._start(iid)
        ok, reason = validate_complete(data, state, state.max_routes)
        if not ok:
            raise ValueError(f"Instance {iid}: stage-1 solution invalid ({reason})")

        self.instance_id = iid
        self.data = data
        self.bridge = self._bridge(iid)
        self.cur = state
        self.best = state
        parts = objective_parts(data, state.routes, self.objective_cfg)
        self.F_cur = parts["objective"]
        self.F_best = self.F_cur
        self.F0 = self.F_cur
        self.T = self.sa_cfg["start_ratio"] * self.F0
        fleet = state.max_routes or len(state.routes)                    # N*
        self.ctx.reset(self.F0, self.T, data["dimension"] - 1, fleet, parts["n_vehicles"])
        self.t = 0
        obs, mask, _ = self._observe()
        return obs, mask

    def step(self, action):
        action = int(action)
        F_old, best_old = self.F_cur, self.F_best

        cand, tries = self.bridge.try_action(self.cur, action, self.rng)
        failed = cand is None
        accepted = False
        if not failed:                                   # SA chỉ chạy khi có candidate hợp lệ
            F_cand = objective_parts(self.data, cand.routes, self.objective_cfg)["objective"]
            accepted = sa_accept(F_cand - F_old, self.T, self.rng)
            if accepted:
                self.cur, self.F_cur = cand, F_cand

        eps = self.cfg["eps"]
        improved_best = self.F_cur < best_old - eps       # so với best CŨ
        reward = (F_old - self.F_cur) \
            + self.reward_cfg["beta_best"] * float(improved_best) \
            - self.reward_cfg["lambda_fail"] * float(failed)
        reward *= self.reward_cfg["scale"]

        if improved_best:
            self.best, self.F_best = self.cur, self.F_cur

        self.T *= self.sa_cfg["cooling"]                  # hạ nhiệt đúng 1 lần / vòng
        self.t += 1

        self.ctx.update(accepted, failed, F_old, self.F_cur, self.F_best,
                        improved_best, self.T, len(self.cur.routes))
        obs, mask, parts = self._observe()                # phi đã gồm ctx mới

        end = self.t >= self.M
        terminated = end and self.horizon_is_terminal
        truncated = end and not self.horizon_is_terminal

        d, r, k = self.registry.decode(action)
        info = {
            "mask": mask,
            "failed": failed,
            "accepted": accepted,
            "improved_best": improved_best,
            "repair_tries": tries,
            "current": self.F_cur,
            "best": self.F_best,
            "initial": self.F0,
            "n_vehicles": parts["n_vehicles"],
            "splits": parts["splits"],
            "distance": parts["distance"],
            "overtime": parts["overtime"],
            "destroy": d, "repair": r, "degree": k,
            "instance_id": self.instance_id,
        }
        return obs, reward, terminated, truncated, info

    def best_solution(self):
        return self.best

    def close(self):
        pass

    # -------------------------------------------------------------- helpers
    def _pick_instance(self):
        if self.sequential:
            iid = self.instance_ids[self._next_idx % len(self.instance_ids)]
            self._next_idx += 1
            return iid
        return self.instance_ids[int(self.rng.integers(len(self.instance_ids)))]

    def _bridge(self, iid):
        if iid not in self._bridges:
            self._bridges[iid] = OperatorBridge(
                self.instances[iid], self.registry,
                self.actions_cfg["repair_max_tries"], self.actions_cfg["max_vehicles"],
                self.actions_cfg.get("max_remove"), self.objective_cfg)
        return self._bridges[iid]

    def _start(self, iid):
        """Nghiệm giai đoạn 1 của instance (tính một lần, seed cố định)."""
        if iid not in self._starts:
            if self.contract["search"] is None:
                raise ValueError("AlnsEnv needs search_cfg (contract 'search') to run stage 1")
            state, info = stage1_start(self.instances[iid], self.contract, seed=0,
                                       cache=self._stage1_file, instance_id=iid)
            if info and "N_star" in info and self._stage1_file is None:
                print(f"[stage1] {iid}: N*={info['N_star']} (lb {info['lb']}), "
                      f"{info['iters_stage1']} vòng, {info['sec_stage1']} s", flush=True)
            self._starts[iid] = state
        return self._starts[iid].copy()

    def _observe(self):
        """s_t dựng từ incumbent đã nhận (không phải best)."""
        schedule = evaluate_schedule(self.data, self.cur.routes)
        parts = objective_parts(self.data, self.cur.routes, self.objective_cfg)
        phi = build_phi(self.ctx)
        obs = self.state_builder.build(self.data, self.cur, schedule, phi)
        mask = build_mask(self.bridge, self.cur)
        return obs, mask, parts
