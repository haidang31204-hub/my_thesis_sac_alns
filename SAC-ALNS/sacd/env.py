"""
AlnsEnv: each step = exactly one complete ALNS iteration.

    action (d, r, k) -> destroy + repair (bounded retry) -> validator
    -> SA accept/reject -> reward -> update best -> cool once -> s_{t+1}

Reward (normalised by F0 = F of the stage-1 solution, docs/dsac.md section 2):
    R = scale * [ (F(S_t) - F(S_{t+1})) / F0
                  + beta_best   * 1(new best compared with the OLD best)
                  - lambda_fail * 1(repair failed) ]
    beta_best and lambda_fail are fractions of F0 (0.002 = 0.2% of F0), so the scale is the same on every
    day even when F0 differs by an order of magnitude (an 8-vehicle day vs a 30-vehicle day).

ActionRegistry / OperatorBridge / objective come from alns.vrp (routing contract),
so standalone mode does not depend on the GAT package.

Two stages (docs/alns.md D12): each episode starts from the STAGE-1 solution
(alns.vrp.twostage.stage1_start, roulette, the same for every method), with the vehicle count fixed at N*.
DSAC only selects operators in stage 2, F = c_s·SPLIT + km + c_ot·OT.
Repair may not open routes beyond N*; if not every customer can be inserted, the action fails.
The stage-1 solution is computed once per instance (in-memory cache, or the file
env.stage1_cache created by alns.vrp.twostage.build_stage1_cache).
"""
import numpy as np

from alns.vrp.actions import ActionRegistry, OperatorBridge
from alns.vrp.twostage import (load_stage1_cache, stage1_start, cooling_rate,
                               start_temperature)
from alns.vrp.routing import objective_parts, validate_complete, sa_accept

from sacd.state import SearchContext, StateBuilder, build_phi, build_mask, classify

REWARD_ID = "dF_over_F0_v1"     # change when the reward formula changes; checkpoints store and check this value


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
        # fork: the train env and val env share the encoder but keep separate z_0 (z_mode delta_ln)
        self.state_builder = state_builder.fork() if state_builder else StateBuilder(self.registry)
        self.sequential = sequential          # True: iterate instances in order (used for evaluation)
        self._next_idx = 0
        self.rng = np.random.default_rng(seed)

        self.M = env_cfg["horizon"]
        self.horizon_is_terminal = env_cfg["horizon_is_terminal"]
        self.reward_cfg = env_cfg["reward"]
        self.ctx = SearchContext(self.M, self.registry, env_cfg["history_window"],
                                 env_cfg["n_ref"], env_cfg["eps"])
        self._bridges = {}
        # full configuration needed to run stage 1 (same contract as the baseline)
        self.contract = {"actions": actions_cfg, "objective": objective_cfg, "search": search_cfg,
                         "data": data_cfg or {}}
        self._starts = {}
        self._T0 = {}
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
        """Return (obs, mask)."""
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
        # SA identical to the baseline ALNS loop (D27): T0 following Ropke (computed on the
        # Clarke-Wright solution in stage 1, stored in info), self-tuning cooling over horizon M (D24).
        self.T = self._T0[iid]
        self.cooling = cooling_rate(self.contract["search"]["stage2"], self.M)
        fleet = state.max_routes or len(state.routes)                    # N*
        self.ctx.reset(self.F0, self.T, data["dimension"] - 1, fleet, parts["n_vehicles"])
        self.t = 0
        self.state_builder.reset()
        obs, mask, _ = self._observe()
        return obs, mask

    def step(self, action):
        action = int(action)
        F_old, best_old = self.F_cur, self.F_best

        cand, tries = self.bridge.try_action(self.cur, action, self.rng)
        failed = cand is None
        accepted = False
        F_cand = None
        if not failed:                                   # SA only runs when there is a feasible candidate
            F_cand = objective_parts(self.data, cand.routes, self.objective_cfg)["objective"]
            accepted = sa_accept(F_cand - F_old, self.T, self.rng)
            if accepted:
                self.cur, self.F_cur = cand, F_cand
        result = classify(F_cand, F_old, best_old, accepted)

        eps = self.cfg["eps"]
        improved_best = self.F_cur < best_old - eps       # compared with the OLD best
        reward = (F_old - self.F_cur) / max(self.F0, eps) \
            + self.reward_cfg["beta_best"] * float(improved_best) \
            - self.reward_cfg["lambda_fail"] * float(failed)
        reward *= self.reward_cfg["scale"]

        if improved_best:
            self.best, self.F_best = self.cur, self.F_cur

        self.T *= self.cooling                            # cool exactly once per iteration
        self.t += 1

        d, r, k = self.registry.decode(action)
        self.ctx.update(accepted, failed, F_old, self.F_cur, self.F_best,
                        improved_best, self.T, len(self.cur.routes), result, (d, r, k))
        obs, mask, parts = self._observe()                # phi already includes the new ctx

        end = self.t >= self.M
        terminated = end and self.horizon_is_terminal
        truncated = end and not self.horizon_is_terminal

        info = {
            "mask": mask,
            "failed": failed,
            "accepted": accepted,
            "improved_best": improved_best,
            "result": result,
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
        """Stage-1 solution of an instance (computed once, fixed seed)."""
        if iid not in self._starts:
            if self.contract["search"] is None:
                raise ValueError("AlnsEnv needs search_cfg (contract 'search') to run stage 1")
            state, info = stage1_start(self.instances[iid], self.contract, seed=0,
                                       cache=self._stage1_file, instance_id=iid)
            T0 = (info or {}).get("T0")
            if T0 is None:      # older caches do not store T0: recompute on the Clarke-Wright solution
                from alns.vrp.initial import clarke_wright_tw
                T0 = start_temperature(self.instances[iid], clarke_wright_tw(self.instances[iid]),
                                       self.objective_cfg, self.contract["search"])
            self._T0[iid] = T0
            if info and "N_star" in info and self._stage1_file is None:
                print(f"[stage1] {iid}: N*={info['N_star']} (lb {info['lb']}), "
                      f"{info['iters_stage1']} iters, {info['sec_stage1']} s", flush=True)
            self._starts[iid] = state
        return self._starts[iid].copy()

    def _observe(self):
        """s_t is built from the accepted incumbent (not from best)."""
        parts = objective_parts(self.data, self.cur.routes, self.objective_cfg)
        phi = build_phi(self.ctx)
        # schedule=None: FrozenGraphEncoder only builds the schedule when it has to re-embed (z is cached
        # per incumbent, docs/gat_suggest.md section 3)
        obs = self.state_builder.build(self.data, self.cur, None, phi)
        mask = build_mask(self.bridge, self.cur)
        return obs, mask, parts
