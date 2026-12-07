# Lộ trình thiết kế lại `sacd` cho ALNS (DSAC → Frozen-GAT DSAC)

**Ngày:** 04/12/2026 · **Phiên bản:** 1.0
**Phạm vi:** thiết kế lại mô hình `SAC-ALNS/sacd` để train chọn operator ALNS, và nối thêm Frozen GAT. Bỏ qua phần kiểm thử theo yêu cầu.
**Nguồn:** [MODEL_CHANGELOG_FULL_2026-12-02_v1.0](MODEL_CHANGELOG_FULL_2026-12-02_v1.0.md) (mục 4, 6–10, 15–18) và [FROZEN_GAT_EXPLAINED_AND_CODING_GUIDE_v1.0](FROZEN_GAT_EXPLAINED_AND_CODING_GUIDE_v1.0.md).
**Nguyên tắc viết code:** giữ phong cách hiện tại của `sacd/`: class nhỏ, hàm ngắn, PyTorch thuần, đọc YAML, không thêm framework mới. Riêng phần GAT cần thêm PyTorch Geometric.
**Trạng thái:** đây là lộ trình thiết kế. Chưa có file nào trong tài liệu này được tạo hoặc chạy.

---

## 1. Bức tranh tổng thể

### 1.1. Hai giai đoạn học tách riêng

```text
GIAI ĐOẠN A — Pretrain GAT (encoder còn trainable)
  train instances -> baseline ALNS -> thu (S_t, action, feasible, delta)
  -> train GAT + auxiliary heads -> chọn checkpoint bằng validation
  -> khóa encoder + normalizer -> lưu gat_checkpoint/

GIAI ĐOẠN B — Train DSAC (encoder frozen)
  S_t -> GraphBuilder -> Normalizer -> FrozenEncoder -> z_t [128]
  search context -> phi_t [12]
  s_t = [z_t || phi_t] [140] -> actor chọn a_t = (d, r, k) (1 lần/vòng)
  -> ALNS destroy/repair -> validator -> SA -> R_t -> S_{t+1}
  -> lưu 1 transition -> update actor + 2 critics (KHÔNG update GAT)
```

Thứ tự triển khai: chạy **DSAC không GAT** trước (`s_t = phi_t`, 12 chiều), sau đó mới thay bằng `[z_t || phi_t]`. Hai nhánh dùng chung `sacd/`, chỉ khác `input_dim` và hàm dựng observation. Cách này cũng cho sẵn ablation "DSAC không GAT" mà changelog yêu cầu.

### 1.2. Ai làm gì

| Thành phần | Làm | Không làm |
|---|---|---|
| Frozen GAT | Mã hóa graph của incumbent thành `z_t` | Chọn operator, kiểm tra feasibility, tự update |
| DSAC actor | Chọn joint action `(d, r, k)` một lần mỗi vòng | Accept/reject, dừng episode, chọn repair lần hai |
| 2 critics + target | Ước lượng Q cho cả 45 action | — |
| ALNS operators | Destroy/repair theo action | Đổi objective/instance |
| Validator | Kiểm tra nghiệm hoàn chỉnh, tính schedule | — |
| SA | Nhận/từ chối candidate hợp lệ, hạ nhiệt 1 lần | Biến nghiệm lỗi thành hợp lệ |

### 1.3. Cấu trúc thư mục đích

```text
SAC-ALNS/
├── config/
│   └── sacd.yaml              # SỬA: alns / sac / graph / encoder / state
├── alns/
│   ├── alns4sac.py            # MỚI: 1 vòng ALNS với action chọn trước
│   ├── accept/SimulatedAnnealing.py   # SỬA: tách accept() và cool()
│   └── vrp/
│       ├── solution.py        # SỬA: objective F, validator complete, schedule
│       ├── destroyopt.py      # SỬA: nhận count từ action
│       └── repairopt.py       # SỬA: trả failure rõ ràng
├── sacd/
│   ├── env.py                 # VIẾT LẠI: AlnsEnv thay Atari wrappers
│   ├── state.py               # MỚI: phi_t 12 chiều + StateBuilder + mask
│   ├── model.py               # SỬA: MLP vector + mask, bỏ Conv2d
│   ├── utils.py               # GIỮ (+ soft_update)
│   ├── agent/
│   │   ├── base.py            # SỬA: vòng train theo episode ALNS
│   │   ├── sacd.py            # SỬA: float input, mask, terminated
│   │   └── shared_sacd.py     # TẠM BỎ khỏi __init__
│   └── memory/
│       ├── base.py            # SỬA: ReplayMemory float32 + mask
│       └── per.py             # SỬA: đổi lớp cha
├── gat/                       # MỚI: toàn bộ package
│   ├── schema.py
│   ├── graph_builder.py
│   ├── normalization.py
│   ├── model.py
│   ├── heads.py
│   ├── collect.py
│   ├── dataset.py
│   ├── pretrain.py
│   └── checkpoint.py          # loader + FrozenGraphEncoder
├── pretrain_gat.py            # MỚI: entry point Giai đoạn A
└── train.py                   # SỬA: entry point Giai đoạn B
```

---

## 2. Bước 0 — Hợp đồng chung (config)

Mọi file chỉ đọc các giá trị dưới đây từ config, không hard-code.

| Mục | Giá trị | Nguồn |
|---|---|---|
| Action | 5 destroy × 3 repair × 3 degree = **45**; `action_id = (d*R + r)*K + k` | Handoff, changelog 8.1 |
| Degree → count | `count = min(n, max(1, ceil(rho*n)))` | Changelog 8.3 |
| Horizon | `M = 100` vòng hoàn chỉnh / episode | Handoff |
| Objective | `F = 100*n_xe + 1*km + 0.5*phút_overtime` | Changelog 6.4 |
| Reward | `R = F(S_t) - F(S_{t+1}) + beta_best*[best mới so với best CŨ] - lambda_fail*[repair hỏng]`, không clip | Changelog 7.4 |
| Kết thúc | Hết M bước → `terminated=True`; `truncated` để riêng | Changelog 7.5 (U13) |
| State | `phi` 12 chiều; khi có GAT: `z` 128 + `phi` 12 = 140 | GAT guide 11.1, 18.1 |

```yaml
# config/sacd.yaml
alns:
  destroy: [random_removal, worst_cost_removal, related_removal,
            high_cbm_removal, tight_time_window_removal]
  repair:  [random_feasible_insertion, cheapest_feasible_insertion,
            regret_2_insertion]
  degrees: [0.10, 0.20, 0.30]
  horizon: 100
  repair_max_tries: 3
  sa: {T0: 100.0, cooling: 0.97, eps: 1.0e-6}
  objective: {vehicle: 100.0, distance: 1.0, overtime: 0.5}
  reward: {beta_best: 1.0, lambda_fail: 1.0, eps: 1.0e-6}
  history_window: 10
  n_ref: 20

sac:
  num_steps: 100000        # số vòng ALNS, không phải frame Atari
  batch_size: 128
  lr: 0.0003
  memory_size: 100000
  gamma: 0.99
  tau: 0.005               # soft update; đặt 0 để dùng hard copy
  target_update_interval: 1
  start_steps: 2000
  update_interval: 1
  hidden_dim: 256
  target_entropy_ratio: 0.98
  use_per: False
  dueling_net: False
  log_interval: 10
  eval_interval: 5000

use_gat: False             # False = DSAC không GAT; True = Frozen-GAT DSAC
gat_checkpoint: gat_checkpoint/

graph:
  schema_id: routing_graph_v1_proposed
  topology: complete_directed_with_explicit_self_loops
  node_dim: 15
  edge_dim: 6
  L_ref: 30.0              # km
  H_ref: 720.0             # phút

encoder:
  input_projection_dim: 64
  num_layers: 2
  heads: 4
  channels_per_head: 16
  attention_dropout: 0.1
  embedding_dim: 128

state:
  phi_dim: 12
```

Mọi số trong `sac`, `sa`, `reward` và `encoder` là **điểm xuất phát chưa tune**, không phải hyperparameter đã chốt. Changelog vẫn để mở U11 (portfolio) và U13 (terminal/truncation), nên registry để dạng danh sách.

---

## 3. Giai đoạn 1 — Phần tối thiểu phía `alns/` mà `sacd` cần

Thiếu phần này thì env không chạy và GraphBuilder không dựng được graph.

1. **`alns/vrp/solution.py`**
   - `objective(state)` tính F theo 3 thành phần: số xe, km, overtime. Hiện hàm này chỉ cộng arc cost.
   - `validate_complete(instance, state)`: mỗi order xuất hiện đúng 1 lần, capacity và time window hợp lệ. Audit 02/12 chỉ ra `is_feasible` hiện tại bỏ lọt order thiếu hoặc trùng.
   - `evaluate_schedule(instance, state)`: với mỗi order trả về `start B_i`, `waiting W_i`, `prefix_load`, `route_duration H_r`, overtime. GraphBuilder cần đúng các giá trị này.
2. **`alns/vrp/destroyopt.py`**: mỗi destroy operator nhận `count` từ action thay vì tự quyết theo params cũ. Trả về `(partial, removed_pool)`.
3. **`alns/vrp/repairopt.py`**: trả `None` (hoặc cờ `failed`) khi không chèn được, thay vì lặng lẽ mở thêm route singleton vượt fleet.
4. **`alns/accept/SimulatedAnnealing.py`**: tách thành `accept(delta, T, rng)` và `cool(T)`.
5. **`alns/alns4sac.py`** (mới, viết theo khuôn `alns4ppo.py`):

```python
class ALNS4SAC:
    def __init__(self, destroy_ops, repair_ops, degrees, repair_max_tries, rng):
        ...

    def decode(self, action_id):
        k = action_id % len(self.degrees)
        r = (action_id // len(self.degrees)) % len(self.repair_ops)
        d = action_id // (len(self.degrees) * len(self.repair_ops))
        return d, r, k

    def try_action(self, instance, state, action_id):
        """Destroy + repair trên BẢN SAO. Trả candidate hoặc None. Không đụng incumbent."""
        d, r, k = self.decode(action_id)
        count = min(n, max(1, ceil(self.degrees[k] * n)))
        for _ in range(self.repair_max_tries):
            partial, pool = self.destroy_ops[d](state.copy(), count, self.rng)
            cand = self.repair_ops[r](partial, pool, self.rng)
            if cand is not None and validate_complete(instance, cand):
                return cand
        return None
```

`try_action` dùng chung cho cả env (Giai đoạn B) lẫn bộ thu dữ liệu pretrain GAT (Giai đoạn A). Nhờ vậy hai nơi dùng cùng operator, cùng `R_max` và cùng nghĩa của "failure".

Thêm một việc: `alns/vrp/runner.py` đang `from core import ...` nhưng không có module `core` trong `SAC-ALNS`. Cần sửa import trước khi dùng lại runner làm baseline.

---

## 4. Giai đoạn 2 — `sacd/` cho DSAC không GAT

### Bước 1 — `sacd/state.py` (mới): search features 12 chiều + mask

Theo GAT guide 18.1. Mọi mẫu số có `eps`.

| Index | Feature | Công thức |
|---:|---|---|
| 0 | Progress | `t/M` |
| 1 | Nhiệt độ SA | `T_t/max(T0,eps)` |
| 2 | Current cost | `F(S_t)/max(F0,eps)` |
| 3 | Best cost | `F(S_best)/max(F0,eps)` |
| 4 | Gap current–best | `(F(S_t)-F(S_best))/max(abs(F(S_best)),eps)` |
| 5 | Fleet use | `n_xe(S_t)/max(m,1)` |
| 6 | Stagnation | `min(no_improve,M)/M` |
| 7 | Tỷ lệ accept gần đây | accepted / số bước thực có trong window |
| 8 | Tỷ lệ repair fail gần đây | failed / số bước thực có trong window |
| 9 | Cải thiện vừa rồi | `(F_prev-F_cur)/max(F0,eps)` |
| 10 | Kích thước instance | `n/n_ref` |
| 11 | Đã có lịch sử | 0 lúc reset, 1 sau vòng đầu |

```python
class SearchContext:
    """Giữ t, T, F0, F_cur, F_best, no_improve, deque accept/fail."""
    def reset(self, F0, T0, n, m): ...
    def update(self, accepted, failed, F_prev, F_cur, F_best, T): ...

def build_phi(ctx, cfg):
    return np.array([...12 giá trị...], dtype=np.float32)

def build_mask(instance, state, alns):
    """Chỉ chặn action không thực thi được về CẤU TRÚC (vd count > số order)."""
    return mask  # np.bool_, shape [num_actions]

class StateBuilder:
    def __init__(self, encoder=None, graph_builder=None, normalizer=None):
        self.encoder = encoder           # None = DSAC không GAT

    def build(self, instance, state, schedule, phi):
        if self.encoder is None:
            return phi
        z = self.encoder.embed(instance, state, schedule)   # [128], numpy float32
        return np.concatenate([z, phi]).astype(np.float32)
```

Mask không bao giờ dựa vào việc thử repair trước (changelog 8.4).

### Bước 2 — `sacd/env.py`: viết lại thành `AlnsEnv`

Xóa toàn bộ Atari wrappers, bỏ `gym` và `cv2`. Giữ API kiểu gym để `agent/base.py` ít phải sửa.

```python
class AlnsEnv:
    def __init__(self, instances, cfg, state_builder, seed=0):
        self.alns = ALNS4SAC(...)
        self.num_actions = len(D) * len(R) * len(K)     # 45
        self.obs_dim = cfg['state']['phi_dim'] + (128 if cfg['use_gat'] else 0)

    def reset(self, instance=None):
        # chọn instance, dựng nghiệm đầu (bounded), T = T0, best = S0
        return obs, mask

    def step(self, action_id):
        F_old, best_old = F(self.cur), F(self.best)
        cand = self.alns.try_action(self.inst, self.cur, action_id)
        failed = cand is None
        accepted = False
        if not failed:
            accepted = sa.accept(F(cand) - F_old, self.T, self.rng)
            if accepted:
                self.cur = cand
        F_new = F(self.cur)
        reward = (F_old - F_new) \
                 + beta_best * (F_new < best_old - eps) \
                 - lambda_fail * failed
        if F_new < best_old:
            self.best = self.cur
        self.T = sa.cool(self.T)                    # đúng 1 lần
        self.t += 1
        self.ctx.update(accepted, failed, F_old, F_new, F(self.best), self.T)
        terminated = self.t >= self.M
        obs, mask = self._observe()
        info = {'mask': mask, 'failed': failed, 'accepted': accepted,
                'best': F(self.best), 'n_vehicles': ..., 'distance': ..., 'overtime': ...}
        return obs, reward, terminated, False, info

    def _observe(self):
        schedule = evaluate_schedule(self.inst, self.cur)
        phi = build_phi(self.ctx, self.cfg)
        obs = self.state_builder.build(self.inst, self.cur, schedule, phi)
        return obs, build_mask(self.inst, self.cur, self.alns)
```

Ghi chú khi viết `step()`:
- Repair hỏng: giữ incumbent, **không** gọi SA, vẫn hạ nhiệt.
- Best được so với **best cũ** trước khi ghi đè.
- Observation mới dựng từ **incumbent đã nhận** (`self.cur`), không dùng best.
- Nếu candidate bị từ chối, graph không đổi, nhưng `phi` vẫn đổi (t, T, history). Vì thế luôn dựng lại `obs`.

### Bước 3 — `sacd/model.py`: Conv → MLP vector, thêm mask

```python
class MLPBase(BaseNetwork):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        ).apply(initialize_weights_he)

    def forward(self, states):
        return self.net(states)
```

- Xóa `DQNBase` và `Flatten`.
- `QNetwork`, `TwinnedQNetwork`, `CateoricalPolicy`: đổi tham số `num_channels` thành `input_dim, hidden_dim`, và đổi `nn.Linear(7*7*64, 512)` thành `nn.Linear(hidden_dim, ...)`.
- Áp mask trong policy:

```python
def _masked_logits(self, states, mask):
    logits = self.head(self.base(states))
    return logits.masked_fill(~mask, -1e9)

def sample(self, states, mask):
    logits = self._masked_logits(states, mask)
    action_probs = F.softmax(logits, dim=1)
    log_action_probs = F.log_softmax(logits, dim=1)   # thay mẹo +1e-8
    actions = Categorical(action_probs).sample().view(-1, 1)
    return actions, action_probs, log_action_probs

def act(self, states, mask):
    return torch.argmax(self._masked_logits(states, mask), dim=1, keepdim=True)
```

- Giữ tên `CateoricalPolicy` (đúng như code hiện tại), có thể thêm alias `CategoricalPolicy`.
- Model **không biết** gì về GAT, chỉ nhận `input_dim` (12 hoặc 140). Không đặt GAT vào `model.py`.

### Bước 4 — `sacd/memory/base.py` (+ `per.py`): replay cho vector float

```python
class ReplayMemory(dict):
    def reset(self):
        self['state']      = np.zeros((cap, obs_dim), np.float32)
        self['next_state'] = np.zeros((cap, obs_dim), np.float32)
        self['action']     = np.zeros((cap, 1), np.int64)
        self['reward']     = np.zeros((cap, 1), np.float32)
        self['terminated'] = np.zeros((cap, 1), np.float32)
        self['truncated']  = np.zeros((cap, 1), np.float32)   # chỉ để log
        self['mask']       = np.zeros((cap, num_actions), np.bool_)
        self['next_mask']  = np.zeros((cap, num_actions), np.bool_)
```

- Bỏ cơ chế Lazy (list frame) và `/255`. `sample()` trả `torch.FloatTensor` trực tiếp.
- Đổi tên `LazyMemory` → `ReplayMemory`, `LazyMultiStepMemory` → `MultiStepMemory`. `per.py` chỉ cần đổi lớp cha.
- Mỗi vòng ALNS hoàn chỉnh = **đúng 1 entry**, kể cả khi bị từ chối hoặc repair hỏng.
- Giai đoạn đầu để `multi_step = 1`.
- Lưu thêm `encoder_artifact_id`, `state_schema_id`, `action_registry_id` ở mức **thuộc tính của buffer** (một giá trị cho cả buffer), không lưu theo từng dòng. Không trộn state của hai checkpoint GAT trong cùng buffer.

### Bước 5 — `sacd/agent/sacd.py`: giữ thuật toán, sửa đầu vào

- Khởi tạo mạng bằng `env.obs_dim` và `env.num_actions` thay cho `observation_space.shape[0]`.
- `explore(state, mask)` / `exploit(state, mask)`: dùng `torch.FloatTensor(state[None])`, bỏ `ByteTensor/255`.
- `calc_target_q`:

```python
_, next_probs, next_log_probs = self.policy.sample(next_states, next_masks)
next_q1, next_q2 = self.target_critic(next_states)
next_q = (next_probs * (torch.min(next_q1, next_q2)
                        - self.alpha * next_log_probs)).sum(dim=1, keepdim=True)
return rewards + (1.0 - terminated) * self.gamma_n * next_q
```

  Action bị mask có `prob = 0`. `log_softmax` vẫn hữu hạn (≈ -1e9), nên tích bằng 0 và không ra NaN.
- `calc_policy_loss`: dùng cùng `masks` khi sample, giữ nguyên công thức.
- `target_entropy = -log(1/45) * ratio`. Mask chỉ chặn số ít action, nên dùng tổng số action là đủ.
- Target update: thêm `soft_update(target, online, tau)` vào `utils.py`. Giữ hard copy khi `tau = 0`.
- `save_models`: lưu thêm `log_alpha`, các optimizer, `action_registry` (tên operator + degree) và `encoder_artifact_id` nếu dùng GAT.
- **Không** đưa tham số encoder vào bất kỳ optimizer nào. Optimizer vẫn chỉ gồm `policy`, `Q1`, `Q2`, `log_alpha` như hiện tại.

### Bước 6 — `sacd/agent/base.py`: vòng train theo episode ALNS

- `__init__`: bỏ `env.seed()` và truyền seed qua `reset()`. Tạo `ReplayMemory(obs_dim, num_actions)`.
- `train_episode()`:

```python
state, mask = self.env.reset()
episode_steps = 0
while episode_steps < self.horizon:                 # đúng M bước, sửa lỗi <=
    if self.steps < self.start_steps:
        action = np.random.choice(np.flatnonzero(mask))   # random trong action hợp lệ
    else:
        action = self.explore(state, mask)
    next_state, reward, terminated, truncated, info = self.env.step(action)
    self.memory.append(state, action, reward, next_state, terminated,
                       mask, info['mask'])           # bỏ clip [-1,1]
    ...
    state, mask = next_state, info['mask']
    if terminated or truncated:
        break
```

- Log theo ALNS: best F, số xe, km, overtime, tỷ lệ accept/fail, histogram 45 action, alpha, entropy.
- `evaluate()`: chạy greedy (`exploit`) trên **danh sách instance validation cố định**. Lưu checkpoint `best` khi **F_best trung bình thấp hơn**, không theo return.

### Bước 7 — `shared_sacd.py`, `train.py`, `requirements.txt`

- `shared_sacd.py`: tạm bỏ khỏi `agent/__init__.py`. File này dùng chung Conv cho Atari, không phải cách đóng băng GAT.
- `train.py`:

```python
cfg = yaml.load(...)
train_set, val_set = load_instances(args.instances_dir, args.split_manifest)
state_builder = StateBuilder()                          # DSAC không GAT
if cfg['use_gat']:
    encoder = load_frozen_encoder(cfg['gat_checkpoint'], cfg)   # Bước 4 Giai đoạn 4
    state_builder = StateBuilder(encoder=encoder)
env      = AlnsEnv(train_set, cfg, state_builder, seed=args.seed)
test_env = AlnsEnv(val_set,  cfg, state_builder, seed=2**31-1-args.seed)
agent = SacdAgent(env=env, test_env=test_env, log_dir=log_dir, **cfg['sac'])
agent.run()
```

- `requirements.txt`: bỏ `gym` và `opencv-python`. Nâng Torch (hiện pin 1.7.0) và NumPy (1.17.3), thêm `torch_geometric` với version tương thích Torch đã chọn (U18).

**Điều kiện qua Giai đoạn 2:** có actor DSAC không GAT học trên routing, có log và có đánh giá trên instance validation.

---

## 5. Giai đoạn 3 — Package `gat/`: dựng graph, encoder và pretrain

### Bước 8 — `gat/schema.py`: khóa thứ tự feature

```python
SCHEMA_ID = 'routing_graph_v1_proposed'
NODE_FEATURES = ['is_depot', 'dx_scaled', 'dy_scaled', 'demand_fraction',
                 'window_start_rel', 'window_width', 'service_duration',
                 'service_start_rel', 'waiting', 'start_slack',
                 'route_position', 'route_size_fraction', 'route_load_fraction',
                 'prefix_load_fraction', 'route_duration']          # 15
EDGE_FEATURES = ['distance_scaled', 'travel_time_scaled', 'is_static_neighbor',
                 'is_route_forward', 'is_route_reverse', 'is_self_loop']  # 6
```

### Bước 9 — `gat/graph_builder.py`: graph từ nghiệm hoàn chỉnh

Input là `(instance, state, schedule)` với `state` đã qua `validate_complete`. Không bao giờ dựng graph từ partial solution.

- **Node** (`N = n + 1`, depot ở index 0), 15 feature theo guide mục 6:
  - Tĩnh: `dx, dy` chia `L_ref`; `q_i/Q`; time window chia `H_ref`; service time.
  - Động, lấy từ `schedule`: `(B_i-D0)/H_ref`, `W_i/H_ref`, `(l_i-B_i)/H_ref`, `p_i/(L_r+1)`, `L_r/n`, `route_load/Q`, `prefix_load/Q`, `H_r/H_ref`.
  - Depot: `is_depot = 1`, 14 giá trị còn lại bằng 0.
  - Không đưa route ID hay order ID vào feature.
- **Edge**: complete directed graph `N×N`, mỗi node có đúng một self-loop. Quy ước `edge_index[0] = src j`, `edge_index[1] = dst i`. Có 6 feature:
  - `distance[j,i]/L_ref`, `travel_time[j,i]/H_ref`: đúng chiều, không copy chiều ngược lại.
  - `is_static_neighbor`: 1 khi j ≠ i.
  - `is_route_forward`: j→i là cung thật trong route.
  - `is_route_reverse`: i→j là cung thật trong route.
  - `is_self_loop`: 1 khi j = i, năm feature còn lại bằng 0.
- Trả về `torch_geometric.data.Data(x, edge_index, edge_attr, depot_mask)` kèm metadata `instance_id`, `solution_signature`, `schema_id`.

### Bước 10 — `gat/normalization.py`

```python
class FeatureNormalizer:
    def fit(self, train_graphs):     # CHỈ trên train split
    def transform(self, data):       # không cập nhật thống kê
    def save(self, path) / load(path)
```

- Bước 1 là physical scaling (đã làm trong GraphBuilder). Bước 2 là standardize các kênh liên tục, bật/tắt được bằng config.
- Không standardize các kênh boolean. Kênh của depot và self-loop được đưa lại về 0 theo mask.

### Bước 11 — `gat/model.py`: `RoutingGATEncoder`

Dùng nguyên mã khung ở guide mục 12:
- `Linear 15→64`
- 2 lớp `GATv2Conv(64, 16, heads=4, concat=True, edge_dim=6, add_self_loops=False)`, mỗi lớp có residual và `LayerNorm`
- readout `[mean(orders) || max(orders) || depot]` (192) → MLP → `z` (128)

Pool phải theo batch vector (`global_mean_pool`, `global_max_pool`), không lấy mean trên cả batch.

### Bước 12 — `gat/heads.py`: auxiliary heads có điều kiện theo action

```python
class AuxHeads(nn.Module):
    def __init__(self, num_actions=45, z_dim=128, a_dim=32):
        super().__init__()
        self.action_emb = nn.Embedding(num_actions, a_dim)
        self.mlp = nn.Sequential(nn.Linear(z_dim + a_dim, 128), nn.ReLU(),
                                 nn.Linear(128, 2))   # [feasibility_logit, delta]

    def forward(self, z, action_id):
        out = self.mlp(torch.cat([z, self.action_emb(action_id)], dim=-1))
        return out[:, 0], out[:, 1]
```

Action chỉ đi vào head, **không** đi vào encoder. DSAC cần `z_t` trước khi chọn action.

### Bước 13 — `gat/collect.py` + `gat/dataset.py`: thu nhãn

1. Cố định split manifest theo instance/ngày **trước** khi thu dữ liệu.
2. Chạy baseline ALNS (roulette) trên **train split** để có nhiều incumbent `S_t` hoàn chỉnh.
3. Với mỗi `S_t`, chọn một số action và gọi `ALNS4SAC.try_action` trên bản sao, lặp với vài RNG seed.
4. Mỗi record gồm: `instance_id, split, solution_snapshot, action_id, seed, feasible (0/1), delta = F(S_t)-F(S'_t)` (`delta = NaN` nếu fail), `registry_id`, `schema_id`.
   - Nhãn lấy **trước SA**. Candidate tệ hơn vẫn là record hợp lệ.
   - Lỗi chương trình hoặc exception **không** được ghi thành `feasible = 0`.
5. `dataset.py`: dựng graph từ snapshot, collate bằng `torch_geometric.data.Batch`.
6. In tỷ lệ class trước khi train. Bộ synthetic `m = n` có thể cho gần 100% feasible (guide 13.5). Không ép nhãn 0 cho cân bằng.

### Bước 14 — `gat/pretrain.py` + `pretrain_gat.py`

```python
def pretrain_loss(logits, pred_delta, feasible, delta, c_delta, lam=1.0):
    feas_loss = F.binary_cross_entropy_with_logits(logits, feasible.float())
    ok = feasible.bool()
    if ok.any():
        reg_loss = F.huber_loss(pred_delta[ok], delta[ok] / c_delta)   # lọc TRƯỚC loss
    else:
        reg_loss = pred_delta.sum() * 0.0
    return feas_loss + lam * reg_loss, feas_loss, reg_loss
```

- Optimizer Adam sở hữu **encoder + heads**. DSAC không tham gia giai đoạn này.
- Mỗi epoch: train, rồi validation trên instance validation. Chọn checkpoint theo tổng validation loss với quy tắc định trước.
- `c_delta` fit từ các record feasible của train split, sau đó cố định.

### Bước 15 — `gat/checkpoint.py`: lưu, load và đóng băng

Thư mục lưu (guide 16):

```text
gat_checkpoint/
  encoder_state_dict.pt     encoder_config.json     graph_schema.json
  feature_normalizer.json   target_normalizer.json  action_registry.json
  objective_profile.json    split_manifest.json     pretraining_metrics.json
  manifest.json             # hash, seed, version, status: PRETRAINED_AUXILIARY_ENCODER
```

Loader phải **từ chối** (raise) khi: schema/feature order khác, normalizer khác, kiến trúc khác, registry action/objective/`R_max` khác, hoặc thiếu provenance (không phân biệt được với random weights). Chỉ kiểm tra `embedding_dim` là chưa đủ.

```python
class FrozenGraphEncoder(nn.Module):
    def __init__(self, encoder, graph_builder, normalizer):
        super().__init__()
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        for p in self.encoder.parameters():
            p.grad = None
        self.graph_builder = graph_builder
        self.normalizer = normalizer
        self.train(False)

    def train(self, mode=True):       # parent .train() không bật lại được
        super().train(False)
        return self

    @torch.no_grad()
    def embed(self, instance, state, schedule):
        self.encoder.eval()
        g = self.normalizer.transform(self.graph_builder.build(instance, state, schedule))
        z = self.encoder(Batch.from_data_list([g]))
        return z[0].cpu().numpy().astype(np.float32)

def load_frozen_encoder(path, cfg):
    # 1) đọc manifest + json, so với cfg -> raise nếu lệch
    # 2) dựng RoutingGATEncoder, load_state_dict(strict=True)
    # 3) bọc FrozenGraphEncoder
    ...
```

Dùng `no_grad()` ở ranh giới encoder→actor, không dùng `inference_mode()` (guide 17.3). Bỏ auxiliary heads khi load cho DSAC.

**Điều kiện qua Giai đoạn 3:** có checkpoint pretrained với metrics validation và provenance đầy đủ, và load lại được qua loader.

---

## 6. Giai đoạn 4 — Ghép Frozen GAT vào `sacd`

Vì `sacd/` đã được thiết kế để nhận `input_dim` bất kỳ, bước này chỉ cần thêm, không phải viết lại:

1. `config`: `use_gat: True`, `gat_checkpoint: <đường dẫn>`.
2. `train.py`: `load_frozen_encoder(...)` → `StateBuilder(encoder=...)` → `env.obs_dim = 140`.
3. Encoder chạy **trong env** khi dựng observation. Replay lưu state float 140 chiều, nên agent không cần biết có GAT.
4. `SacdAgent.__init__` thêm hai câu lệnh `assert` lúc chạy (bảo vệ, không phải bộ test):

```python
enc_ids = {id(p) for p in encoder.parameters()}
opt_ids = {id(p) for opt in [self.policy_optim, self.q1_optim, self.q2_optim,
                             self.alpha_optim] for g in opt.param_groups for p in g['params']}
assert enc_ids.isdisjoint(opt_ids), 'GAT params must not be in SAC optimizers'
```

5. Buffer và checkpoint DSAC ghi `encoder_artifact_id` (hash của `encoder_state_dict.pt` + normalizer). Đổi checkpoint GAT thì bắt đầu buffer mới.
6. Không cần target-GAT. Target network chỉ thuộc critics (guide 18.3).
7. Phiên bản 1: dựng lại graph mỗi vòng. Cache embedding chỉ thêm sau, với key gồm `instance_hash + solution_signature + schema_id + normalizer_id + encoder_hash` (guide 19.3). Không cache theo `instance_id` hay theo tổng cost.

```text
Gradient:  G_t --(frozen, no_grad)--> z_t --+
                                            +--> actor loss  --> actor params
           phi_t ---------------------------+--> critic loss --> critic params
           (không có đường nào quay về encoder/normalizer)
```

**Điều kiện qua Giai đoạn 4:** có actor của nhánh GAT, và weights GAT không đổi sau quá trình train SAC.

---

## 7. Bảng tổng hợp thay đổi theo file

| File | Hành động | Tóm tắt |
|---|---|---|
| `config/sacd.yaml` | Sửa | 6 khối: `alns`, `sac`, `use_gat`, `graph`, `encoder`, `state` |
| `alns/vrp/solution.py` | Sửa | Objective F đủ 3 phần; `validate_complete`; `evaluate_schedule` |
| `alns/vrp/destroyopt.py` | Sửa | Nhận `count` từ action |
| `alns/vrp/repairopt.py` | Sửa | Failure rõ ràng |
| `alns/accept/SimulatedAnnealing.py` | Sửa | Tách `accept` / `cool` |
| `alns/alns4sac.py` | Mới | `decode`, `try_action` (bounded retry, không mutate incumbent) |
| `sacd/state.py` | Mới | `SearchContext`, `build_phi` (12), `build_mask`, `StateBuilder` |
| `sacd/env.py` | Viết lại | `AlnsEnv.reset/step`, 1 vòng ALNS = 1 step |
| `sacd/model.py` | Sửa | `MLPBase`, `input_dim`, masked softmax/log_softmax |
| `sacd/memory/base.py`, `per.py` | Sửa | Float32, mask, terminated/truncated, ID schema |
| `sacd/agent/sacd.py` | Sửa | Float input, mask trong target/policy, soft update, save đủ |
| `sacd/agent/base.py` | Sửa | Đúng M bước, warm-up theo mask, bỏ clip, eval theo F_best |
| `sacd/agent/shared_sacd.py` | Tạm bỏ | — |
| `sacd/utils.py` | Thêm | `soft_update` |
| `gat/*.py` | Mới | schema, graph_builder, normalization, model, heads, collect, dataset, pretrain, checkpoint |
| `pretrain_gat.py` | Mới | Entry point Giai đoạn A |
| `train.py` | Sửa | Nạp instance + split, chọn có/không GAT |
| `requirements.txt` | Sửa | Bỏ gym/cv2, nâng Torch/NumPy, thêm PyG |

---

## 8. Thứ tự thực hiện

| # | Việc | Phụ thuộc |
|---:|---|---|
| 1 | Config (mục 2) | — |
| 2 | Phía `alns/`: objective, validator, schedule, count, failure, SA, `alns4sac` (mục 3) | 1 |
| 3 | `sacd/state.py` → `env.py` | 2 |
| 4 | `model.py` → `memory/` → `agent/sacd.py` → `agent/base.py` | 3 |
| 5 | `train.py`, chạy DSAC không GAT | 4 |
| 6 | `gat/schema` → `graph_builder` → `normalization` | 2 (cần `evaluate_schedule`) |
| 7 | `gat/model` + `heads` | 6 |
| 8 | `gat/collect` + `dataset` → `pretrain` → checkpoint | 2, 7 |
| 9 | `gat/checkpoint` (loader + frozen) → bật `use_gat` | 5, 8 |

Bước 6–7 có thể làm song song với bước 3–5, vì chỉ cần phía `alns/` xong.

---

## 9. Quyết định còn mở ảnh hưởng trực tiếp đến lộ trình

| ID | Vấn đề | Ảnh hưởng nếu đổi |
|---|---|---|
| U11 | Portfolio 45 (handoff) hay 18 (baseline v0.3) | `num_actions`, registry, head GAT, mọi checkpoint |
| U12 | `R_max` và cách random hóa retry | Nghĩa của "failure" ở cả env lẫn nhãn pretrain |
| U13 | Hết horizon là terminal hay truncation | Công thức bootstrap trong `calc_target_q` |
| U14 | GATv2 hay GAT gốc; số lớp/head | `gat/model.py`, phải train lại checkpoint |
| U16 | Bật/tắt standardization | `normalization.py`, `encoder_artifact_id` |
| U17 | `phi` 12 chiều có đủ không | `phi_dim`, `obs_dim`, actor checkpoint |
| U18 | Phiên bản Torch/PyG | `requirements.txt`, API `GATv2Conv` |

> Câu mô tả ngắn (guide 24): GAT được tiền huấn luyện riêng rồi đóng băng cùng normalizer. Mỗi vòng, graph của incumbent được dựng lại và mã hóa thành embedding. DSAC ghép embedding với search context để chọn một joint action (destroy, repair, degree). ALNS thực hiện; validator và SA quyết định nghiệm kế tiếp. SAC cập nhật actor và critics, không cập nhật GAT.
