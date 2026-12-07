# Lộ trình khắc phục ALNS (`SAC-ALNS/alns/`)

**Ngày:** 05/12/2026 · **Phiên bản:** 1.0
**Mục tiêu:** đưa ALNS về đúng contract đã thống nhất (changelog §5–8, roadmap DSAC, guide GAT), và đặt toàn bộ logic routing vào trong `alns/`.
**Nguồn đối chiếu:** `docs/MODEL_CHANGELOG_FULL_2026-12-02_v1.0.md` (§5 mô hình, §6 objective, §7 vòng lặp, §8 action, §11 audit), `docs/SACD_ALNS_REDESIGN_ROADMAP_v1.0.md`, `docs/FROZEN_GAT_EXPLAINED_AND_CODING_GUIDE_v1.0.md`.
**Cách lập:** đọc toàn bộ mã `alns/` và chạy các phép thử nhỏ ngày 05/12/2026. Bằng chứng nào chạy thật được ghi rõ "chạy"; bằng chứng còn lại là "đọc mã".

---

## 1. Đã làm hôm nay: tách routing vào `alns/`

### 1.1. Thay đổi

| File | Thay đổi |
|---|---|
| `alns/vrp/routing.py` | **Mới.** Nguồn duy nhất cho `evaluate_schedule`, `validate_complete`, `objective`, `objective_parts`, `sa_accept` (chuyển từ `GAT/routing.py`) |
| `alns/vrp/actions.py` | **Mới.** `ActionRegistry`, `OperatorBridge.try_action`, bảng tên → operator (chuyển từ `GAT/operators.py`, import operator trực tiếp từ `destroyopt`/`repairopt`) |
| `alns/vrp/instances.py` | **Mới.** Nạp/sinh instance, chia split theo instance (chuyển từ `GAT/instances.py`) |
| `alns/vrp/contract.py` | **Mới.** `load_config` / `merge_contract`: đọc `data`, `actions`, `objective` từ một file contract. Báo lỗi nếu file con khai báo lại các khối này |
| `alns/vrp/__init__.py` | Export thêm các hàm/lớp trên |
| `config/alns_contract.yaml` | **Mới.** Khối `data`, `actions`, `objective` (chuyển ra khỏi `GAT/config.yaml`) |
| `GAT/config.yaml`, `config/sacd.yaml` | Thay bằng `contract: config/alns_contract.yaml` |
| `GAT/routing.py`, `GAT/operators.py`, `GAT/instances.py` | Chỉ còn re-export từ `alns.vrp` để import cũ không lỗi |
| `GAT/collect.py`, `pretrain.py`, `graph_builder.py`, `__init__.py` | Import từ `alns.vrp` |
| `sacd/env.py`, `train.py`, `sacd/agent/sacd.py` | Import từ `alns.vrp`; chế độ standalone **không còn nạp package GAT** |

Chiều phụ thuộc sau khi tách:

```text
            alns/  (routing contract + operator + engine)
           ↑              ↑
        GAT/            sacd/   ← chỉ chế độ frozen_gat mới import GAT
```

### 1.2. Kiểm chứng (chạy)

- **Hành vi không đổi.** Khi cố định RNG toàn cục, code trước và sau refactor sinh ra **cùng split, cùng 48 incumbent và cùng 288 record** (feasible, delta) trên cấu hình rút gọn 8 instance.
- **Chế độ standalone** import `sacd` và `train` mà không nạp module `GAT` nào.
- **Checkpoint GAT cũ vẫn dùng được**, vì registry id và schema không đổi.
- Phép so sánh làm lộ ra **lỗi tái lập có sẵn trong ALNS legacy**: chạy code *cũ* hai lần với cùng seed vẫn ra kết quả khác nhau (xem C6).

---

## 2. Kiến trúc đích của `alns/`

```text
alns/
├── vrp/
│   ├── contract.py     ✅ đọc config/alns_contract.yaml
│   ├── instances.py    ✅ nạp/sinh instance, split  (→ thêm builder dữ liệu thật ở GĐ6)
│   ├── routing.py      ✅ schedule, validator hoàn chỉnh, objective F, SA accept
│   │                      (→ GĐ4: giờ xuất phát theo khách đầu, duration, overtime 480; không hard cap — alns.md v1.5)
│   ├── actions.py      ✅ registry + try_action  (→ GĐ3: 45 action, count bắt buộc)
│   ├── solution.py     ⏳ CvrptwState gọn: routes + unassigned; objective/feasible ủy quyền cho routing.py
│   ├── destroyopt.py   ⏳ mọi destroy nhận `count`; thêm high_cbm, tight_time_window
│   ├── repairopt.py    ⏳ trả None khi thất bại; random_feasible / cheapest / regret_2; RNG truyền vào
│   ├── initial.py      ⏳ có giới hạn vòng lặp, báo thất bại rõ
│   └── runner.py       ⏳ baseline roulette chạy được (bỏ import `core`)
├── engine.py           ⏳ MỚI: step(state, action) = 1 vòng ALNS hoàn chỉnh, dùng chung cho baseline + sacd/env
├── accept/SimulatedAnnealing.py  ⏳ tách accept() / cool()
├── select/RouletteWheel.py       ⏳ thêm outcome FAILED
├── Outcome.py                    ⏳ thêm FAILED
├── ALNS.py, alns4ppo.py          ⏳ giữ cho PPO cũ, đánh dấu legacy; không dùng trong pipeline mới
└── Result.py / Statistics.py     ⏳ import lười matplotlib
```

✅ = đã có · ⏳ = cần làm

---

## 3. Nguyên nhân cần khắc phục

Mức độ: **Cao** = làm sai contract hoặc sai kết quả luận văn; **TB** = làm yếu tín hiệu học hoặc khó tái lập; **Thấp** = chất lượng mã.

| ID | Vị trí | Hiện tượng | Nguyên nhân gốc | Bằng chứng | Ảnh hưởng tới GAT/DSAC | Mức |
|---|---|---|---|---|---|---|
| **C1** | cả `alns/` | Tài liệu nói ALNS đã theo v0.3; code là legacy 09/2026 | Bản tích hợp v0.3 (04/11) không còn trong cây code và chưa từng được commit | Chạy: SHA-1 của `ALNS.py`, `destroyopt.py`, `repairopt.py` trùng với `docs/archive/alns_before_v03_integration/` | Mọi mô tả chương IV về ALNS hiện không khớp code | Cao |
| **C2** | `destroyopt.get_destroy_params` + 6 destroy | Số order bị xóa không do action quyết định | Mỗi operator tự bốc ngẫu nhiên số lượng theo tỷ lệ cứng theo kích thước bài | Chạy (50 order, 20 lần/action): số order bị xóa dao động **2–11**; `degrees` phải để `[null]`, registry chỉ còn **18** action | Degree không phải biến quyết định; action không khớp 45 joint action | Cao |
| **C3** | `greedy/criticality/regret_repair` | Repair không bao giờ thất bại | Khi không chèn được thì `state.routes.append([customer])`, mở route mới không kiểm tra đội xe | Chạy: **0/360** lần thất bại; nghiệm đầu dùng 12 xe trong khi `num_vehicles = 51` | Nhãn feasibility của GAT luôn = 1; `lambda_fail` vô tác dụng; `fail_rate` ≈ 0 | Cao |
| **C4** | `regret_repair` | Mở route mới dù order chèn được vào route có sẵn | Điều kiện `regret > best_regret_info["regret"]` với giá trị khởi tạo 0: order có regret = 0 (ít vị trí khả thi hoặc chi phí bằng nhau) không bao giờ được chọn, nên rơi vào nhánh "tạo route mới" | Chạy: 1 order, route `[1]` còn chỗ → kết quả `[[1], [2]]` | Tăng số xe giả tạo; với hệ số xe ×100, reward/delta bị nhiễu nặng | Cao |
| **C5** | `criticality_repair` | Độ ưu tiên sai | (a) `min_tw = min(tw[1] - tw[0])` lấy hiệu **hai hàng** (khách 1 trừ depot) thay vì độ rộng từng cửa sổ; (b) sắp giảm dần rồi `pop()` cuối danh sách, nên chèn order **ít** quan trọng trước; (c) `1/normalize(...)` có thể chia cho 0 hoặc âm | Chạy (instance PPO 0): dùng [−0.542, 0.338], đúng phải là [0.1, 0.297] | Operator không làm đúng như tên gọi | Cao |
| **C6** | `repairopt.best_insert` | Cùng seed, hai lần chạy cho kết quả khác | `random.random() < epsilon` dùng RNG **toàn cục** của Python (không được seed), trong khi các operator khác dùng `rng` NumPy | Chạy: code cũ × 2 lần → khác nhau từ record 96; cố định `random.seed` → trùng hoàn toàn | Thu dữ liệu GAT, train và eval DSAC không tái lập được | Cao |
| **C7** | `worst_removal.calculate_cost_change` | Chi phí xóa sai ở đầu/cuối route | Dùng chỉ số vòng (`idx ± 1 mod len`), nối khách đầu với khách cuối thay vì với depot | Đọc mã | "Worst" chọn sai order | TB |
| **C8** | `related_removal` | Số lượng và độ liên quan sai | (a) Dùng tham số của `worst_removal`; (b) công thức `1/(dist + same_route + 0.1)` làm order **cùng route** bị coi là **ít** liên quan hơn; (c) tính lại O(n) cho mỗi lần chọn | Đọc mã | Khác mô tả "related = gần theo khoảng cách" của handoff | TB |
| **C9** | `string/route/random/sequence_removal` | Hành vi biên | String xóa vòng qua hai đầu route; `random_route_removal` không làm gì khi chỉ có ≤1 route; `int()` có thể cho 0 order với n nhỏ; sequence có thể dài hơn n | Đọc mã. Chạy: tỷ lệ no-op 0–3/20 tùy action | Bước "không đổi nghiệm" làm nhiễu reward | Thấp |
| **C10** | `solution.CvrptwState` | Không phải validator/objective của contract | `is_feasible` không kiểm tra order thiếu/trùng; `objective()` chỉ cộng arc cost; `initial.py` gán `edge_weight = travel_times` nên objective cũ thực ra là tổng **thời gian** | Changelog §11.2 (3 case chạy); đọc mã `initial.py` | Đã có `routing.py` thay thế, nhưng hai định nghĩa cùng tồn tại dễ gọi nhầm | Cao |
| **C11** | `is_time_feasible`, `routing.evaluate_schedule` | Thời gian chưa theo contract | Bắt đầu tại 0 / `tw[0][0]`; chưa có departure 06:00/08:00, duration `H_r`, ngưỡng overtime 480 phút, hard cap 720 phút; đơn vị đang chuẩn hóa [0,1] | Đọc mã, đối chiếu changelog §5.4–5.6 | Overtime luôn = 0 với dữ liệu sinh; không áp được cho dữ liệu thật | Cao |
| **C12** | `accept/SimulatedAnnealing.__call__` | Hạ nhiệt sai nhịp, sai objective | Cooling nằm chung với quyết định nhận; xác suất tính bằng `state.objective()` (arc cost) thay vì F | Đọc mã | `sacd/env.py` đã tránh bằng `sa_accept` riêng, nhưng baseline roulette vẫn sai | TB |
| **C13** | `ALNS.py`, `runner.py`, `Outcome.py` | Không có baseline chạy được theo contract | `iterate` không có cổng kiểm tra hợp lệ, không có outcome FAILED; `rng = default_rng()` là default argument (chung cho mọi instance); `runner.py` import `core` không tồn tại | Đọc mã; changelog §11.1 | Không có baseline roulette để so với DSAC | Cao |
| **C14** | `initial.nearest_neighbor_tw`; `clarke_wright_tw` | Có thể treo; savings theo thời gian | Vòng `while unvisited` không có điều kiện thoát khi không thêm được khách; CW tính savings bằng `travel_times` | Đọc mã; changelog §11.3 | Treo env khi gặp instance khó | TB |
| **C15** | `alns/__init__` → `Result.py` | Import nặng | Kéo theo matplotlib ngay khi `import alns.vrp` | Chạy | Môi trường bắt buộc có matplotlib; chậm khởi động | Thấp |
| **C16** | mô hình dữ liệu | Chưa theo §5.1–5.5 | Không tách `order_id` / địa điểm, không có `distance_km` và `travel_time_min` có đơn vị, không có vehicle identity | Đọc mã, đối chiếu changelog | Cần cho dữ liệu thật | TB |

---

## 4. Lộ trình theo giai đoạn

Mỗi giai đoạn có tiêu chí xong. Các giai đoạn từ GĐ2 trở đi **làm đổi hành vi ALNS**, nên dữ liệu pretrain GAT và checkpoint DSAC cũ sẽ mất hiệu lực.

> **Cập nhật 07/12/2026: đã làm GĐ2, GĐ3, GĐ3b, GĐ4, GĐ5 trong một đợt (sửa gộp)**, theo `docs/alns.md` v1.8 (mục 6 có bảng chi tiết). Khác với kế hoạch dưới đây:
> - Giữ 6 destroy × 3 repair hiện có (không thêm `high_cbm` / `tight_time_window`), registry 90 action.
> - Không tạo `alns/engine.py`: engine hai giai đoạn nằm ở `alns/vrp/twostage.py`; baseline roulette và `sacd/env.py` dùng chung `OperatorBridge.try_action`, giai đoạn 1 dùng chung `reduce_vehicles` / `stage1_start`.
> - GĐ3b làm bằng cách chia sẵn khách NPP thành phần lũy thừa 2 (D20), không đổi route sang `(node, số thùng)`.
> - Repair chọn vị trí theo Δkm + c_ot·ΔOT + c_s·ΔSPLIT (D21). Sửa thêm: `criticality_repair` (độ rộng cửa sổ, thứ tự chèn, chia cho 0), `worst_removal` (depot hai đầu, p = 3), bỏ `random` toàn cục.
> - GĐ6 (dữ liệu thật) đã có từ phiên khác (`real_instances.py`, pool); nay là dữ liệu mặc định của contract.
> - `runner.py`, `ALNS.py`, `alns4ppo.py` giữ nguyên làm legacy cho PPO.
> - **Còn lại:** GĐ7 (thu dữ liệu GAT, pretrain, train DSAC lại) và quyết định về tuyến ~20 giờ ngày T2/T4 (`docs/alns.md` mục 5).

### GĐ0 — Tách routing vào `alns/` ✅ (05/12/2026)
Xem mục 1.

### GĐ1 — Chốt quyết định (không viết code) — **đã chốt phần lớn ngày 05/12/2026, xem `docs/alns.md`**
Kết quả chốt: không khôi phục v0.3; **6 destroy × 3 repair × 5 degree [0.1–0.5] = 90 action** (giữ bộ operator hiện có, thay cho phương án 45 action bên dưới); xuất phát 06:00; hard cap 720 phút bật; ngưỡng overtime 480 phút; hệ số overtime 0.5 (tạm). Bổ sung cùng ngày: `max_vehicles = 90`, sức chứa giới hạn 15 m³ (kết cấu 16 m³). Còn mở: mô hình thời gian chạy, `R_max`.

**Cập nhật 06/12/2026 (`docs/alns.md` v1.5) — thay một phần các chốt trên:** dữ liệu theo `data-scope-decisions.md`: xe 16 m³, **không giới hạn số xe**, **không có hard cap**, **không có giờ xuất phát chung** (xe tới khách đầu đúng giờ mở; bán lẻ 21:00–06:00, NPP 08:00–17:00), phục vụ 15 + 2 phút/m³, node = (ngày, khách), tốc độ 50/30 km/h. Thuật toán: giảm xe hai giai đoạn (Ropke & Pisinger 2006), chia khách theo thùng chỉ khi bớt được xe.

Bảng phương án ban đầu (giữ để tham chiếu):

| Quyết định | Phương án đề xuất | Ghi chú |
|---|---|---|
| Khôi phục bản v0.3 hay viết lại (C1) | **Thử khôi phục** từ lịch sử phiên bản OneDrive cho 12 file trong changelog v0.3; nếu không có thì viết lại theo lộ trình này | Changelog §11.4: chỉ chép lại `run_baseline_v03.py` là không đủ |
| Portfolio (U11) | **5 destroy × 3 repair × 3 degree = 45** theo handoff: `random`, `worst_cost`, `related`, `high_cbm`, `tight_time_window` × `random_feasible`, `cheapest_feasible`, `regret_2` × `[0.10, 0.20, 0.30]` | Giữ operator legacy dưới dạng tùy chọn của registry nếu muốn ablation |
| Hệ số overtime | Hiện là **0.5** (handoff), trong khi bản v0.3 ghi **0.1** | Chọn một, ghi vào `alns_contract.yaml` |
| Thời gian | Departure (06:00 hay 08:00), ngưỡng overtime 480 phút, hard cap 720 phút bật/tắt, service 20 phút/order là tạm | Changelog §5.6 |
| Đơn vị | km cho khoảng cách, phút cho thời gian; dữ liệu sinh cũng phải theo đơn vị này | Bỏ chuẩn hóa [0,1] |
| Đội xe | Đồng nhất 12 CBM; `max_vehicles` = số xe có sẵn thật (không mặc định = n) | Quyết định này làm repair có thể thất bại thật |
| `R_max` (U12) | 3 lần thử, mỗi lần dùng RNG con khác nhau | |
| LIFO, multi-trip, đội xe không đồng nhất | **Ngoài phạm vi** giai đoạn này | Ghi rõ trong luận văn |

**Xong khi:** `alns_contract.yaml` phản ánh đủ các quyết định trên, và `docs/DECISIONS.md` ghi lý do.

### GĐ2 — Sửa lỗi tái lập và lỗi rõ ràng, chưa đổi API (C6, C4, C5, C7, C8, C9, C14, C15)
- Truyền `rng` vào `best_insert`; bỏ mọi `import random` trong `alns/vrp`.
- `regret_repair`: khởi tạo `best_regret = -inf`; order chỉ có 1 vị trí khả thi được ưu tiên tuyệt đối (regret = +inf), theo quy ước regret-k thông thường.
- `criticality_repair`: tính độ rộng cửa sổ từng order; chèn order quan trọng nhất trước; chặn chia cho 0.
- `worst_removal`: chi phí xóa có tính depot ở hai đầu.
- `related_removal`: dùng tham số riêng; độ liên quan chỉ theo khoảng cách (như handoff) hoặc Shaw đầy đủ, ghi rõ chọn cái nào.
- `nearest_neighbor_tw`: thoát và báo lỗi khi một vòng không thêm được khách nào; CW tính savings theo `edge_weight`.
- `alns/__init__`: import lười `Result` / `Statistics`.

**Xong khi:** chạy collect hai lần cùng seed cho kết quả trùng từng record **mà không cần** `random.seed`; ví dụ C4 cho `[[1, 2]]` hoặc `[[2, 1]]`.

### GĐ3 — Operator theo contract (C2, C3)
- `destroyopt.py`: mọi destroy có chữ ký `destroy(state, rng, count)`; bỏ `get_destroy_params` khỏi đường chạy chính. Thêm `high_cbm_removal`, `tight_time_window_removal`; `worst_cost_removal` tính cả saving của xe khi xóa route chỉ có một order (handoff §8.2).
- `repairopt.py`: `random_feasible_insertion`, `cheapest_feasible_insertion`, `regret_2_insertion`. Không chèn được thì chỉ được mở route mới khi `len(routes) < max_vehicles`; nếu không thì trả `None`.
- Destroy trả về `(partial_state, removal_pool)`; tổng order trong routes + pool phải bằng đúng tập order (changelog §5.1).
- `actions.py`: bắt buộc có `count`; `alns_contract.yaml` đổi thành registry 45 action.

**Xong khi:** mỗi action xóa đúng `count = min(n, max(1, ceil(rho·n)))` order; với `max_vehicles` chặt có ghi nhận được trường hợp repair thất bại; registry id mới.

### GĐ4 — Nghiệm, validator, objective và thời gian trong `alns/vrp` (C10, C11, C16)
- `routing.py`: thời gian theo contract `A_i = B_j + s_j + τ_ji`, `B_i = max(A_i, e_i) ≤ l_i`; giờ xuất phát = giờ mở của khách đầu − thời gian chạy tới đó; duration `H_r` từ lúc xuất phát; `O_r = max(0, H_r − 480)`; không hard cap (alns.md v1.5); khoảng cách và thời gian tách riêng, có đơn vị.
- `solution.py`: `CvrptwState` chỉ giữ `routes` và `unassigned`; `objective()` và `is_feasible()` ủy quyền cho `routing.objective` / `validate_complete`; bỏ trường `edge_weight` (đang mang travel time).
- `instances.py`: dữ liệu sinh theo km/phút; thêm `order_id`, `vehicle_capacity_cbm`, `departure_min`.

**Xong khi:** chỉ còn **một** định nghĩa objective và một validator trong cả repo; ba case thiếu/trùng order ở changelog §11.2 bị từ chối.

### GĐ5 — Engine và baseline (C12, C13)
- `alns/engine.py`: hàm `step(state, action, temperature, rng)` làm đúng một vòng: destroy → repair (tối đa `R_max` lần) → validate → SA (chỉ khi hợp lệ) → reward dùng best **cũ** → cooling một lần. `sacd/env.py` gọi hàm này thay vì tự cài lại logic.
- `SimulatedAnnealing`: tách `accept(delta, T, rng)` và `cool(T)`.
- `Outcome.FAILED` và `RouletteWheel` có trọng số cho failure.
- `runner.py` → `run_baseline.py`: roulette ALNS dùng `engine.step`, nhiều seed, ghi CSV.
- `ALNS.py` / `alns4ppo.py`: giữ nguyên cho PPO cũ, đánh dấu legacy; sửa default `rng`.

**Xong khi:** baseline roulette và `sacd/env.py` dùng chung một hàm step, và cho cùng kết quả khi ép cùng chuỗi action.

### GĐ3b — Tách đơn theo thùng (D10, D11 trong `docs/alns.md`)
*(Thay cho GĐ5b "xe gom" đã hủy ngày 05/12/2026.)*
- `solution.py`: route chứa lần ghé `(order_id, số thùng)`.
- `routing.py`: kiểm tra bảo toàn số thùng; `SPLIT(S)` trong objective với trọng số phân tầng `c_v ≫ c_s ≫ c_d, c_ot`.
- Repair: khách > 16 m³ đã được chia ở bước dựng dữ liệu; trong ALNS chỉ chia khách ≤ 16 m³ theo thùng ở giai đoạn giảm xe, khi việc đó giúp bớt xe; mỗi phần kiểm tra time window riêng (alns.md v1.5, D10).
- Destroy: xóa theo lần ghé, ưu tiên gộp lại các phần của cùng đơn.
- GAT: schema graph v2 (node = lần ghé hoặc thêm feature tách), pretrain lại.
- **Chờ chốt:** `c_s`, thể tích thùng (theo DO hay theo SKU), thời gian phục vụ mỗi lần ghé, `count` đếm theo đơn hay lần ghé.
- Nên làm cùng GĐ3–GĐ4 để chỉ đổi contract một lần.

### GĐ6 — Dữ liệu thật (C16, liên quan R1–R3 trong báo cáo trạng thái)
- Geocode thật (key qua biến môi trường), ma trận khoảng cách (haversine × hệ số vòng, hoặc OSRM), builder `Daily Outbound Report` + `Schedule master` → instance theo contract.

### GĐ7 — Đồng bộ phía sau
- Thu dữ liệu GAT lại, pretrain lại, train DSAC lại (registry, objective và split đều đổi).
- Cập nhật `ALNS_BASELINE_CHANGELOG_v0.3.md` (ghi chú bản v0.3 đã không còn), README, `CLAUDE.md`.

---

## 5. Thứ tự và phụ thuộc

| Giai đoạn | Phụ thuộc | Khối lượng | Đổi hành vi? | Hủy checkpoint cũ? |
|---|---|---|---|---|
| GĐ0 | — | Nhỏ | Không | Không |
| GĐ1 | — | Nhỏ (quyết định) | — | — |
| GĐ2 | GĐ0 | Nhỏ–vừa | Có | Có (dữ liệu GAT) |
| GĐ3 | GĐ1, GĐ2 | Vừa–lớn | Có | Có (registry đổi) |
| GĐ4 | GĐ1 | Vừa | Có | Có (objective đổi) |
| GĐ5 | GĐ3, GĐ4 | Vừa | Có (baseline) | — |
| GĐ6 | GĐ4 | Lớn | — | — |
| GĐ7 | GĐ3–GĐ5 | Vừa (thời gian chạy) | — | — |

GĐ3 và GĐ4 làm song song được nếu GĐ1 đã chốt. Nên gom GĐ2–GĐ4 thành **một lần đổi registry/objective**, để chỉ phải thu dữ liệu và pretrain lại GAT một lần.

## 6. Quyết định cần bạn chốt để bắt đầu GĐ2 (đã trả lời toàn bộ ngày 05/12, xem `docs/alns.md`)

1. Có thử khôi phục bản v0.3 từ lịch sử OneDrive không?
2. Portfolio 45 action theo handoff: đồng ý không? Có giữ operator legacy để ablation không?
3. Hệ số overtime 0.5 hay 0.1; departure 06:00 hay 08:00; hard cap 720 bật hay tắt.
4. `max_vehicles` cho dữ liệu sinh (ví dụ ≈ ceil(tổng CBM / 12) + 1, để repair có thể thất bại thật).
