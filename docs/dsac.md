# DSAC và DSAC-GAT — thiết kế, thay đổi và trạng thái

**Tạo:** 07/12/2026 · **Cập nhật:** 10/12/2026 (mục 10.5–10.6: chạy tiếp lần train bị ngắt, quy trình tune 70.000 bước; mục 10: eval hai cách argmax / stochastic, chọn checkpoint theo % cải thiện, mốc roulette / RAN; trước đó mục 9: reward ΔF/F0, φ 30 chiều, tune entropy, D30: 72 action) · Tài liệu chuẩn cho phần **học tăng cường chọn operator**. Thuật toán ALNS, hàm mục tiêu, dữ liệu: `docs/alns.md` (v1.13). Việc cho phần kết quả: `docs/Todolistreport.md`. Hướng dẫn GAT chi tiết (bản 02/12, một phần đã cũ): `docs/FROZEN_GAT_EXPLAINED_AND_CODING_GUIDE_v1.0.md`.

---

## 0. Đọc nhanh

- DSAC (SAC-Discrete) **thay roulette** trong ALNS: mỗi vòng chọn một trong **72 action** = (destroy, repair, degree) = 6 × 3 × 4 (D30, 08/12/2026; trước đó 90 = 6 × 3 × 5).
- DSAC chỉ làm việc ở **giai đoạn 2** (số xe đã khóa ở N\*, D12). Giai đoạn 1 (giảm xe) chạy roulette, **giống nhau cho mọi phương pháp**, kết quả lưu ở `data/stage1_cache.pkl` (D26).
- Hai chế độ:
  - **standalone**: state = φ, 31 đặc trưng tìm kiếm (12 cơ bản + 5 kết quả vòng trước + 14 tần suất operator, từ 08/12).
  - **frozen_gat** (DSAC-GAT): state = [z ‖ φ], z = 128 chiều từ GAT đã pretrain rồi **đóng băng** (không học tiếp khi train DSAC).
- Khi **đánh giá**, DSAC chạy trong **đúng vòng lặp ALNS của baseline** (`alns/vrp/twostage.lns`), chỉ thay bộ chọn operator (D27). Mọi khác biệt kết quả là do chính sách chọn operator.
- **Trạng thái (07/12/2026):** code chạy được cả hai chế độ (đã chạy thử train ngắn và đánh giá). **Chưa train thật**: dữ liệu GAT và checkpoint DSAC cũ không dùng được nữa (GĐ7, mục 7).

---

## 1. Luồng

```
alns/vrp (contract chung: 72 action, objective v17, dữ liệu thật, cap 720 phút)
   │
   ├─ Giai đoạn 1 (roulette) ──► data/stage1_cache.pkl  (một lần mỗi instance, seed 0)
   │
   ├─ GAT (chỉ chế độ frozen_gat)
   │     python -m GAT.collect   -> GAT/data/gat_records.pkl   (state + nhãn feasible / delta)
   │     python -m GAT.pretrain  -> GAT/checkpoints/gat_v1/
   │
   ├─ Train DSAC
   │     python train.py --mode standalone | frozen_gat   -> logs/<mode>/<run>/model/{best,final}
   │
   └─ Đánh giá trên 8 ngày thật (cùng vòng lặp với baseline)
         python -m sacd.evaluate --mode ... --checkpoint logs/<mode>/<run>/model/best_argmax --seeds 5   (hoặc best_stochastic + --stochastic, mục 10.1)
         -> results/<ngày-giờ>_dsac_<mode>/   (cùng định dạng với baseline)
```

---

## 2. Môi trường train (`sacd/env.py`)

| Thành phần | Thiết kế | Ghi chú |
|---|---|---|
| Một step | Đúng **1 vòng ALNS giai đoạn 2**: action → destroy + repair (`OperatorBridge.try_action`) → kiểm tra → SA nhận / từ chối → cập nhật best → hạ nhiệt 1 lần | |
| Episode | Bắt đầu từ nghiệm giai đoạn 1 của instance (cache), số xe khóa ở N\* (`state.max_routes`) | Repair không được vượt N\*; không xếp hết khách → action **thất bại** |
| Độ dài | `env.horizon` = 100 vòng, hết là terminal | Xem mục 6.1 |
| SA (từ D27, 07/12) | **Giống baseline**: T0 theo Ropke (5% tệ hơn nhận với xác suất 0,5, tính trên nghiệm Clarke–Wright, lưu trong cache giai đoạn 1); làm nguội tự chỉnh c = 0,002^(1/M) (D24) | Trước 07/12: T0 = 0,05·F0, c = 0,97 (khóa `env.sa` đã bỏ) |
| Reward (từ 08/12) | R = scale · [(F(S_t) − F(S_{t+1})) / F0 + β·1(best mới) − λ·1(thất bại)], scale = 100, β = 0,002, λ = 0,002 (`REWARD_ID = dF_over_F0_v1`) | F0 = F của nghiệm giai đoạn 1; 1 đơn vị reward = 1% F0. Trước 08/12: ΔF tuyệt đối, scale 0,01, β = λ = 1. Lý do: mục 9.2 |
| Dữ liệu | Pool `data/pool.json`: 300 train + 40 val sinh từ thư viện HCM; 8 ngày thật chỉ ở test | Node = phần của khách (D20), 22–637 node |

### 2.1. State φ (30 chiều từ 08/12, `sacd/state.py`)

Số chiều = 12 + 5 + |D| + |R| + |K| = 12 + 5 + 6 + 3 + 4 = 30 (31 trước D30) (`phi_dim(registry)`, tên từng chiều: `phi_names(registry)`, lưu trong `agent_config.json`).

| # | Tên | Công thức |
|---|---|---|
| 0 | progress | t / M |
| 1 | temperature | T_t / T0 |
| 2 | current_cost | F(S_t) / F0 |
| 3 | best_cost | F(S_best) / F0 |
| 4 | gap_current_best | (F(S_t) − F(S_best)) / \|F(S_best)\| |
| 5 | recent_gain_rate | tỉ lệ vòng best / better trong 10 vòng gần nhất (**thay `fleet_use` từ 08/12**, mục 9.5) |
| 6 | stagnation | min(số vòng không cải thiện, M) / M |
| 7 | recent_accept_rate | tỷ lệ nhận trong 10 vòng gần nhất |
| 8 | recent_fail_rate | tỷ lệ thất bại trong 10 vòng gần nhất |
| 9 | last_improvement | (F_prev − F_cur) / F0 |
| 10 | instance_size | n / n_ref, n_ref = 500 (07/12: đổi từ 20 vì dữ liệu thật tới ~640 node) |
| 11 | has_history | 0 lúc reset, 1 sau vòng đầu |
| 12–16 | last_best … last_failed | one-hot kết quả vòng trước: best / better / accepted / rejected / failed (cùng quy ước `OpStats`, `twostage.lns`) |
| 17–22 | freq_d_* | tần suất mỗi destroy trong 10 vòng gần nhất |
| 23–25 | freq_r_* | tần suất mỗi repair trong 10 vòng gần nhất |
| 26–29 | freq_k_* | tần suất mỗi degree (0.1 / 0.2 / 0.3 / 0.4) trong 10 vòng gần nhất |

Env (train) và `PolicySelector` (đánh giá) dựng φ bằng cùng hàm: env tự phân loại kết quả bằng `state.classify`, còn `twostage.lns` truyền `result` và `k` trong `info` của `selector.update` (thêm 08/12, roulette bỏ qua).

**Mask** (`build_mask`): chỉ chặn action không thực thi được về cấu trúc (số lần ghé cần xóa > số đang có; xóa theo route khi không còn route). Không thử repair trước. Với giai đoạn 2 trên dữ liệu thật, gần như mọi action đều hợp lệ.

### 2.2. Agent (`sacd/agent/sacd.py`, `sacd/model.py`)

- Policy và 2 critic là MLP 2 lớp ẩn 256; logit của action bị mask = −1e9.
- Entropy mục tiêu = ratio · log(72); α tự học. **ratio = 0,3 (chốt 11/12/2026)** sau khi tune {0,3; 0,5; 0,7; 0,98} trên 40 instance val: báo cáo đầy đủ ở `docs/tunetargetentropy.md`. Vẫn ghi đè được bằng `train.py --target_entropy_ratio`. Thư mục log có hậu tố `-te<ratio>`; tensorboard có `stats/entropy_ratio` = entropy / log|A| để so trực tiếp với ratio.
- Replay 100.000, batch 128, γ = 0,99, soft update τ = 0,005, 2.000 bước đầu chọn ngẫu nhiên trong mask.
- Checkpoint lưu `agent_config.json` gồm `registry_id`, `objective_id`, `obs_dim`, `mode`, `encoder_artifact_id`, và từ 08/12 thêm `reward_id`, `reward`, `phi_names`, `target_entropy_ratio`, `target_entropy`; **loader từ chối** checkpoint làm với registry / objective / GAT / reward / φ khác. Checkpoint trước 08/12 (φ 12 chiều) không nạp được nữa.
- Eval trên val (từ 10/12, mục 10): chạy cả argmax và stochastic; chỉ số = % cải thiện trung bình so với F0; lưu `model/best_argmax/`, `model/best_stochastic/`, `model/final/`; kèm mốc roulette / RAN (`val_reference.csv`, `eval_instances.csv`). `agent_config.json` ghi `best_eval_improvement_pct` của từng cách.

---

## 3. GAT đóng băng (chế độ frozen_gat)

| Thành phần | Thiết kế |
|---|---|
| Graph | Đồ thị **thưa** trên các node (depot + phần của khách) của nghiệm hiện tại, schema `routing_graph_v2_sparse` (alns.md v1.19): cạnh = self-loop, k-NN 16 theo km, depot ↔ khách, cùng khách, cùng site (D28), cung route hai chiều; ~20–28 cạnh / node |
| Node (20) | is_depot; dx, dy / L_ref; m³ / 16; mở cửa, độ rộng cửa sổ, phục vụ / H_ref; giờ bắt đầu, chờ, slack / H_ref; vị trí trong route; kích thước, tải route; tải cộng dồn; thời lượng route; **số xe ghé khách − 1 (SPLIT); overtime route; khoảng còn tới cap 720; là phần (D20); site nhiều mã (D28)** |
| Cạnh (9) | khoảng cách / L_ref; thời gian / H_ref; là k-NN; là cung thuận / ngược trong route; tự nối; **cùng khách; cùng site; cùng route**. `edge_index[:, e]` = (gửi j, nhận i), `edge_attr[e]` = cạnh j → i |
| Thang (07/12) | **L_ref = 30 km, H_ref = 1.440 phút** (trước: 1,0 và giờ đóng cửa depot, hợp với dữ liệu sinh [0,1]) |
| Encoder | GATv2 **thưa** (edge list) viết bằng PyTorch thuần, 2 lớp, 4 head, ẩn 64; readout [mean ‖ max ‖ depot] → **z 128 chiều**. Ngày 23/09 (N = 638): 19 ms / lần embed trên CPU |
| Pretrain (`GAT/pretrain.py`) | Hai đầu phụ theo action: dự đoán **feasible** (BCE) và **delta tương đối (F(S) − F(S')) / F(S)** (Huber, chỉ trên record feasible); mỗi mẫu là một state + mọi action đã thử, batch theo tổng số node; chọn checkpoint theo val loss |
| Thu dữ liệu (`GAT/collect.py`) | Từ nghiệm giai đoạn 1 (cùng cache), chạy giai đoạn 2 của baseline roulette (`twostage.lns`, SA D27, tắt `no_improve`); ở mỗi độ sâu 0, 100, 1.000, 5.000, 15.000 vòng lấy 4 incumbent làm state, thử 6 action trên bản sao (RNG riêng) để lấy nhãn. Chỉ pool train/val |
| Đóng băng | `FrozenGraphEncoder` chạy `no_grad`; `assert_encoder_excluded` bảo đảm tham số GAT không nằm trong optimizer của SAC; loader so `contract_id` |
| Nối với DSAC | z chuẩn hóa (z − mean) / std theo state train (`z_normalizer.json`) cho cùng thang với phi; z cache theo incumbent, chỉ embed lại khi nghiệm đổi |

---

## 4. Đánh giá (D27, 07/12/2026)

- `sacd/selector.py` — `PolicySelector`: bộ chọn operator có cùng giao diện với roulette (`pick(rng, view)`, `update(d, r, outcome, info)`). Nó dựng φ (và z) từ nghiệm hiện tại của vòng lặp, áp mask, chọn action argmax (hoặc lấy mẫu nếu `--stochastic`). Dùng checkpoint `best_argmax` khi chạy argmax, `best_stochastic` khi chạy `--stochastic` (mục 10.1).
- Baseline RAN (`twostage --selector random`, mục 10.4) chạy cùng vòng lặp, cùng đầu ra; so sánh ba bộ chọn RAN / roulette / DSAC.
- `sacd/evaluate.py`: đọc policy từ checkpoint (kiểm tra registry, objective, obs_dim, GAT), chạy `twostage.solve(..., selector=PolicySelector)` trên 8 ngày thật, ghi `results/<ngày-giờ>_dsac_<mode>/` với `method = dsac_standalone` hoặc `dsac_gat`, kèm `checkpoint.json`.
- **Giống baseline:** nghiệm giai đoạn 1 (cache), T0, làm nguội, dừng sớm (`no_improve` 5.000, tùy chọn `time_limit_sec`), số vòng tối đa (25.000), kiểm tra `valid`, trace hội tụ, thống kê operator.
- **So sánh:** `python plot_results.py --run_dir results/<baseline> results/<dsac>`; ghép `summary.csv` theo (instance, seed). Cùng seed thì cùng điểm xuất phát.
- `SearchContext` trong bộ chọn dùng M = số vòng tối đa của lần đánh giá, nên φ[0] (t / M), φ[1] (T / T0), φ[6] (không cải thiện / M) cùng thang với lúc train.

---

## 5. Lệnh

```bash
# từ thư mục SAC-ALNS
python -m alns.vrp.twostage --stage1_cache data/stage1_cache.pkl --workers 3   # giai đoạn 1 cho cả pool, song song (nên chạy trước)

python -m GAT.collect  --config GAT/config.yaml                     # chỉ cho frozen_gat
python -m GAT.pretrain --config GAT/config.yaml

python train.py --mode standalone --seed 0
python train.py --mode standalone --seed 0 --target_entropy_ratio 0.5 --num_steps 70000   # tune entropy (mục 9.1, 10.6)
python train.py --resume_run logs/standalone/<run>                                  # chạy tiếp lần train bị ngắt (mục 10.5)
python train.py --mode frozen_gat --seed 0 --gat_checkpoint GAT/checkpoints/gat_v2

python -m alns.vrp.twostage --seeds 5 --selector random --name ran            # baseline RAN trên 8 ngày (mục 10.4)

python -m sacd.evaluate --mode standalone --checkpoint logs/standalone/<run>/model/best_argmax --seeds 5
python -m sacd.evaluate --mode standalone --checkpoint logs/standalone/<run>/model/best_stochastic --stochastic --seeds 5
python -m sacd.evaluate --mode frozen_gat --checkpoint logs/frozen_gat/<run>/model/best_argmax --seeds 5
python -m sacd.evaluate --mode standalone --checkpoint <...>/best_argmax --seeds 2 --seed_start 3   # chạy bù / chia seed 3, 4
```

---

## 6. Vấn đề còn mở và rủi ro

### 6.1. Độ dài episode khi train và khi đánh giá
Train: 100 vòng / episode. Đánh giá: tới 25.000 vòng (như baseline). **Quyết định 08/12:** chỉ dùng làm nguội theo tỉ lệ tiến độ (D24), **không** thêm DSAC-Hybrid / GRLOS-M; train horizon 1.000 để mở (làm nếu kết quả đánh giá cho thấy lệch). Phân tích lợi và hại: mục 9.3.

### 6.2. Kích thước graph cho GAT
Đã xử lý từ v1.19: graph thưa (k-NN 16 + depot + cùng khách / site + cung route), ~20 cạnh mỗi node; graph 637 node còn 0,45 MB cạnh, embed 19 ms, batch 32 forward + backward 1,4 s trên CPU (`docs/changes_2026-12-08.md` mục 9).

### 6.3. SA khi thu dữ liệu GAT
Đã xử lý: từ v1.16 dùng SA của D27; từ v1.21 quỹ đạo thu chính là giai đoạn 2 của baseline roulette. Cần ghi trong báo cáo: z được học trên state của roulette (độ sâu 0–15.000 vòng), không phải state do DSAC tạo ra.

### 6.4. Reward và tham số SAC chưa tune
Từ 08/12 reward đã chuẩn hóa theo F0 (mục 9.2), nên ngày nhỏ (F ~600) và ngày lớn (F ~4.000–8.000) cùng thang. β, λ, scale, lr vẫn là giá trị khởi điểm; target entropy ratio cần tune (mục 9.1).

### 6.5. Mask gần như luôn toàn True
Vì không có thử repair trước, mask không giúp tránh action thất bại. Thất bại được học qua phạt λ và, từ 08/12, qua φ (kết quả vòng trước, tỉ lệ thất bại gần đây, tần suất degree). Tỉ lệ thất bại tập trung ở degree lớn: xem `docs/improve.md`.

---

## 7. Việc phải làm (GĐ7)

1. Mục 6.1 đã chốt (08/12): làm nguội theo tỉ lệ, không hybrid; horizon 1.000 để mở.
2. `python -m alns.vrp.twostage --stage1_cache data/stage1_cache.pkl --workers <số nhân - 1>` cho cả pool.
3. Standalone: train (tune entropy 0,3 / 0,5 / 0,7 / 0,98, mỗi giá trị 70.000 bước, mục 10.6; cấu hình chọn được train 100.000 bước × 3 seed, dùng `--resume_run` nếu bị ngắt) → chọn cách argmax / stochastic và checkpoint theo **val** (mục 10.1) → `sacd.evaluate` trên 8 ngày, 5 seed. Chạy thêm baseline RAN trên 8 ngày (mục 10.4).
4. Frozen GAT: đo bộ nhớ (6.2) → collect → pretrain → train → evaluate.
5. So với baseline theo `docs/Todolistreport.md` mục A.

---

## 8. Lịch sử thay đổi liên quan DSAC / GAT

| Ngày | Thay đổi |
|---|---|
| trước 06/12/2026 | Viết lại `sacd/` cho ALNS: env 1 step = 1 vòng ALNS, state φ 12 chiều, mask, MultiStepMemory với discount theo transition; hai chế độ standalone / frozen_gat; tạo package `GAT/` (GATv2 dày, đầu phụ feasible / delta, `FrozenGraphEncoder`) |
| 06/12/2026 | Routing (schedule, objective, action) chuyển vào `alns/vrp`; GAT và sacd import từ đó |
| 07/12/2026 | Đợt sửa gộp ALNS (`docs/alns.md` v1.8): 90 action; objective v17 (bỏ phạt xe, thêm SPLIT); DSAC chỉ ở giai đoạn 2, bắt đầu từ nghiệm giai đoạn 1 (cache dùng chung); dữ liệu thật mặc định; `n_ref` 20 → 500; GAT `L_ref` 1 → 30 km, `H_ref` → 1.440 phút; checkpoint DSAC lưu `objective_id`, GAT so khớp đủ trọng số objective |
| 07/12/2026 | Sửa lỗi env đọc cache giai đoạn 1 khi thêm cap 720 phút (thiếu khối `data`): env nhận thêm `data_cfg` |
| 07/12/2026 | **D27**: `sacd/selector.py` + `sacd/evaluate.py` — DSAC đánh giá trong cùng vòng lặp `lns` với baseline; env train dùng cùng SA với baseline (T0 Ropke, làm nguội tự chỉnh); bỏ `env.sa`; xóa `sacd/agent/shared_sacd.py` và các file chuyển tiếp trong `GAT/` |
| 11/12/2026 | `sacd.evaluate --seed_start` (như `twostage`): chạy seed `seed_start .. seed_start+seeds-1`, dùng để chạy bù seed thiếu hoặc chia seed ra nhiều terminal; mặc định 0 nên lệnh cũ không đổi |
| 11/12/2026 | **Chốt target entropy ratio = 0,3** (`config/sacd.yaml`), báo cáo `docs/tunetargetentropy.md`: 0,3 tốt nhất ở cả argmax (TB 35k–65k 20,37%) và stochastic (20,24%), hơn 0,5 / 0,7 có ý nghĩa khi lấy mẫu; 0,98 làm α tăng tới 264, critic phân kỳ, không hơn chọn ngẫu nhiên |
| 10/12/2026 | Mục 10.5–10.6: `train.py --resume_run` chạy tiếp thật sự (bộ đếm, best, replay buffer `replay.npz`, cắt log trùng, tensorboard `purge_step`); `model/final` lưu sau mỗi eval kèm buffer; quy trình tune 70.000 bước (lần te0.3 đêm 09–10/12 bị máy tắt ở bước ~70.000 được dùng luôn). `--resume` cũ giữ nguyên nghĩa: chỉ nạp trọng số, train mới |
| 10/12/2026 | Mục 10: eval val theo cả argmax và stochastic, checkpoint `best_argmax` / `best_stochastic` (bỏ `best`); chọn checkpoint theo % cải thiện trung bình (thay F trung bình); mốc roulette / RAN trên val (`sacd/reference.py`, `val_reference.csv`, `eval_instances.csv`); baseline RAN (`twostage.RandomSelector`, `--selector random`); `sac.eval_modes` |
| 08/12/2026 | D30 (`docs/alns.md` v1.17): bỏ degree 0.5 → 72 action, φ 31 → 30 chiều; checkpoint làm với 90 action bị từ chối |
| 08/12/2026 | (sau D28/D29 của `docs/alns.md` v1.14–1.15) Xét `dsac_suggest.md` (mục 9): reward ΔF/F0 (`REWARD_ID dF_over_F0_v1`, scale 100, β = λ = 0,002); φ 12 → 31 chiều (bỏ fleet_use, thêm recent_gain_rate, kết quả vòng trước, tần suất operator); `--target_entropy_ratio` + `stats/entropy_ratio`; checkpoint lưu / kiểm tra `reward_id`, `phi_names`; `twostage.lns` truyền `result`, `k` cho bộ chọn; `build_stage1_cache(..., workers)` + `--workers`; `environment.yml` / `requirements.txt` đã có pandas. Thực nghiệm degree: `docs/improve.md`. Checkpoint cũ không dùng được |

---

## 9. Xét các gợi ý trong `docs/dsac_suggest.md` (08/12/2026)

`dsac_suggest.md` do Claude Code viết. Bảng dưới ghi quyết định cho từng gợi ý; phần sau giải thích.

| # | Gợi ý | Quyết định | Code |
|---|---|---|---|
| 1 | Tune target entropy {0,3; 0,5; 0,7; 0,98} | **Làm; chốt 0,3 (11/12, `docs/tunetargetentropy.md`)** | `--target_entropy_ratio`, log `-te<ratio>`, `stats/entropy_ratio` |
| 2 | Reward ΔF/F0 | **Làm** | `sacd/env.py`, `config/sacd.yaml`, `REWARD_ID` |
| 3 | Horizon mismatch: Hybrid / GRLOS-M | **Không** thêm hybrid; chỉ làm nguội theo tỉ lệ; horizon 1.000 để mở | — |
| 4 | Factorized policy π(d)π(r\|d)π(k\|d,r) | **Không** làm lúc này (chi phí > lợi ích, 9.4) | — |
| 5 | Cải thiện φ | **Làm**: thay φ[5], thêm kết quả vòng trước và tần suất operator | `sacd/state.py`, `selector.py`, `twostage.lns` |
| 6 | Mask không đáng đầu tư | Đồng ý; **thu hẹp degree: đã áp dụng (D30)**, bằng chứng ở `docs/improve.md` | `alns_contract.yaml` |
| 7 | Baseline RAN | **Làm (10/12, mục 10.4)** | `twostage.RandomSelector`, `--selector random`, mốc val `sacd/reference.py` |
| 8 | Kế hoạch tune 40 val, đợt A–F | **Bỏ qua** | — |
| 9 | Trở ngại thực tế | **Làm**: thêm pandas vào môi trường, chạy giai đoạn 1 song song | `environment.yml`, `requirements.txt`, `--workers` |

### 9.1. Target entropy
SAC-Discrete (Christodoulou 2019) đặt entropy mục tiêu = 0,98 · log|A|. Với |A| = 90 (72 sau D30), mục tiêu này bằng 98% entropy của phân phối đều, nên α được đẩy lên tới khi policy gần như chọn đều 90 action. Khi đó DSAC khó khác roulette / ngẫu nhiên. Nhiều nghiên cứu sau (ví dụ Xu et al. 2021, *Target Entropy Annealing for Discrete SAC*) báo cáo 0,98 quá cao với không gian action rời rạc. Chưa có số liệu của mình nên **giữ mặc định 0,98** trong config và tune bằng cờ dòng lệnh:

```bash
python train.py --mode standalone --seed 0 --target_entropy_ratio 0.3
python train.py --mode standalone --seed 0 --target_entropy_ratio 0.5
python train.py --mode standalone --seed 0 --target_entropy_ratio 0.7
python train.py --mode standalone --seed 0 --target_entropy_ratio 0.98
```

Đọc kết quả: tensorboard `stats/entropy_ratio` phải hội tụ gần ratio; chọn ratio theo `Eval` (mean best cost trên val). Ratio được lưu trong `agent_config.json`.

### 9.2. Reward chuẩn hóa theo F0
Trước: R = 0,01 · ΔF. F0 của các ngày chênh nhau cả bậc (sau D28: ngày 19 F0 ≈ 689; ngày 23 F0 ≈ 4.557), nên cùng một cải thiện 1% cho reward chênh ~6,6 lần, và các instance lớn chi phối gradient của critic. Sau: R = 100 · [ΔF/F0 + 0,002·1(best mới) − 0,002·1(thất bại)], tức 1 đơn vị reward = 1% F0 trên mọi ngày. Cùng thang với φ[2], φ[3], φ[9] vốn đã chia cho F0.

Chọn số: chạy 300 vòng action ngẫu nhiên (code sau D28), |ΔF/F0| khác 0 có trung vị 0,49% / p90 2,6% / p99 3,1% (ngày 19) và 0,71% / 2,7% / 6,7% (ngày 23) → với scale 100, reward mỗi vòng cỡ 0,5–7, không cần clip. β = λ = 0,002 ≈ giá trị cũ (1 đơn vị F = 0,15% F0 ở ngày 19). Đổi công thức thì đổi `REWARD_ID`; checkpoint cũ bị từ chối.

### 9.3. Chỉ làm nguội theo tỉ lệ (không hybrid): lợi và hại
Làm nguội tự chỉnh (D24) đặt c = 0,002^(1/M): train M = 100 → c ≈ 0,9397; đánh giá M = 25.000 → c ≈ 0,99975. Ở cùng tiến độ t/M, T/T0 giống hệt nhau.

**Lợi**
- φ[0] (t/M) và φ[1] (T/T0) có cùng quan hệ khi train và khi đánh giá: ở 30% tiến độ thì SA đang "nóng" như nhau. Pha tìm kiếm (khám phá → khai thác) mà agent nhìn thấy là nhất quán.
- Không thêm thành phần nào: DSAC chỉ khác baseline ở bộ chọn operator (D27), so sánh sạch, dễ viết báo cáo.
- Train rẻ: episode 100 vòng, nên mỗi lần train đi qua rất nhiều instance khác nhau (300 train).

**Hại / giới hạn**
- *Động học mỗi bước khác nhau.* Train: nhiệt độ giảm 6% mỗi vòng, nên vài action liên tiếp đã đổi hẳn chế độ nhận nghiệm. Đánh giá: giảm 0,025% mỗi vòng. Critic học Q với γ = 0,99 (tầm nhìn ~100 bước = cả episode lúc train), nhưng lúc đánh giá 100 bước chỉ là 0,4% lần chạy. Q-value vì thế ước lượng hậu quả "dài hạn" theo động học của episode ngắn.
- *φ[6] stagnation = số vòng không cải thiện / M.* Lúc đánh giá, 500 vòng không cải thiện chỉ là 0,02; lúc train 0,02 tương ứng 2 vòng. Agent đánh giá thấp mức "kẹt" khi chạy dài. Làm nguội theo tỉ lệ không sửa được chỗ này.
- *Vùng giá trị chưa thấy (out-of-distribution).* Đo trên code sau D28: sau 100 vòng (action ngẫu nhiên, 5 episode) F_best/F0 là 0,88 (ngày 18), 0,88 (ngày 19), 0,78 (ngày 22), 0,93 (ngày 24). Roulette chạy 5.000 vòng xuống 0,74 / 0,86 / 0,66 / 0,85 (trung bình 3 seed). φ[2], φ[3] lúc đánh giá vì vậy rơi vào vùng agent chưa từng gặp khi train, rõ nhất ở ngày 18 và 22.
- *Dừng sớm* (`no_improve` 5.000) làm lần đánh giá kết thúc trước M, nên φ[0] ít khi tới 1. Không nghiêm trọng vì cùng điều kiện cho mọi phương pháp.

**Kết luận.** Lợi ích chính (pha SA nhất quán, so sánh sạch) đủ quan trọng để giữ; hai hại còn lại (φ[6] theo M, vùng F/F0 chưa thấy) không được hybrid giải quyết triệt để, vì hybrid chỉ đổi người chọn operator ở pha cuối. Vì vậy **không thêm DSAC-Hybrid / GRLOS-M**. Train horizon 1.000 (c ≈ 0,9938) giảm cả hai hại, nhưng tốn gấp 10 lần mỗi episode: **để mở**, chỉ làm nếu kết quả đánh giá DSAC kém rõ ở ngân sách dài so với ngân sách ngắn. Ghi hai hại trên vào phần giới hạn của báo cáo (`docs/Todolistreport.md` mục C).

### 9.4. Factorized policy: chi phí nếu đổi kiến trúc
Hiện tại: một softmax 90 logit, critic Q(s,·) 90 đầu ra, V(s) = Σ_a π(a)[Q(s,a) − α log π(a)] tính đúng trên 90 action.

| Hạng mục | Chi phí khi đổi sang π(d)π(r\|d)π(k\|d,r) |
|---|---|
| Tính toán | Không đáng kể: 6 + 18 + 90 = 114 đầu ra so với 90 |
| Critic | Nếu giữ critic chung 90 đầu ra thì vẫn phải dựng π(a) chung cho cả 90 action, nên factorize **không lợi gì** ở critic. Nếu factorize cả critic (Q theo từng tầng, kiểu Branching / autoregressive Q) thì phải thiết kế target cho từng tầng, thêm loss, dễ sai |
| Entropy | H = H(d) + E[H(r\|d)] + E[H(k\|d,r)]. Một α với mục tiêu chung, hoặc 3 α với 3 mục tiêu (log 6, log 3, log 5). Cách sau thêm 2 siêu tham số, lưới tune ở 9.1 nhân lên (4 → tới 64 tổ hợp) |
| Mask | Phải đổi mask chung thành mask có điều kiện theo tầng (d hợp lệ nếu còn (r, k) hợp lệ, …) |
| Code | `sacd/model.py`, `sacd/agent/sacd.py` (policy / critic / entropy loss), `selector.py`, định dạng checkpoint; ước ~200–300 dòng sửa + kiểm thử |
| Thực nghiệm | Mọi run trước đó không so được; cần ít nhất một đợt train lại để kiểm chứng |

Lợi ích: chia sẻ thông tin giữa các action cùng destroy. Lợi ích này lớn khi |A| hàng trăm – hàng nghìn. Với |A| = 90 và 100.000 bước train, mỗi action được thử trung bình ~1.100 lần, softmax chung học được. **Kết luận: không làm** (sau D30 |A| = 72, càng nhỏ, kết luận không đổi). Phần "agent không biết vừa làm gì" đã được giải quyết rẻ hơn bằng φ mới (9.5). Ghi là hướng phát triển.

### 9.5. φ mới (đã làm)
- **Bỏ φ[5] fleet_use = số xe / N\*.** Ở giai đoạn 2 số xe khóa ở N\* và chỉ giảm khi một route rỗng, nên φ[5] gần như luôn = 1, không mang thông tin. Thay bằng **recent_gain_rate** (tỉ lệ vòng best / better trong 10 vòng gần nhất).
- **Thêm 5 chiều one-hot kết quả vòng trước** (best / better / accepted / rejected / failed).
- **Thêm 14 chiều tần suất** destroy / repair / degree trong 10 vòng gần nhất.

φ: 12 → 31 chiều (frozen_gat: 140 → 159); sau D30 là 30 chiều (frozen_gat: 158). Bảng ở mục 2.1. Env và `PolicySelector` dùng chung `build_phi`; `twostage.lns` truyền thêm `result`, `k` cho bộ chọn. Đã kiểm: thay đổi không ảnh hưởng baseline roulette (ngày 19, 1.500 vòng, seed 0: F = 592,77 trước và sau khi sửa, trên code trước D28); trên code sau D28/D29: train ngắn, `--resume`, `sacd.evaluate` chạy được.

### 9.6. Mask và thu hẹp degree
Đồng ý không làm mask (mask chỉ có ích khi chặn được action chắc chắn thất bại, mà muốn biết thì phải thử repair trước, tốn bằng chính action đó). Số đo của mình (8 ngày × 3 seed × 5.000 vòng, code sau D28): thất bại trung bình 5,5% ở degree 0,1 và 11,5% ở 0,5. Thất bại cao tập trung ở ngày 19 (32% ở degree 0,5) và ngày 23 (~41–43%, vì 0,2–0,5 cùng xóa 100). Thu hẹp degree xuống {0,1 … 0,4}: **đã áp dụng 08/12 (D30)**, bằng chứng và cách viết báo cáo ở **`docs/improve.md` mục 1**. Tóm tắt: degree 0,5 trùng với 0,4 trên 42% instance train của pool mới (52% ở pool cũ; do trần 100, D19), tốn gấp 3 lần mỗi vòng so với 0,1, và A/B (code sau D28) không cho thấy bỏ nó làm xấu kết quả (Wilcoxon p = 0,48, nhanh hơn 10%).

### 9.7, 9.8
RAN: đã làm 10/12 (mục 10.4). Kế hoạch tune 40 instance val: bỏ qua (xem bảng đầu mục).

### 9.9. Trở ngại thực tế (đã làm)
- `environment.yml` đã có torch, tensorboard nhưng **thiếu pandas** (dùng trong `real_instances.py`, `plot_results.py`); `requirements.txt` còn ghi numpy 1.17 / torch 1.7. Cả hai đã được sửa cùng ngày (alns.md v1.15).
- **Thời gian giai đoạn 1** (đo lại 08/12 với code sau D28/D29, cap 720 phút, D25; máy chủ Linux 2 nhân):

| Ngày | Node | N0 → N\* (lb) | Vòng | Dừng vì | Giây |
|---|---|---|---|---|---|
| 17.09 | 152 | 18 → 17 (16) | 2.003 | tau | 57 |
| 18.09 | 140 | 16 → 14 (14) | 2 | lb | 0,1 |
| 19.09 | 83 | 9 → 8 (8) | 2 | lb | 0,02 |
| 21.09 | 538 | 27 → 25 (15) | 2.012 | tau | 119 |
| 22.09 | 121 | 16 → 15 (14) | 2.007 | tau | 45 |
| 23.09 | 637 | 34 → 32 (24) | 2.079 | tau | 154 |
| 24.09 | 145 | 18 → 17 (16) | 2.003 | tau | 42 |
| 25.09 | 228 | 30 → 27 (26) | 2.011 | tau | 119 |

  Giai đoạn 1 dừng sau ~2.000 vòng (tau, D25), không đốt Φ = 25.000 vòng. Số "~420 s cho instance 90 node" trong gợi ý là số đo trước D25 hoặc trên máy chậm hơn. Phần lớn thời gian là lần thử bỏ xe cuối cùng (thất bại, chạy hết tau = 2.000 vòng).
- Chi phí thật nằm ở **cache cho pool 340 instance** trước khi train. Đã thêm `--workers N`: chạy song song nhiều instance, mỗi instance vẫn seed 0 nên kết quả **giống hệt** chạy tuần tự (đã kiểm trên pool thử 13 instance: cùng routes, 45 s → 30 s với 2 tiến trình). Vẫn ghi dần và bỏ qua instance đã có, nên tắt máy giữa chừng thì chạy lại tiếp được.

---

## 10. Đánh giá trong lúc train: hai cách chọn action, chỉ số % cải thiện, mốc roulette / RAN (09/12/2026)

Bốn thay đổi này làm **trước lần train thật đầu tiên**, để checkpoint được chọn đúng tiêu chí và mỗi lần eval đều thấy DSAC đang hơn hay kém baseline. Chúng không đổi env, reward, state hay mạng, nên không ảnh hưởng việc học, chỉ đổi cách đo và cách lưu checkpoint. Code: `sacd/agent/base.py` (`evaluate`), `sacd/agent/sacd.py` (`act_eval`), `sacd/reference.py` (mới), `alns/vrp/twostage.py` (`RandomSelector`, `--selector`), `config/sacd.yaml` (`sac.eval_modes`).

### 10.1. Hai cách chọn action khi đánh giá, hai checkpoint `best_argmax` và `best_stochastic`

**Hai cách là gì.** Policy cho ra một phân phối xác suất π(a | s) trên 72 action.
- *argmax*: luôn chọn action có xác suất cao nhất. Cùng state thì cùng action; phần ngẫu nhiên chỉ còn ở ALNS (khách bị xóa, SA).
- *stochastic*: rút một action theo π. Action được xác suất 0,4 thì được chọn 40% số lần.

**Vì sao phải đo cả hai.**
- Lúc train, DSAC luôn **lấy mẫu** (SAC học một policy có entropy, cố ý không dồn hết vào một action). Argmax là hành vi khác với lúc học.
- Lúc đánh giá thật, ALNS chạy tới 25.000 vòng. Argmax dễ lặp mãi một toán tử và mất đa dạng hóa: ở bản train thử 2.500 bước, policy chọn degree 0,1 ở ~94% số vòng, gần như chỉ string + regret, và hai seed kẹt cùng nghiệm từ vòng 300–700. Stochastic giữ được đa dạng, gần cách roulette vận hành (roulette cũng rút ngẫu nhiên theo trọng số).
- Cách nào tốt hơn phụ thuộc target entropy: ratio cao → π phẳng → stochastic gần chọn bừa; ratio thấp → π nhọn → hai cách gần nhau. Vì vậy không chốt trước được.

**Vì sao phải có hai checkpoint.** Trước đây checkpoint `best` được chọn theo kết quả argmax. Nếu cuối cùng báo cáo bằng stochastic thì checkpoint đó được chọn theo tiêu chí khác với cách dùng nó, và vì chỉ giữ `best` và `final` nên không thể chọn lại sau khi train xong. Giờ mỗi lần eval chạy **cả hai cách** trên cùng 40 instance val, mỗi cách giữ checkpoint tốt nhất của riêng nó: `model/best_argmax/`, `model/best_stochastic/` (và `model/final/`). Không cần train lại để đổi cách.

**Cách hoạt động.** `evaluate()` lặp qua `sac.eval_modes` (mặc định `[argmax, stochastic]`). Với instance val thứ i: seed env = 10.000 + i ở mọi lần eval và cả hai cách, nên phần ngẫu nhiên của ALNS giống nhau; chế độ stochastic rút action bằng `torch.Generator` riêng cùng seed (`SacdAgent.act_eval`), không đụng RNG toàn cục của torch, nên đo stochastic không làm thay đổi quá trình train.

**Quy tắc báo cáo (chốt trước khi nhìn test).** Sau khi train, so `argmax_improvement_pct` và `stochastic_improvement_pct` tốt nhất trong `eval.csv` (tập **val**). Cách cao hơn là cách báo cáo chính trên 8 ngày test, dùng checkpoint tương ứng (`sacd.evaluate` thêm `--stochastic` nếu chọn stochastic); cách còn lại đưa vào phụ lục. Không chọn theo kết quả test.

**Chi phí.** Mỗi lần eval chạy 40 × 100 vòng × 2 cách (gấp đôi trước). Với `eval_interval` 5.000 và 100.000 bước là 20 lần eval, thêm khoảng 15–20 phút mỗi lần train. Muốn bớt thì để `eval_modes: [argmax]` hoặc tăng `eval_interval`.

### 10.2. Chỉ số chọn checkpoint: % cải thiện trung bình thay cho F trung bình

**Trước:** checkpoint `best` = F_best trung bình tuyệt đối trên 40 instance val, thấp nhất.
**Vấn đề:** F0 của 40 instance val chênh nhau ~6,5 lần (562 đến 3.662; 93–610 node). Trung bình tuyệt đối gần như chỉ phản ánh vài instance lớn: giảm 1% ở instance F0 = 3.662 (−37) "nặng" bằng giảm 6,5% ở instance F0 = 562. Checkpoint được chọn vì thế thiên về instance lớn, trong khi reward lúc train đã chuẩn hóa theo F0 (mục 9.2), tức coi mọi instance như nhau.
**Sau:** chỉ số = **% cải thiện trung bình** = mean_i 100 · (F0_i − F_best_i) / F0_i, F0 = F của nghiệm giai đoạn 1; **càng cao càng tốt**. Cùng thang với reward (ΔF/F0) và với cột `improvement_pct` của baseline, nên mọi instance có trọng số như nhau. F trung bình tuyệt đối vẫn được ghi (`*_mean_best_cost`) để tham khảo.

### 10.3. Mốc roulette trong mỗi lần eval

**Vấn đề:** eval chỉ cho số của DSAC; không biết roulette đạt bao nhiêu trên cùng instance, cùng 100 vòng, nên không biết DSAC đang hơn hay kém baseline cho tới khi chạy `sacd.evaluate` trên 8 ngày thật.
**Cách hoạt động** (`sacd/reference.py`, `val_reference`): lần eval đầu tiên, với mỗi instance val, chạy **đúng vòng lặp ALNS của baseline** (`twostage.solve`) với cùng điều kiện như một episode eval của DSAC: cùng nghiệm giai đoạn 1 (cache) và T0, M = 100 vòng, làm nguội tự chỉnh theo M (D24), tắt dừng sớm và giới hạn thời gian, seed 10.000 + i. Kết quả lưu `<log_dir>/val_reference.csv` (F0, roulette, random cho từng instance), chỉ tính **một lần** mỗi lần train (không phụ thuộc DSAC; khoảng 1–3 phút).
**Ghi lại mỗi lần eval** (`eval.csv`, tensorboard `eval_<cách>/...`, và màn hình):
- `gap_vs_roulette_pct` = mean_i 100 · (F_DSAC,i − F_roulette,i) / F_roulette,i — âm là DSAC tốt hơn;
- `win_rate_vs_roulette` = tỉ lệ instance DSAC thấp hơn roulette;
- tương tự với RAN (`gap_vs_random_pct`, `win_rate_vs_random`);
- `eval_instances.csv`: mỗi lần eval, mỗi cách, mỗi instance một dòng (F0, DSAC, roulette, random) để vẽ hoặc kiểm định sau.
**Lưu ý khi đọc mốc roulette ở 100 vòng.** Roulette cập nhật trọng số mỗi *đoạn* 100 vòng (`search.roulette.segment`), nên trong một episode 100 vòng nó chưa kịp thích nghi lần nào và gần như là RAN. Lần chạy thử 09/12 (pool hiện tại, 40 instance val): roulette cải thiện trung bình 15,9%, RAN 16,4%, tức ngang nhau. Vì vậy ở mốc val, "thắng roulette" chủ yếu nghĩa là "thắng chọn ngẫu nhiên trong 100 vòng"; lợi thế thích nghi của roulette chỉ thể hiện ở lần chạy dài (25.000 vòng). Cũng vì vậy DSAC có thể thắng rõ ở mốc 100 vòng (bản thử 1.500 bước: argmax cải thiện 20,6%, hơn roulette 5,6%) mà chưa chắc thắng ở 25.000 vòng (mục 6.1, 9.3).
Mốc này chỉ để theo dõi lúc train (100 vòng, tập val). Kết quả chính cho báo cáo vẫn là `sacd.evaluate` trên 8 ngày thật, 25.000 vòng, so với baseline mục 3.9 của `docs/alns.md`.

### 10.4. Baseline RAN (chọn toán tử ngẫu nhiên đều)

**Vì sao cần.** RAN chọn destroy, repair, degree đều ngẫu nhiên và không học gì. Nó trả lời câu hỏi mà hội đồng hay hỏi: "bộ chọn có học được gì không, hay chỉ cần đủ đa dạng là được?". Thứ tự kỳ vọng: RAN ≤ roulette ≤ DSAC. Nếu DSAC không hơn RAN thì policy chưa học được gì có ích; nếu roulette không hơn RAN thì cơ chế thích nghi của roulette cũng không giúp gì trên dữ liệu này. Đây cũng là gợi ý mục 7 của `dsac_suggest.md` (trước đây "chưa quyết").
**Cách hoạt động.** `alns.vrp.twostage.RandomSelector`: cùng giao diện với `Roulette` (`pick`, `update`), `pick` rút đều `d, r, k`, `update` không làm gì. Chạy trong đúng vòng lặp `lns` (SA, làm nguội, dừng sớm, ngân sách, đầu ra giống hệt), nên chỉ khác bộ chọn.
- Dùng trong mốc val lúc train (mục 10.3).
- Chạy chính thức trên 8 ngày thật như baseline: `python -m alns.vrp.twostage --seeds 5 --selector random --name ran` (cột `method = random` trong `summary.csv`; vẽ chung với roulette và DSAC bằng `plot_results.py`).

### 10.5. Chạy tiếp lần train bị ngắt (`--resume_run`)

**Vì sao cần.** Trên máy người dùng, một lần train 100.000 bước mất khoảng 3,9 giờ (đo đêm 09–10/12: 65.000 bước trong 2,5 giờ). Đêm đó máy tự tắt lúc 03:09 ở bước ~70.000. `--resume` cũ chỉ nạp trọng số rồi train **mới**: bộ đếm về 0 (lại thêm đủ 100.000 bước), buffer trống, 2.000 bước ngẫu nhiên chạy lại, mốc best về 0 (ghi đè `best_*`), log sang thư mục mới. Model thu được không so được với các lần train khác.

**Cách dùng.**
```bash
python train.py --resume_run logs/standalone/<run>                     # chạy tiếp tới num_steps của lần đó
python train.py --resume_run logs/standalone/<run> --num_steps 150000  # hoặc kéo dài thêm
```
Không cần nhắc lại `--mode`, `--seed`, `--target_entropy_ratio`, config: tất cả đọc từ `config_used.yaml` và `model/final/agent_config.json` của lần đó.

**Cách hoạt động.**
- **Lưu:** sau mỗi lần eval (mỗi `eval_interval` = 5.000 bước, trùng ranh giới episode vì 5.000 chia hết cho M = 100), `save_checkpoint()` ghi `model/final/`: trọng số, optimizer, α, `steps` / `learning_steps` / `episodes` (`training_state.pth`), mốc best của từng cách eval (`agent_config.json`), và **replay buffer** `replay.npz` (chỉ phần có dữ liệu + con trỏ vòng; standalone 100.000 mẫu ≈ 40 MB, frozen_gat ≈ 140 MB; PER lưu thêm priority và β). Buffer ghi ra file tạm rồi mới đổi tên, nên máy tắt giữa lúc ghi không để lại file hỏng.
- **Nạp** (`BaseAgent.resume`): đọc lại tất cả các thứ trên; mốc roulette / RAN đọc từ `val_reference.csv` (không tính lại); kiểm tra tập train / val hiện tại giống hệt lần đó (pool đổi thì từ chối); loader vẫn kiểm tra registry / objective / reward / φ / GAT như mục 2.2.
- **Dọn log:** các dòng `train_episodes.csv`, `eval.csv`, `eval_instances.csv` ghi **sau** lần lưu cuối (phần chạy dở trước khi máy tắt) bị cắt, nên log liền mạch không trùng bước; tensorboard mở lại với `purge_step` để bỏ các điểm sau bước đó.
- **RNG:** reseed theo (seed, bước) để phần còn lại không lặp lại đúng chuỗi instance / action của đầu run. Vì trạng thái RNG lúc ngắt không được lưu, kết quả **không giống từng bit** với lần chạy không bị ngắt, nhưng cùng phân phối; ghi điều này nếu báo cáo một model đã chạy tiếp.
- **Mất tối đa** phần train sau lần lưu cuối (< 5.000 bước, ~12 phút trên máy người dùng).
- Checkpoint làm **trước** chức năng này (như lần te0.3 đêm 09–10/12) không có `replay.npz`: vẫn chạy tiếp được, chỉ là buffer bắt đầu trống.
- Đã kiểm tra (10/12): train 3.000 bước, giết tiến trình ở bước 1.900, chạy tiếp từ bước 1.000 với buffer 1.000 mẫu, cắt 9 dòng log trùng; log cuối liền mạch 100 → 3.000; chạy tiếp lần hai từ 3.000 tới 3.500 cũng đúng.

`--resume <thư mục model>` cũ giữ nguyên nghĩa (chỉ nạp trọng số, train mới), dùng khi muốn khởi tạo từ một model khác.

### 10.6. Quy trình tune entropy: 70.000 bước mỗi giá trị

**Quyết định (10/12/2026):** 4 giá trị target entropy ratio (0,3 / 0,5 / 0,7 / 0,98) mỗi giá trị train **70.000 bước, seed 0** (`--num_steps 70000`); chọn ratio theo `*_best_so_far` trên val (mục 10.1–10.2). Cấu hình được chọn mới train **100.000 bước × 3 seed** (seed 0, 1, 2) cho kết quả cuối.

**Lý do.**
- Thời gian: 100.000 bước ≈ 3,9 giờ trên máy người dùng → 4 giá trị ≈ 16 giờ; 70.000 bước ≈ 2,7 giờ mỗi giá trị.
- Lần te0.3 (bị máy tắt ở bước ~70.000) cho thấy % cải thiện trên val gần ổn định từ khoảng bước 35.000–50.000 (argmax 20,9% ở 35.000, 21,2% ở 50.000, 20,3% ở 65.000; stochastic 20,6% / 20,8% / 20,6%). 70.000 bước đủ để so các ratio với nhau.
- So sánh công bằng: cả 4 ratio cùng ngân sách bước, cùng seed, cùng tập val và mốc roulette / RAN.
- Lần te0.3 dùng luôn (eval tới bước 65.000; bước 70.000 chưa eval xong khi máy tắt). Ghi chú điều này khi báo cáo bảng tune: te0.3 có ít hơn 1 lần eval.

**Kết quả te0.3 (seed 0, val 40 instance, 100 vòng; roulette 15,6%, RAN 16,3%):**

| Bước | argmax: cải thiện / so roulette | stochastic: cải thiện / so roulette |
|---|---|---|
| 5.000 | 15,5% / +0,2% | 16,7% / −1,1% |
| 25.000 | 19,8% / −4,8% | 18,8% / −3,7% |
| 50.000 (best cả hai) | 21,2% / −6,6% | 20,8% / −6,2% |
| 65.000 | 20,3% / −5,5% | 20,6% / −5,9% |

**Kết quả tune 4 giá trị (11/12/2026)** — chi tiết, hình và kiểm định: `docs/tunetargetentropy.md`.

| Ratio | argmax: tốt nhất / TB 35k–65k | stochastic: tốt nhất / TB 35k–65k | Ghi chú |
|---|---|---|---|
| **0,3** | **21,19% / 20,37%** | **20,77% / 20,24%** | chọn; argmax ≈ stochastic (p = 0,77) |
| 0,5 | 20,91% / 20,00% | 20,54% / 19,64% | |
| 0,7 | 20,65% / 20,12% | 20,19% / 19,23% | |
| 0,98 | 15,56% / 10,24% | 16,40% / 15,16% | α → 264, Q → ~33.000: critic phân kỳ |

Mốc val: roulette 15,58%, RAN 16,29%. **Chốt ratio = 0,3**; cấu hình cuối: 100.000 bước × seed 0, 1, 2.
