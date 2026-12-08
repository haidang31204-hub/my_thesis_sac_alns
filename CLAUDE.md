# Thesis code — GAT-DSAC-ALNS

Luận văn: SAC-Discrete (DSAC) chọn joint action (destroy, repair, degree) cho ALNS trên VRPTW
giao hàng đô thị (dữ liệu thật HCM), có/không có Frozen GAT mã hóa nghiệm.
Ngôn ngữ trao đổi: tiếng Việt; code, tên biến, commit message: tiếng Anh.

## Tài liệu: nguồn chuẩn và thứ tự đọc
1. `docs/alns.md` (v1.8) — **chuẩn cho THUẬT TOÁN**: quyết định D1–D22, hàm mục tiêu, hai giai đoạn,
   tách hàng. Mục 3.6 hiệu chỉnh c_s/γ, mục 3.7 kết quả baseline, mục 5 việc còn mở, mục 6 trạng thái code.
2. `docs/data-scope-decisions.md` — **chuẩn cho DỮ LIỆU**: xe, time window, tốc độ, node, cách dựng instance.
   Bản gốc nằm trong Project (`claude/data-scope-decisions.md`); nếu file chưa có trong `docs/` thì hỏi
   người dùng chép vào, không tự suy ra nội dung. Tạm thời `docs/alns.md` mục 1, 4, 4b, 4c, 8 đã chép lại
   các quyết định dữ liệu đã thống nhất.
3. Đọc khi cần:
   - `SAC-ALNS/README.md` — cách chạy baseline, giai đoạn 1, GAT, DSAC; cấu trúc thư mục; output trong `logs/`.
   - `docs/ALNS_REMEDIATION_ROADMAP_v1.0.md` — lộ trình GĐ0–GĐ7, lỗi gốc C1–C16. Còn lại: **GĐ7**.
   - `SAC-ALNS/report.md` — nạp dữ liệu thật, tăng tốc (fastinsert, trần 100), giới hạn; viết kiểu chuẩn bị vấn đáp.
   - `SAC-ALNS/GAT/README.md` — chỉ khi làm phần GAT.
   - `docs/SACD_ALNS_REDESIGN_ROADMAP_v1.0.md`, `docs/FROZEN_GAT_EXPLAINED_AND_CODING_GUIDE_v1.0.md` — thiết kế DSAC / GAT.
   - `docs/MODEL_CHANGELOG_FULL_2026-12-02_v1.0.md` — lịch sử, danh sách mục mở U11–U18.
   - Lý do chọn c_s = 20, γ = 2000: `docs/alns.md` mục 3.6; mã và CSV thô ở `Claude outputs/calibration_cs_gamma/`
     (bản giải thích đầy đủ `claude/alns-calibration-cs-gamma.md` nằm trong Project).
- Hai tài liệu chuẩn không được nói khác nhau: sửa một bên thì sửa bên kia, và cập nhật lịch sử (`alns.md` mục 7).

## Cấu trúc
- `SAC-ALNS/` — mã nguồn chính. **Luôn chạy lệnh Python từ thư mục này.**
  - `alns/vrp/` — logic routing dùng chung:
    - `routing.py`: schedule (giờ xuất phát D4), `validate_complete`, `objective` / `objective_parts` (F, F1), SPLIT, `sa_accept`.
    - `twostage.py`: giai đoạn 1 giảm xe (`reduce_vehicles`, `stage1_start`), giai đoạn 2, baseline roulette, cache giai đoạn 1.
    - `actions.py`: `ActionRegistry` (72 action, D30), `OperatorBridge.try_action`.
    - `destroyopt.py` (6 destroy, xóa đúng `count` lần ghé), `repairopt.py` (3 repair, chi phí chèn D21), `fastinsert.py` (kiểm tra chèn O(1)).
    - `real_instances.py` (thư viện HCM, pool, chia phần D20), `instances.py` (nạp instance, split), `contract.py` (đọc contract), `initial.py` (Clarke–Wright).
    - `outputs.py` (ghi kết quả mỗi đợt vào `results/<ngày-giờ>_<tên>/`), `verify.py` (kiểm tra độc lập, cột `valid`).
  - `GAT/` — thu dữ liệu, pretrain, checkpoint, `FrozenGraphEncoder`.
  - `sacd/` — DSAC: `env.py` (1 step = 1 vòng ALNS giai đoạn 2, cùng SA với baseline), `state.py` (phi 12 chiều, mask), `model.py`, `memory/`, `agent/`, `selector.py` + `evaluate.py` (đánh giá DSAC trong cùng vòng lặp `twostage.lns`, D27).
  - `train.py` — `--mode standalone | frozen_gat`.
  - `config/alns_contract.yaml` — routing contract: `data`, `actions`, `objective`, `search`.
    `config/sacd.yaml` và `GAT/config.yaml` trỏ tới bằng khóa `contract`; **không khai báo lại** các khối này (loader báo lỗi).
  - `tests/` — `check_twostage.py`, `check_fastinsert.py` (kiểm tra độc lập), `bench_alns.py`.
  - `results/<ngày-giờ>_<tên>/` — mỗi đợt chạy một thư mục (`docs/alns.md` mục 9.5). `plot_results.py` vẽ chart.
  - `data/` (gitignore) — `pool.json` tự sinh lần đầu (300 train + 40 val, 8 ngày thật chỉ ở test), `stage1_cache.pkl`.
- `docs/` — spec, roadmap, changelog. `docs/archive/` là bản cũ: chỉ đọc.
- `Data/` — dữ liệu thật (Excel, `Transcational Data/Library`). Không sửa file gốc.
- `Claude outputs/` — sản phẩm phụ (prototype hiệu chỉnh c_s/γ, `GAT.zip`). Không phải code chính.
- Legacy, không dùng cho contract mới: `alns/ALNS.py`, `alns/alns4ppo.py`, `alns/vrp/runner.py`,
  `CvrptwState.objective()` / `is_feasible()`. `PPO-ALNS(baseline)/` đã bị xóa khỏi cây làm việc (chưa commit việc xóa).

## Môi trường
- `conda activate gat-dsac-alns` (tạo bằng `conda env create -f SAC-ALNS/environment.yml`; sửa yml thì `conda env update -f environment.yml --prune`).
- Python 3.12, PyTorch thuần (không PyTorch Geometric), numpy, pyyaml, matplotlib, tensorboard. GPU: thêm `--cuda`.
- Máy: Windows; shell mặc định PowerShell. Đường dẫn repo có dấu tiếng Việt (`Tài liệu`) và khoảng trắng: luôn đặt trong nháy kép.

## Lệnh (từ `SAC-ALNS/`)
- Baseline 8 ngày thật: `python -m alns.vrp.twostage --seeds 5 --name baseline` → `results/<ngày-giờ>_baseline/`
- Đánh giá DSAC cùng vòng lặp: `python -m sacd.evaluate --mode standalone --checkpoint logs/<...>/model/best --seeds 5`
- Vẽ / so sánh: `python plot_results.py --run_dir results/<baseline> results/<dsac>` (thêm `--days 25.09.2026 --seeds 3`)
- Kiểm tra độc lập: `python -m tests.check_twostage --days 19.09.2026 25.09.2026`, `python -m tests.check_fastinsert`
- Tạo lại pool: `python -m alns.vrp.real_instances --data "../Data/Transcational Data" --out data/pool.json`
  (đọc `data.pool_fit_days` từ contract, D31; pool sinh với `fit_days` khác bị loader từ chối)
- Tính sẵn giai đoạn 1 cho pool (nên làm trước train/collect): `python -m alns.vrp.twostage --stage1_cache data/stage1_cache.pkl`
- Thu dữ liệu GAT: `python -m GAT.collect --config GAT/config.yaml --workers 6` (quỹ đạo roulette giai đoạn 2,
  state ở độ sâu 0–15.000 vòng, chỉ train/val; ~12–15 phút mỗi instance)
- Pretrain GAT: `python -m GAT.pretrain --config GAT/config.yaml` → `GAT/checkpoints/gat_v1`
- Train DSAC: `python train.py --mode standalone --seed 0` hoặc
  `python train.py --mode frozen_gat --gat_checkpoint GAT/checkpoints/gat_v1 --seed 0`
  (khác: `--num_steps`, `--resume`, `--config`). Kết quả: `logs/<mode>/<config>-seed<seed>-<time>/`.
- Kiểm tra nhanh sau mỗi thay đổi: chạy bản rút gọn (ít instance, 2 epoch, `--num_steps 300`) cho cả 2 chế độ,
  cộng `tests.check_twostage` trên 1–2 ngày nhỏ (19.09, 25.09). (TODO: script `scripts/smoke`.)

## Contract bắt buộc (không tự ý đổi — chi tiết và lý do ở `docs/alns.md`)
- **Dữ liệu:** xe 16 m³, một loại, không giới hạn số xe, mỗi xe một chuyến; không giới hạn thời lượng tuyến.
  Node = (ngày, customer_key). Khách > 16 m³ chia ở bước dựng dữ liệu (theo DO, rồi dòng hàng, FFD).
  Khách NPP/công ty chia sẵn thành phần d/2, d/4, …, phần nhỏ nhất ≤ 0,5 m³ (D20); bán lẻ không chia.
  Phần liền kề trên cùng xe = một lần ghé. Phục vụ 15 phút + 2 phút/m³ mỗi lần ghé.
  Time window (giả định theo loại khách, D18): NPP/công ty T2–T6 08:00–17:00, T7 08:00–12:00, CN nghỉ;
  bán lẻ 21:00–06:00. Tốc độ: 50 km/h tới bán lẻ (đêm), 30 km/h tới NPP/công ty (ngày); chặng về theo khách vừa giao.
  Mỗi xe xuất phát vừa kịp tới khách đầu đúng giờ mở (D4). Thời gian tính bằng phút từ 00:00, > 1440 là hôm sau.
- **Action:** 72 = 6 destroy × 3 repair × 4 degree [0.1–0.4] theo node (D30 bỏ 0.5, `docs/improve.md` mục 1).
  `action_id = (d * |R| + r) * |K| + k`; registry ở `config/alns_contract.yaml` → `actions`; **không đổi thứ tự**.
  `count = min(n, max(1, ⌈ρn⌉), 100)` lần ghé (D19). Repair giai đoạn 2 không được vượt N\* (thất bại → `try_action` trả `None`).
- **Objective (hai giai đoạn, Ropke & Pisinger 2006):** ưu tiên ít xe → ít tách → km/overtime.
  - Giai đoạn 1: bỏ route ít m³ nhất vào request bank, cực tiểu F1 = γ·|bank| + km + 0,5·OT (không có c_s, D16) → khóa N\*.
  - Giai đoạn 2: F = 20·SPLIT + km + 0,5·OT, số xe ≤ N\*; được tách mới nếu lợi hơn c_s (D22). DSAC chỉ chọn operator ở giai đoạn này.
  - OT = phút vượt 480 kể từ lúc xe xuất phát. c_s = 20, γ = 2000 **đã chốt**; c_d = 1, c_ot = 0,5 là **TẠM**.
  - Objective id hiện tại: `v17_s20_d1_ot0.5_g2000`. Chỉ tính F qua `alns/vrp/routing.py`.
  - Giai đoạn 1 chạy cùng một quy trình roulette cho mọi phương pháp (so sánh công bằng).
- **Một step DSAC:** destroy + repair trên BẢN SAO → `validate_complete` → SA (chỉ khi hợp lệ) →
  reward (best so với best CŨ) → hạ nhiệt đúng 1 lần → state từ incumbent.
- **Phụ thuộc một chiều:** `GAT/` và `sacd/` import từ `alns/`; `alns/` không import GAT/sacd; chế độ standalone không import GAT.
- **Graph schema** `routing_graph_v2_sparse` (v1.19): 20 node feature, 9 edge feature, graph thưa
  `edge_index [2, E]` (gửi j, nhận i) + `edge_attr [E, 9]`; cạnh = self-loop, k-NN 16 (km), depot ↔ khách, cùng khách,
  cùng site, cung route; depot index 0 (`GAT/schema.py`). Node = phần (sau D20). Checkpoint GAT so `contract_id`;
  z được chuẩn hóa theo state train và cache theo incumbent (`FrozenGraphEncoder`).
- **GAT frozen:** không gradient, luôn eval, không nằm trong optimizer SAC (`assert_encoder_excluded`).
- Đổi registry / objective / schema / split ⇒ collect lại, pretrain lại, train DSAC lại; loader từ chối checkpoint cũ.

## Trạng thái (07/12/2026)
- Xong đợt sửa gộp GĐ2–GĐ5 + GĐ3b (`docs/alns.md` mục 6): 90 action, objective v1.8, hai giai đoạn,
  dữ liệu thật mặc định. Baseline roulette chạy trên 8 ngày thật; giai đoạn 1 chạm cận dưới số xe cả 8 ngày;
  8/8 ngày qua `check_twostage`; `check_fastinsert` 0 sai lệch.
- **Việc tiếp theo: GĐ7** — thu dữ liệu GAT, pretrain, train DSAC lại. Dữ liệu GAT và checkpoint DSAC cũ không dùng được.
  Các lần chạy thử DSAC/GAT mới chỉ vài trăm bước: chưa nói gì về chất lượng chính sách.
- Còn mở (hỏi người dùng trước khi quyết):
  - `R_max` (contract `repair_max_tries: 1`, lộ trình đề xuất 3); chốt c_d / c_ot khi viết báo cáo (độ nhạy c_ot ∈ {0.1, 0.5, 1.0}).
  - Mục U12–U18 trong `docs/MODEL_CHANGELOG_FULL_2026-12-02_v1.0.md` (U11 portfolio đã chốt 90 action).
  - ~~Rò rỉ bộ sinh pool~~: đã tách ngày (D31, `data.pool_fit_days`): ước lượng từ 17, 18, 21, 22, 24/09; test giữ ngoài
    19, 23, 25/09; báo kết quả DSAC/GAT tách hai nhóm theo cột `held_out`.
- **Hard cap thời lượng tuyến 720 phút (D23, `data.max_route_duration`, docs/alns.md v1.9)** đã áp ngày 07/12 để bỏ
  tuyến ~20 giờ ngày T2/T4. Hệ quả: 21/09 cần 26 xe (trước 15), 23/09 ~33 (trước 24), ngày thường +0–1 xe (mục 3.8).
  Bảng baseline mục 3.7 / `results/baseline_real.csv` là bản TRƯỚC cap, phải chạy lại.
- Lệch nhỏ đã biết: comment trong `config/alns_contract.yaml` còn ghi "docs/alns.md v1.7" (thông số thì đúng v1.8).
- Hiệu năng: một vòng ALNS ~18 ms (152 lần ghé) tới ~45 ms (637 lần ghé) trên máy cloud 2 nhân.

## Quy tắc làm việc
- Giữ phong cách code hiện tại: class nhỏ, hàm ngắn, PyTorch thuần, cấu hình YAML, RNG truyền vào (không dùng `random` toàn cục).
- Mỗi task: sửa → chạy kiểm tra nhanh → cập nhật changelog/README/`docs/alns.md` liên quan trong cùng commit.
- Không commit API key, dữ liệu công ty, `logs/`, checkpoint, `GAT/data/`, `SAC-ALNS/data/`.
- Không sửa `docs/archive/`, `Data/` (file gốc), mã PPO legacy trừ khi được yêu cầu.
- Không tự kết luận về chất lượng mô hình nếu không có số liệu đã lưu trong `logs/` hoặc `results/`.
- Khi báo số liệu: báo riêng từng thành phần (số xe, số lần tách, km, phút overtime), không chỉ F.

- Việc cho phần kết quả / báo cáo: `docs/Todolistreport.md`. Điều kiện để kết quả ALNS làm mốc đối chiếu: `docs/alns.md` mục 9.8.
