# Thesis code — GAT-DSAC-ALNS

Luận văn: SAC-Discrete (DSAC) chọn joint action (destroy, repair, degree) cho ALNS trên VRPTW
giao hàng đô thị (dữ liệu thật HCM), có/không có Frozen GAT mã hóa nghiệm.
Ngôn ngữ trao đổi: tiếng Việt; code, tên biến, commit message: tiếng Anh.

## Tài liệu: nguồn chuẩn và thứ tự đọc
1. `docs/alns.md` (v1.25) — **chuẩn cho THUẬT TOÁN**: quyết định D1–D31, hàm mục tiêu, hai giai đoạn,
   tách hàng. Mục 3.6 hiệu chỉnh c_s/γ, mục 3.8 cap 720, **mục 3.9 baseline roulette chính thức**,
   mục 5 việc còn mở, mục 6 trạng thái code, mục 7 lịch sử.
2. `docs/data-scope-decisions.md` — **chuẩn cho DỮ LIỆU**: xe, time window, tốc độ, node, cách dựng instance.
   Đã chép từ Project (`claude/data-scope-decisions.md`) kèm phụ lục các quyết định sau đó (D28, D31);
   bản trong `docs/` là bản mới hơn.
3. `docs/dsac.md` — **chuẩn cho DSAC**: env, reward, φ, eval trong lúc train (mục 10), tune, lệnh (mục 5), lịch sử (mục 8).
4. Đọc khi cần:
   - `SAC-ALNS/README.md` — cách chạy baseline, giai đoạn 1, GAT, DSAC; cấu trúc thư mục; output trong `logs/`.
   - `docs/ALNS_REMEDIATION_ROADMAP_v1.0.md` — lộ trình GĐ0–GĐ7, lỗi gốc C1–C16. Còn lại: **GĐ7**.
   - `SAC-ALNS/report.md` — nạp dữ liệu thật, tăng tốc (fastinsert, trần 100), giới hạn; viết kiểu chuẩn bị vấn đáp.
   - `SAC-ALNS/GAT/README.md` — chỉ khi làm phần GAT.
   - `docs/gat.md` — phát triển mô hình GAT: lập luận pilot, kế hoạch so sánh frozen_gat vs standalone, quy tắc quyết định.
   - `docs/tunetargetentropy.md` — tune target entropy (0,3 / 0,5 / 0,7 / 0,98), lý do chốt 0,3.
   - `docs/improve.md` — bằng chứng bỏ degree 0,5 (D30). `docs/dsac_suggest.md` (đề xuất, đã xét ở `dsac.md` mục 9).
   - `docs/advisor_meeting_brief.md` — chuẩn bị họp giảng viên, kế hoạch tới hạn nộp (~23/12/2026).
   - `docs/Todolistreport.md` — việc cho phần kết quả / báo cáo, giới hạn cần nêu.
   - `docs/SACD_ALNS_REDESIGN_ROADMAP_v1.0.md`, `docs/FROZEN_GAT_EXPLAINED_AND_CODING_GUIDE_v1.0.md` — thiết kế DSAC / GAT.
   - `docs/MODEL_CHANGELOG_FULL_2026-12-02_v1.0.md` — lịch sử, danh sách mục mở U11–U18.
   - Lý do chọn c_s = 20, γ = 2000: `docs/alns.md` mục 3.6; mã và CSV thô ở `Claude outputs/calibration_cs_gamma/`
     (bản giải thích đầy đủ `claude/alns-calibration-cs-gamma.md` nằm trong Project).
- Các tài liệu chuẩn không được nói khác nhau: sửa một bên thì sửa bên kia, và cập nhật lịch sử (`alns.md` mục 7).

## Cấu trúc
- `SAC-ALNS/` — mã nguồn chính. **Luôn chạy lệnh Python từ thư mục này.**
  - `alns/vrp/` — logic routing dùng chung:
    - `routing.py`: schedule (giờ xuất phát D4), `validate_complete`, `objective` / `objective_parts` (F, F1), SPLIT, `sa_accept`.
    - `twostage.py`: giai đoạn 1 giảm xe (`reduce_vehicles`, `stage1_start`), giai đoạn 2 (`lns`, API bộ chọn
      `pick` / `update`, D27), baseline roulette, `RandomSelector` (baseline RAN, `--selector random`),
      cache giai đoạn 1 (`--workers`), `--seed_start`.
    - `actions.py`: `ActionRegistry` (72 action, D30), `OperatorBridge.try_action`.
    - `destroyopt.py` (6 destroy, xóa đúng `count` lần ghé), `repairopt.py` (3 repair, chi phí chèn D21), `fastinsert.py` (kiểm tra chèn O(1)).
    - `real_instances.py` (thư viện HCM, pool, chia phần D20), `instances.py` (nạp instance, split), `contract.py` (đọc contract), `initial.py` (Clarke–Wright).
    - `outputs.py` (ghi kết quả mỗi đợt vào `results/<ngày-giờ>_<tên>/`, cột `held_out`; ghi commit git, cảnh báo
      file code chưa commit — bỏ qua `results/`), `verify.py` (kiểm tra độc lập, cột `valid`).
  - `GAT/` — thu dữ liệu, pretrain, checkpoint, `FrozenGraphEncoder`.
  - `sacd/` — DSAC (`docs/dsac.md`):
    - `env.py`: 1 step = 1 vòng ALNS giai đoạn 2, cùng SA với baseline; reward `dF_over_F0_v1`
      R = 100·[ΔF/F0 + 0,002·1(best) − 0,002·1(fail)].
    - `state.py`: φ **30 chiều** = 12 cơ bản + one-hot kết quả vòng trước (5) + tần suất destroy / repair / degree
      trong 10 vòng gần nhất (6 + 3 + 4); mask.
    - `model.py`, `memory/` (buffer lưu / nạp được, `replay.npz`), `agent/` (eval val theo argmax và stochastic,
      checkpoint `best_argmax` / `best_stochastic` / `final`, chọn theo % cải thiện so với F0).
    - `reference.py`: mốc roulette / RAN trên val (`val_reference.csv`, chạy một lần mỗi lần train).
    - `selector.py` + `evaluate.py`: đánh giá DSAC trên 8 ngày trong cùng vòng lặp `twostage.lns` (D27); có `--seed_start`.
  - `train.py` — `--mode standalone | frozen_gat`, `--target_entropy_ratio`, `--resume` (chỉ nạp trọng số, lần train mới),
    `--resume_run <log_dir>` (chạy tiếp thật: bộ đếm, best, buffer, cắt log trùng).
  - `sen_anl/` — độ nhạy c_ot (chạy baseline với objective khác, cache giai đoạn 1 riêng; `sen_anl/README.md`).
  - `Visualize/` — bản đồ tương tác (folium + OSRM, lọc ngày / seed / phương pháp; nền Esri mặc định) → `Visualize/maps/`,
    biểu đồ → `Visualize/charts/` (`Visualize/README.md`; output và cache OSRM gitignore).
  - `config/alns_contract.yaml` — routing contract: `data`, `actions`, `objective`, `search`.
    `config/sacd.yaml` và `GAT/config.yaml` trỏ tới bằng khóa `contract`; **không khai báo lại** các khối này (loader báo lỗi).
  - `tests/` — `check_twostage.py`, `check_fastinsert.py` (kiểm tra độc lập), `bench_alns.py`.
  - `results/<ngày-giờ>_<tên>/` — mỗi đợt chạy một thư mục (`docs/alns.md` mục 9.5). `plot_results.py` vẽ chart.
  - `data/` (gitignore) — `pool.json` tự sinh lần đầu (300 train + 40 val, 8 ngày thật chỉ ở test), `stage1_cache.pkl`
    (348 instance, seed 0, D26; đã kiểm tra khớp contract 11/12).
  - `logs/<mode>/<config>-te<ratio>-seed<s>-<time>/` — log train DSAC (`eval.csv`, `eval_instances.csv`, `model/`).
- `docs/` — spec, roadmap, changelog. `docs/archive/` là bản cũ: chỉ đọc.
- `Data/` — dữ liệu thật (Excel, `Transcational Data/Library`). Không sửa file gốc.
- `Claude outputs/` — sản phẩm phụ (prototype hiệu chỉnh c_s/γ, `GAT.zip`). Không phải code chính.
- Legacy, không dùng cho contract mới: `alns/ALNS.py`, `alns/alns4ppo.py`, `alns/vrp/runner.py`,
  `CvrptwState.objective()` / `is_feasible()`. `PPO-ALNS(baseline)/` đã bị xóa khỏi cây làm việc (chưa commit việc xóa).

## Môi trường
- `conda activate gat-dsac-alns` (tạo bằng `conda env create -f SAC-ALNS/environment.yml`; sửa yml thì `conda env update -f environment.yml --prune`).
- Python 3.12, PyTorch thuần (không PyTorch Geometric), numpy, pyyaml, matplotlib, tensorboard, folium (Visualize). GPU: thêm `--cuda`.
- **Không chạy song song nhiều việc nặng** (collect GAT + train DSAC + đánh giá): đêm 09–10/12 máy tự tắt khi
  collect GAT pilot và train te0.3 chạy cùng lúc (nghi quá nhiệt). Mỗi lúc một việc nặng, tối đa 2–3 tiến trình.
- Máy: Windows; shell mặc định PowerShell. Đường dẫn repo có dấu tiếng Việt (`Tài liệu`) và khoảng trắng: luôn đặt trong nháy kép.

## Lệnh (từ `SAC-ALNS/`)
- Baseline 8 ngày thật: `python -m alns.vrp.twostage --seeds 5 --name baseline` → `results/<ngày-giờ>_baseline/`
- Baseline RAN: `python -m alns.vrp.twostage --seeds 5 --selector random --name ran`
- Chạy bù seed / chia ngày: thêm `--seed_start 3 --seeds 2`, `--days 21.09.2026 23.09.2026`
- Đánh giá DSAC cùng vòng lặp: `python -m sacd.evaluate --mode standalone --checkpoint logs/<...>/model/best_argmax --seeds 5`
  (checkpoint `best_stochastic` thì thêm `--stochastic`; cũng có `--iters`, `--seed_start`, `--days`)
- Bản đồ: `python -m Visualize.maps --run_dir results/<...> --days 19.09.2026 --seeds 0` (`--list` để xem có gì)
- Vẽ / so sánh: `python plot_results.py --run_dir results/<baseline> results/<dsac>` (thêm `--days 25.09.2026 --seeds 3`)
- Độ nhạy c_ot: `python -m sen_anl.run --c_ot 0.1 --seeds 5` (và 1.0), rồi `python -m sen_anl.compare --runs <baseline chính thức> sen_anl/results/<...>` (`sen_anl/README.md`)
- Kiểm tra độc lập: `python -m tests.check_twostage --days 19.09.2026 25.09.2026`, `python -m tests.check_fastinsert`
- Tạo lại pool: `python -m alns.vrp.real_instances --data "../Data/Transcational Data" --out data/pool.json`
  (đọc `data.pool_fit_days` từ contract, D31; pool sinh với `fit_days` khác bị loader từ chối)
- Tính sẵn giai đoạn 1 cho pool (nên làm trước train/collect): `python -m alns.vrp.twostage --stage1_cache data/stage1_cache.pkl`
- Thu dữ liệu GAT: `python -m GAT.collect --config GAT/config.yaml --workers 6` (quỹ đạo roulette giai đoạn 2,
  state ở độ sâu 0–15.000 vòng, chỉ train/val; ~20 phút mỗi instance, đủ pool ~20 giờ; lưu dần vào `<output>_parts/`,
  chạy lại cùng lệnh là chạy tiếp; thêm độ sâu lớn hơn thì chạy tiếp từ ảnh chụp quỹ đạo).
  Pilot: `--per_scenario 30 --depths 0 100 1000 5000 --output GAT/data/gat_pilot.pkl`
- Pretrain GAT: `python -m GAT.pretrain --config GAT/config.yaml` → `GAT/checkpoints/gat_v2` (schema v2; gat_v1 không nạp được)
- Train DSAC: `python train.py --mode standalone --seed 0` hoặc
  `python train.py --mode frozen_gat --gat_checkpoint GAT/checkpoints/gat_v2 --seed 0`
  (khác: `--num_steps`, `--target_entropy_ratio`, `--resume`, `--resume_run`, `--config`).
  Kết quả: `logs/<mode>/<config>-te<ratio>-seed<seed>-<time>/`. Bị ngắt: `python train.py --resume_run logs/<mode>/<run>`.
- Kiểm tra nhanh sau mỗi thay đổi: chạy bản rút gọn (ít instance, 2 epoch, `--num_steps 300`) cho cả 2 chế độ,
  cộng `tests.check_twostage` trên 1–2 ngày nhỏ (19.09, 25.09). (TODO: script `scripts/smoke`.)

## Contract bắt buộc (không tự ý đổi — chi tiết và lý do ở `docs/alns.md`)
- **Dữ liệu:** xe 16 m³, một loại, không giới hạn số xe, mỗi xe một chuyến; **thời lượng tuyến ≤ 720 phút** (D23, ràng buộc cứng).
  Node = (ngày, customer_key). Khách > 16 m³ chia ở bước dựng dữ liệu (theo DO, rồi dòng hàng, FFD).
  Khách NPP/công ty chia sẵn thành phần d/2, d/4, …, phần nhỏ nhất ≤ 0,5 m³ (D20); bán lẻ không chia.
  Phần liền kề trên cùng xe = một lần ghé; các mã khách cùng địa chỉ giao (`site_id`) gộp lần ghé (D28).
  Phục vụ 15 phút + 2 phút/m³ mỗi lần ghé. Pool train/val chỉ ước lượng từ 17, 18, 21, 22, 24/09; 19, 23, 25/09 giữ ngoài (D31).
  Time window (giả định theo loại khách, D18): NPP/công ty T2–T6 08:00–17:00, T7 08:00–12:00, CN nghỉ;
  bán lẻ 21:00–06:00. Tốc độ: 50 km/h tới bán lẻ (đêm), 30 km/h tới NPP/công ty (ngày); chặng về theo khách vừa giao.
  Mỗi xe xuất phát vừa kịp tới khách đầu đúng giờ mở (D4). Thời gian tính bằng phút từ 00:00, > 1440 là hôm sau.
- **Action:** 72 = 6 destroy × 3 repair × 4 degree [0.1–0.4] theo node (D30 bỏ 0.5, `docs/improve.md` mục 1).
  `action_id = (d * |R| + r) * |K| + k`; registry ở `config/alns_contract.yaml` → `actions`; **không đổi thứ tự**.
  `count = min(n, max(1, ⌈ρn⌉), 100)` lần ghé (D19). Repair giai đoạn 2 không được vượt N\* (thất bại → `try_action` trả `None`).
- **Objective (hai giai đoạn, Ropke & Pisinger 2006):** ưu tiên ít xe → ít tách → km/overtime.
  - Giai đoạn 1: bỏ route ít m³ nhất vào request bank, cực tiểu F1 = γ·|bank| + km + 0,5·OT (không có c_s, D16) → khóa N\*.
  - Giai đoạn 2: F = 20·SPLIT + km + 0,5·OT, số xe ≤ N\*; được tách mới nếu lợi hơn c_s (D22). DSAC chỉ chọn operator ở giai đoạn này.
  - OT = phút vượt 480 kể từ lúc xe xuất phát. c_s = 20, γ = 2000 **đã chốt**; c_d = 1, c_ot = 0,5 là **TẠM**
    (đổi là đổi objective id ⇒ mọi kết quả phải chạy lại; nên chốt như giả định, độ nhạy c_ot làm riêng bằng `sen_anl/`).
  - SA: làm nguội tự chỉnh c = 0,002^(1/số vòng) (D24); dừng sớm `no_improve` (D25); giai đoạn 1 chạy một lần mỗi ngày,
    seed 0, mọi seed giai đoạn 2 dùng chung (D26, so sánh có cặp). `related_removal` = Shaw (D29).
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

## Trạng thái (11/12/2026)
- **ALNS: xong, dùng làm mốc.** Baseline roulette chính thức 8 ngày × seed 0–4, 40/40 hợp lệ (`docs/alns.md` mục 3.9,
  `results/20261208-15*_baseline_*` + `results/20261208-230*_bu_*`). CV giữa seed ≤ 2,1%. Ngày 21 / 23 chưa hội tụ
  (7/10 lần hết 25.000 vòng, còn ~1%); OT ngày 21 / 23 là do cấu trúc (tuyến bán lẻ ~550 phút, 448 phút phục vụ).
- **Baseline RAN** (8 ngày × 5 seed): đang chạy (11/12).
- **DSAC standalone:** tune target entropy xong, **chốt ratio 0,3** (`config/sacd.yaml`, `docs/tunetargetentropy.md`):
  val 40 instance, 100 vòng: DSAC ~20,4% cải thiện so với F0, roulette 15,6%, RAN 16,3%; argmax ≈ stochastic.
  Eval phẳng sau ~30k bước → 100k bước là đủ. Các lần tune 70k bước chỉ để chọn tham số, không phải model cuối.
  Chưa có: model cuối (ratio 0,3, 100k bước, seed 0 / 1 / 2), chọn argmax hay stochastic trên val, đánh giá 8 ngày.
- **GAT** (phiên khác phụ trách, `docs/gat.md`): pilot collect 106/130 instance, chưa pretrain, chưa có checkpoint;
  frozen_gat chờ quy tắc quyết định trong `docs/gat.md` mục 3.
- Còn mở (hỏi người dùng trước khi quyết):
  - chốt c_d / c_ot (hoặc ghi là giả định); `R_max` (contract `repair_max_tries: 1`).
  - horizon train 100 vòng so với đánh giá 25.000 vòng (ghi ở giới hạn; có thể đánh giá thêm `--iters 1000`).
  - mọi kết quả dựa trên nghiệm giai đoạn 1 seed 0 (D26).
- Lệch nhỏ đã biết: comment đầu `config/alns_contract.yaml` ghi "docs/alns.md (v1.14)" (thông số vẫn đúng).
- Hiệu năng: một vòng ALNS ~18 ms (152 lần ghé) tới ~45 ms (637 lần ghé) trên máy cloud 2 nhân; train DSAC
  100k bước ~3,5–4 giờ trên máy người dùng (te0.3: ~70k bước trong ~2,6 giờ).

## Quy tắc làm việc
- Giữ phong cách code hiện tại: class nhỏ, hàm ngắn, PyTorch thuần, cấu hình YAML, RNG truyền vào (không dùng `random` toàn cục).
- Mỗi task: sửa → chạy kiểm tra nhanh → cập nhật changelog/README/`docs/alns.md` liên quan trong cùng commit.
- Không commit API key, dữ liệu công ty, `logs/`, checkpoint, `GAT/data/`, `SAC-ALNS/data/`.
- Không sửa `docs/archive/`, `Data/` (file gốc), mã PPO legacy trừ khi được yêu cầu.
- Không tự kết luận về chất lượng mô hình nếu không có số liệu đã lưu trong `logs/` hoặc `results/`.
- Mọi lựa chọn (ratio, argmax / stochastic, checkpoint, có dùng GAT) chốt trên **val**; không sửa sau khi xem test.
- Ghi mọi quyết định / phát hiện vào docs liên quan (`alns.md`, `dsac.md`, `gat.md`) để đưa vào báo cáo.
- Có hai phiên Claude cùng sửa repo: trước khi ghi file, đọc lại bản mới nhất; không sửa phần của phiên kia khi chưa được yêu cầu.
- Khi báo số liệu: báo riêng từng thành phần (số xe, số lần tách, km, phút overtime), không chỉ F.

- Việc cho phần kết quả / báo cáo: `docs/Todolistreport.md`. Điều kiện để kết quả ALNS làm mốc đối chiếu: `docs/alns.md` mục 9.8.
