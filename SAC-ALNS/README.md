# SAC-ALNS: DSAC chọn operator ALNS (có / không Frozen GAT)

Dự án dùng SAC-Discrete [[1]](#tham-khảo) để chọn **joint action (destroy, repair, degree)** cho mỗi vòng ALNS trên bài toán VRPTW giao hàng đô thị (dữ liệu thật HCM). Thông số mô hình: `../docs/alns.md` (v1.8).

ALNS chạy **hai giai đoạn** (Ropke & Pisinger 2006): giai đoạn 1 giảm số xe (request bank, γ), giống nhau cho mọi phương pháp; giai đoạn 2 khóa số xe ở N\* và cực tiểu F = c_s·SPLIT + km + c_ot·overtime. DSAC chọn operator ở **giai đoạn 2**; baseline là roulette thích nghi.

Có hai chế độ DSAC:

| Chế độ | State `s_t` | Cần gì trước |
|---|---|---|
| `standalone` | `phi_t`: 12 search features | Không |
| `frozen_gat` | `[z_t ‖ phi_t]`: 128 + 12 = 140 chiều; `z_t` từ GAT đã pretrain và **đóng băng** | Checkpoint GAT (`GAT/checkpoints/...`) |

Hai chế độ dùng cùng mạng, cùng replay và cùng vòng train; chỉ khác `obs_dim` và cách dựng state. Kết quả `standalone` cũng chính là ablation "DSAC không GAT".

Tài liệu thiết kế: `../docs/SACD_ALNS_REDESIGN_ROADMAP_v1.0.md`, `../docs/FROZEN_GAT_EXPLAINED_AND_CODING_GUIDE_v1.0.md`.

## 1. Cài môi trường (Miniconda)

```bash
cd SAC-ALNS
conda env create -f environment.yml
conda activate gat-dsac-alns
```

Môi trường `gat-dsac-alns` gồm Python 3.12, PyTorch, NumPy, PyYAML, Matplotlib và TensorBoard, dùng chung cho cả `GAT/` lẫn `sacd/`.
- Sửa `environment.yml` xong thì chạy `conda env update -f environment.yml --prune`.
- Muốn train trên GPU: cài bản torch CUDA theo lệnh ở https://pytorch.org/get-started/locally/ rồi thêm `--cuda` khi chạy.
- Không dùng conda: `pip install -r requirements.txt`.

## 2. Chạy

Luôn chạy từ thư mục `SAC-ALNS`. Dữ liệu mặc định là thư viện HCM trong `../Data/Transcational Data`; lần đầu chạy, `data/pool.json` (300 train + 40 val sinh từ thư viện, 8 ngày thật làm test) được tự tạo.

**Baseline roulette ALNS trên 8 ngày thật**
```bash
python -m alns.vrp.twostage --seeds 5 --name baseline                   # --days 25.09.2026 để chạy một ngày
python -m tests.check_twostage --days 19.09.2026 25.09.2026             # kiểm tra độc lập nghiệm
python plot_results.py --run_dir results/<ngày-giờ>_baseline            # vẽ chart vào <thư mục>/figures/
```
Giai đoạn 1 chạy một lần mỗi ngày (seed 0) và lưu `data/stage1_cache.pkl`; các seed chỉ khác nhau ở giai đoạn 2. Mỗi đợt chạy ghi vào **một thư mục riêng** `results/<ngày-giờ>_<tên>/` (`../docs/alns.md` mục 9.5):
- `summary.csv`: mỗi lần chạy (ngày × seed) một dòng, có `F_stage1`, `improvement_pct`, `valid` (kiểm tra độc lập), `git_commit`;
- `routes.csv`: mỗi tuyến một dòng (tải, km, giờ xuất phát / về, thời lượng, chờ / chạy / phục vụ, overtime);
- `stops.csv`: mỗi lần ghé một dòng (giờ đến, time window, tọa độ) cho bản đồ và Gantt;
- `runs/<ngày>_<method>_seed<k>.json`: đường hội tụ, thống kê từng operator, tuyến cuối;
- `config.yaml`, `environment.json`: cấu hình đầy đủ, git commit, máy, lệnh chạy.

**Đánh giá DSAC trong cùng vòng lặp với baseline** (chỉ khác bộ chọn operator, D27)
```bash
python -m sacd.evaluate --mode standalone --checkpoint logs/standalone/<run>/model/best_argmax --seeds 5
python -m sacd.evaluate --mode standalone --checkpoint logs/standalone/<run>/model/best_stochastic --stochastic --seeds 5
python -m alns.vrp.twostage --seeds 5 --selector random --name ran     # baseline RAN
python plot_results.py --run_dir results/<baseline> results/<dsac> --out results/figures_so_sanh
```

**Tính sẵn giai đoạn 1 cho cả pool (nên làm trước khi train / thu dữ liệu GAT)**
```bash
python -m alns.vrp.twostage --stage1_cache data/stage1_cache.pkl
```
Không có file này thì `AlnsEnv` và `GAT.collect` tự chạy giai đoạn 1 khi gặp instance lần đầu.

**Chế độ standalone**
```bash
python train.py --mode standalone --seed 0
```

**Chế độ frozen_gat**
```bash
python -m GAT.collect  --config GAT/config.yaml     # thu dữ liệu pretrain
python -m GAT.pretrain --config GAT/config.yaml     # -> GAT/checkpoints/gat_v2
python train.py --mode frozen_gat --gat_checkpoint GAT/checkpoints/gat_v2 --seed 0
```

Các tham số khác:

| Tham số | Ý nghĩa |
|---|---|
| `--config` | File cấu hình, mặc định `config/sacd.yaml` |
| `--instance_dir` | Thư mục `*.pkl` (data dict như `PPO-ALNS/results/instance_*.pkl`) thay cho instance sinh ngẫu nhiên |
| `--num_steps` | Ghi đè tổng số vòng ALNS |
| `--resume` | Nạp trọng số từ `logs/.../model/best_argmax`, `.../best_stochastic` hoặc `.../final`; checkpoint khác chế độ hoặc khác registry sẽ bị từ chối |
| `--resume_run` | Chạy tiếp lần train bị ngắt: `python train.py --resume_run logs/standalone/<run>` (bộ đếm, best, replay buffer, log cùng thư mục; `docs/dsac.md` mục 10.5). `--resume` chỉ nạp trọng số rồi train mới |
| `--cuda` | Dùng GPU nếu có |

**Kết quả** nằm trong `logs/<mode>/<config>-seed<seed>-<thời gian>/`:
- `train_episodes.csv`: mỗi episode có best cost, mức cải thiện %, số xe, km, overtime, tỷ lệ accept/fail.
- `eval.csv`: mỗi lần eval, theo từng cách argmax / stochastic: % cải thiện trung bình so với F0, chênh lệch và tỉ lệ thắng so với roulette / RAN (`docs/dsac.md` mục 10). `eval_instances.csv`: từng instance. `val_reference.csv`: mốc roulette / RAN trên val (tính một lần).
- `model/best_argmax/`, `model/best_stochastic/`: checkpoint có % cải thiện val cao nhất theo từng cách chọn action. `model/final/`: checkpoint cuối.
- `summary/`: log TensorBoard, xem bằng `tensorboard --logdir logs`.
- `config_used.yaml`: cấu hình và split đã dùng.

## 3. Cấu hình

`config/sacd.yaml` gồm `env` (horizon, SA, reward, `stage1_cache`), `gat` (checkpoint) và `sac` (hyperparameter). Bốn khối `data`, `actions`, `objective`, `search` (tham số hai giai đoạn) nằm trong **routing contract** `config/alns_contract.yaml`; cả `config/sacd.yaml` lẫn `GAT/config.yaml` trỏ tới file này qua khóa `contract`. Nhờ vậy ALNS, GAT và DSAC luôn dùng **cùng split instance, cùng action registry và cùng objective**. Loader GAT cũng từ chối checkpoint nếu registry hoặc objective lệch.

Mọi số trong config là điểm xuất phát chưa tune.

## 4. Một step của môi trường

```text
s_t, mask_t -> actor chọn a_t = (d, r, k)
  -> destroy + repair trên bản sao (tối đa repair_max_tries lần) -> validator
  -> hợp lệ: SA nhận/từ chối | hỏng: giữ incumbent, bỏ qua SA
  -> R_t = scale * [(F(S_t) - F(S_{t+1})) / F0 + beta_best*1(best mới) - lambda_fail*1(fail)]
  -> cập nhật best (so với best CŨ) -> hạ nhiệt 1 lần -> s_{t+1} từ incumbent
```

Mỗi vòng ALNS là đúng một transition trong replay. Hết `horizon` vòng thì episode kết thúc (mặc định là terminal).

## 5. Cấu trúc

```text
SAC-ALNS/
├── environment.yml      # môi trường conda
├── train.py             # entry point DSAC (--mode standalone | frozen_gat)
├── config/
│   ├── alns_contract.yaml   # routing contract dùng chung: data / actions / objective
│   └── sacd.yaml
├── GAT/                 # pretrain + Frozen GAT (xem GAT/README.md)
├── alns/                # ALNS (docs/alns.md v1.8, docs/ALNS_REMEDIATION_ROADMAP_v1.0.md)
│   └── vrp/
│       ├── routing.py       # schedule (xuất phát D4), validate_complete, F / F1, SPLIT, sa_accept
│       ├── twostage.py      # giai đoạn 1 (giảm xe) + giai đoạn 2, baseline roulette, cache giai đoạn 1
│       ├── actions.py       # ActionRegistry (72 action, D30) + OperatorBridge.try_action
│       ├── destroyopt.py    # 6 destroy, xóa đúng count lần ghé
│       ├── repairopt.py     # 3 repair, chi phí chèn Δkm + c_ot·ΔOT + c_s·ΔSPLIT
│       ├── fastinsert.py    # kiểm tra chèn O(1), vector hóa
│       ├── real_instances.py # dữ liệu thật HCM, pool, chia phần khách NPP (D10b)
│       ├── instances.py     # nạp/sinh instance, split theo instance
│       ├── contract.py      # đọc config/alns_contract.yaml
│       └── initial.py (Clarke–Wright), solution.py
└── sacd/
    ├── env.py           # AlnsEnv: 1 step = 1 vòng ALNS
    ├── state.py         # phi 12 chiều, mask, StateBuilder (có/không GAT)
    ├── model.py         # MLP actor + twin critic, masked softmax
    ├── utils.py
    ├── memory/          # replay float32 + mask, n-step, PER
    └── agent/
        ├── base.py      # vòng train theo episode, eval argmax + stochastic theo % cải thiện
        └── sacd.py      # SAC-Discrete: target có mask, soft update, save/load
```

## 6. Giới hạn hiện tại

- Dữ liệu GAT và checkpoint DSAC làm trước 08/12/2026 không dùng được nữa (registry đổi 90 → 72 action theo D30, φ đổi); loader từ chối. Cache giai đoạn 1 cũ cũng bị bỏ qua (khóa có registry).
- Tuyến tối đa 720 phút (D23, `data.max_route_duration`). Ngày T2/T4 vì vậy cần nhiều xe hơn cận dưới theo m³ (`../docs/alns.md` mục 3.8).
- Một vòng ALNS: ~18 ms (152 lần ghé) tới ~45 ms (637 lần ghé) trên máy cloud 2 nhân.
- `shared_sacd.py` (bản Atari) đã bị bỏ.
- Các lần chạy thử chỉ có vài trăm bước, đủ để kiểm tra code chạy đúng, chưa nói gì về chất lượng chính sách.

## Tham khảo

[[1]](https://arxiv.org/abs/1910.07207) Christodoulou, P. "Soft Actor-Critic for Discrete Action Settings." arXiv:1910.07207 (2019).
[[2]](https://arxiv.org/abs/1511.05952) Schaul, T. et al. "Prioritized Experience Replay." arXiv:1511.05952 (2015).
[[3]](https://arxiv.org/abs/1511.06581) Wang, Z. et al. "Dueling Network Architectures for Deep Reinforcement Learning." arXiv:1511.06581 (2015).
