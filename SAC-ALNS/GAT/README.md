# GAT — Frozen GAT cho GAT-DSAC-ALNS

Package này lo **Giai đoạn A**: thu dữ liệu từ ALNS, pretrain encoder GAT, rồi lưu checkpoint. Nó cũng cung cấp encoder đã đóng băng để `sacd` dùng ở **Giai đoạn B**.

Thiết kế bám theo `docs/FROZEN_GAT_EXPLAINED_AND_CODING_GUIDE_v1.0.md` và `docs/SACD_ALNS_REDESIGN_ROADMAP_v1.0.md`.

## Cài đặt

Dùng chung môi trường conda của dự án (xem `SAC-ALNS/README.md`):

```bash
cd SAC-ALNS
conda env create -f environment.yml
conda activate gat-dsac-alns
```

Chỉ cần PyTorch thuần, không cần PyTorch Geometric. Lớp GATv2 được viết dạng dense trong `model.py`.

## Chạy (luôn chạy từ thư mục `SAC-ALNS`)

```bash
# 1) Thu dữ liệu: trajectory ALNS + probe action -> GAT/data/gat_records.pkl
python -m GAT.collect --config GAT/config.yaml

# 2) Pretrain encoder + auxiliary heads -> GAT/checkpoints/gat_v1/
python -m GAT.pretrain --config GAT/config.yaml
```

Để dùng instance có sẵn thay cho instance sinh ngẫu nhiên, đặt `data.instance_dir` trong `config.yaml` trỏ tới thư mục chứa file `*.pkl`. Mỗi file là một data dict cùng định dạng với `PPO-ALNS/results/instance_*.pkl`.

## Các file

| File | Vai trò |
|---|---|
| `config.yaml` | collect, graph, normalizer, encoder, heads, pretrain. Khối `data` / `actions` / `objective` lấy từ `config/alns_contract.yaml` qua khóa `contract` |
| `schema.py` | Thứ tự 15 node feature và 6 edge feature (`routing_graph_v1_proposed`) |
| `routing.py`, `operators.py`, `instances.py` | **Đã chuyển sang `alns/vrp/`** (`routing.py`, `actions.py`, `instances.py`); ở đây chỉ còn re-export để import cũ không lỗi |
| `graph_builder.py` | Dựng graph từ nghiệm hoàn chỉnh; `edge_attr[i, j]` = cạnh j → i |
| `normalization.py` | Standardize các kênh liên tục, fit chỉ trên train |
| `model.py` | `RoutingGATEncoder`: 2 lớp GATv2 dense, 4 head, residual + LayerNorm, readout mean/max order + depot → `z` 128 chiều |
| `heads.py` | Auxiliary heads nhận `z` và action → feasibility logit + delta; `pretrain_loss` |
| `collect.py` | Giai đoạn A, bước 1 |
| `dataset.py` | Dataset + `collate_graphs` (pad các graph khác kích thước) |
| `pretrain.py` | Giai đoạn A, bước 2; chọn checkpoint theo val loss nhỏ nhất |
| `checkpoint.py` | Lưu/nạp checkpoint (kiểm tra schema, hash, normalizer, registry, objective), `FrozenGraphEncoder`, `assert_encoder_excluded` |

## Liên kết với các phần còn lại

- **`alns/`**: toàn bộ logic routing nằm ở `alns/vrp/`: `routing.py` (schedule, validator, objective F, SA accept), `actions.py` (registry + `try_action`), `instances.py`, `contract.py`. GAT chỉ dựng graph và học embedding.
- **`sacd/`** (Giai đoạn B):

```python
from GAT import load_frozen_encoder, ActionRegistry, assert_encoder_excluded

encoder = load_frozen_encoder("GAT/checkpoints/gat_v1",
                              expected_registry=registry,       # phải trùng registry của sacd
                              expected_objective=cfg["objective"])
z = encoder.embed(data, state)                 # numpy float32 [128], không gradient
obs = np.concatenate([z, phi])                 # [128 + 12]
...
assert_encoder_excluded(encoder, [policy_optim, q1_optim, q2_optim, alpha_optim])
```

`encoder.artifact_id` (hash của trọng số + normalizer) nên được ghi vào replay buffer và checkpoint của DSAC. Đổi checkpoint GAT thì bắt đầu buffer mới.

## Giới hạn hiện tại (cần biết khi đọc kết quả)

1. **Degree chưa điều khiển được.** Operator legacy tự quyết số order bị xóa, nên `degrees: [null]` và registry có 6 × 3 = **18** action. Khi `destroyopt.py` nhận tham số `count`, đổi thành `[0.10, 0.20, 0.30]`; code sẽ báo lỗi nếu operator chưa hỗ trợ.
2. **Nhãn feasibility gần như luôn bằng 1.** Với dữ liệu sinh, `num_vehicles = n` và repair legacy mở route mới khi không chèn được, nên candidate gần như luôn hợp lệ (guide 13.5). Head feasibility vì thế chưa học được gì hữu ích; tín hiệu chính lúc này là delta. Muốn có failure thật thì phải giới hạn đội xe (`actions.max_vehicles`) hoặc sửa repair để báo thất bại, không ép nhãn.
3. **Behavior policy thu dữ liệu** là action ngẫu nhiên + SA, chưa phải roulette ALNS.
4. Logic routing đã nằm trong `alns/vrp/` (05/12/2026). Các lỗi còn lại của ALNS legacy: xem `docs/ALNS_REMEDIATION_ROADMAP_v1.0.md`.
5. Các hyperparameter trong `config.yaml` chưa được tune. Checkpoint có loss tốt chỉ chứng minh điều đó trên auxiliary task, không chứng minh DSAC sẽ tốt hơn.
