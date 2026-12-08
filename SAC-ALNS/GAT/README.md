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

Chỉ cần PyTorch thuần, không cần PyTorch Geometric. Lớp GATv2 chạy trên graph thưa (edge list, softmax theo node nhận) trong `model.py`.

## Chạy (luôn chạy từ thư mục `SAC-ALNS`)

```bash
# 1) Thu dữ liệu: quỹ đạo roulette giai đoạn 2 + probe action -> GAT/data/gat_records.pkl
python -m GAT.collect --config GAT/config.yaml --workers 6

# 2) Pretrain encoder + auxiliary heads -> GAT/checkpoints/gat_v2/
python -m GAT.pretrain --config GAT/config.yaml

# Kiểm tra nhanh: 2 instance mỗi split, độ sâu tới 1.000 vòng, file riêng (~2 phút với 2 tiến trình)
python -m GAT.collect --limit 2 --depths 0 100 1000 --workers 2 --output GAT/data/smoke.pkl
```

Nên tính sẵn giai đoạn 1 cho pool trước (`python -m alns.vrp.twostage --stage1_cache data/stage1_cache.pkl`);
không có cache thì mỗi instance tốn ~40 s cho giai đoạn 1.

Để dùng instance có sẵn thay cho instance sinh ngẫu nhiên, đặt `data.instance_dir` trong `config.yaml` trỏ tới thư mục chứa file `*.pkl`. Mỗi file là một data dict cùng định dạng với `PPO-ALNS/results/instance_*.pkl`.

## Các file

| File | Vai trò |
|---|---|
| `config.yaml` | collect, graph, normalizer, encoder, heads, pretrain. Khối `data` / `actions` / `objective` lấy từ `config/alns_contract.yaml` qua khóa `contract` |
| `schema.py` | Thứ tự 20 node feature và 9 edge feature, topology graph thưa (`routing_graph_v2_sparse`) |
| `routing.py`, `operators.py`, `instances.py` | **Đã chuyển sang `alns/vrp/`** (`routing.py`, `actions.py`, `instances.py`); ở đây chỉ còn re-export để import cũ không lỗi |
| `graph_builder.py` | Dựng graph thưa từ nghiệm hoàn chỉnh: `edge_index [2, E]` (gửi j, nhận i), `edge_attr [E, 9]`. Cạnh: self-loop, k-NN (k = 16, km), depot ↔ khách, cùng khách (phần D20), cùng site (D28), cung route hai chiều |
| `normalization.py` | Standardize các kênh liên tục, fit chỉ trên train bằng tổng cộng dồn (không giữ mọi graph trong RAM) |
| `model.py` | `RoutingGATEncoder`: 2 lớp GATv2 thưa, 4 head, residual + LayerNorm, readout mean/max order + depot → `z` 128 chiều. Bộ nhớ O(ΣE) |
| `heads.py` | Auxiliary heads nhận `z` và action → feasibility logit + delta tương đối; `pretrain_loss` |
| `collect.py` | Giai đoạn A, bước 1 |
| `dataset.py` | Dataset theo state (một graph + mọi action đã thử trên nó), nhãn `delta / F(S_t)`; `collate_graphs` nối graph thành batch thưa; `NodeBudgetSampler` gom batch theo tổng số node |
| `pretrain.py` | Giai đoạn A, bước 2; chọn checkpoint theo val loss nhỏ nhất; tính mean/std của z trên state train (`z_normalizer.json`) |
| `checkpoint.py` | Lưu/nạp checkpoint (kiểm tra schema, hash, normalizer, registry, objective, `contract_id`, z normalizer), `FrozenGraphEncoder` (z chuẩn hóa, cache theo nghiệm), `assert_encoder_excluded` |

## Liên kết với các phần còn lại

- **`alns/`**: toàn bộ logic routing nằm ở `alns/vrp/`: `routing.py` (schedule, validator, objective F, SA accept), `actions.py` (registry + `try_action`), `instances.py`, `contract.py`. GAT chỉ dựng graph và học embedding.
- **`sacd/`** (Giai đoạn B):

```python
from GAT import load_frozen_encoder, ActionRegistry, assert_encoder_excluded

encoder = load_frozen_encoder("GAT/checkpoints/gat_v2",
                              expected_registry=registry,       # phải trùng registry của sacd
                              expected_objective=cfg["objective"],
                              expected_contract_id=contract_id(cfg))   # alns.vrp.outputs
z = encoder.embed(data, state)                 # numpy float32 [128], đã chuẩn hóa, không gradient
obs = np.concatenate([z, phi])                 # [128 + phi_dim]
...
assert_encoder_excluded(encoder, [policy_optim, q1_optim, q2_optim, alpha_optim])
```

`encoder.artifact_id` (hash của trọng số + normalizer + z normalizer) nên được ghi vào replay buffer và checkpoint của DSAC. Đổi checkpoint GAT thì bắt đầu buffer mới.

`FrozenGraphEncoder` giữ z của nghiệm gần nhất: vòng bị từ chối hoặc repair thất bại không đổi incumbent nên
không chạy encoder lại (`n_calls` / `n_embed` để đo). Kết quả giống hệt khi không cache.

Đo trên CPU (encoder khởi tạo ngẫu nhiên, 08/12/2026), schema v2 so với v1 dense:

| Ngày | N | Cạnh / node | Embed v1 → v2 | Bộ nhớ cạnh / graph v1 → v2 | Lấy z từ cache |
|---|---|---|---|---|---|
| 19/09 | 84 | 19 | 49 → 6 ms | 0,2 → 0,06 MB | 0,06 ms |
| 25/09 | 229 | 28 | 44 → 15 ms | 1,3 → 0,23 MB | 0,12 ms |
| 23/09 | 638 | 20 | 249 → 19 ms | 9,8 → 0,45 MB | 0,22 ms |

## Giới hạn hiện tại (cần biết khi đọc kết quả)

1. **Nhãn feasibility ít thông tin.** Giai đoạn 2 khóa số xe ở N\* nên có thất bại thật, nhưng tỷ lệ khả thi vẫn cao
   (lần chạy thử 08/12: 0,77 train, 0,96 trên ngày thật). Tín hiệu chính là delta.
2. **Phân phối state pretrain = quỹ đạo baseline roulette** (từ 08/12, `docs/gat_suggest.md` mục 9): giai đoạn 2
   chạy đúng `twostage.lns` + Roulette (chỉ tắt `no_improve`), lấy 4 incumbent ở mỗi độ sâu 0, 100, 1.000, 5.000,
   15.000 vòng; chỉ pool train/val. z vì vậy học trên state của roulette, không phải state do chính DSAC tạo ra:
   ghi rõ điều này trong báo cáo. Incumbent đầu quỹ đạo có F *tăng* so với nghiệm giai đoạn 1 (SA nhiệt cao nhận
   nghiệm tệ hơn), đó là hành vi của baseline.
   **Chi phí:** mỗi instance chạy ~15.000 vòng, ~12–15 phút (đo 08/12: 1.000 vòng hết 51–68 s với 2 tiến trình).
   340 instance với 6 tiến trình ≈ 12–14 giờ. Muốn nhanh hơn: `--limit` (ít instance train hơn) hoặc bỏ độ sâu
   15.000 (`--depths 0 100 1000 5000`, ~1/3 thời gian).
3. Chưa có đặc trưng toàn cục của nghiệm trong z (số xe / N\*, tổng SPLIT, tổng OT); một phần đã có trong phi.
4. Logic routing đã nằm trong `alns/vrp/` (05/12/2026). Các lỗi còn lại của ALNS legacy: xem `docs/ALNS_REMEDIATION_ROADMAP_v1.0.md`.
5. Các hyperparameter trong `config.yaml` chưa được tune. Checkpoint có loss tốt chỉ chứng minh điều đó trên auxiliary task, không chứng minh DSAC sẽ tốt hơn.
