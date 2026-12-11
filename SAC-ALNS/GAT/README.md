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

# Pilot (khoảng 3-4 giờ): 30 instance train mỗi kịch bản + đủ 40 val, bỏ độ sâu 15.000
python -m GAT.collect --per_scenario 30 --depths 0 100 1000 5000 --workers 6 --output GAT/data/gat_pilot.pkl
python -m GAT.pretrain --data GAT/data/gat_pilot.pkl --checkpoint_dir GAT/checkpoints/gat_pilot

# Kiểm tra nhanh: 2 instance mỗi split, độ sâu tới 1.000 vòng, file riêng (~2 phút với 2 tiến trình)
python -m GAT.collect --limit 2 --depths 0 100 1000 --workers 2 --output GAT/data/smoke.pkl
```

**Lưu dần / chạy tiếp:** mỗi instance thu xong được ghi vào `<output>_parts/<instance>.pkl` kèm chữ ký cấu hình
(contract_id, số state, số probe, seed, tham số SA / roulette), danh sách độ sâu đã có và **ảnh chụp quỹ đạo** ngay sau
độ sâu cuối (nghiệm hiện tại / tốt nhất, T, Roulette, hai RNG).
- Dừng giữa chừng rồi chạy lại đúng lệnh cũ: chỉ thu các instance còn thiếu.
- Thêm độ sâu lớn hơn (vd pilot `0 100 1000 5000` rồi sau thêm `15000`): chạy tiếp từ ảnh chụp ở vòng ~5.016, không
  chạy lại 5.000 vòng đầu; kết quả giống hệt chạy một lần từ 0 tới 15.000 (đã kiểm tra). Phải dùng cùng `--output`.
- Thêm độ sâu nằm giữa (vd 2.000 khi đã có tới 5.000) hoặc đổi tham số khác: instance được thu lại từ vòng 0.
**Chọn mẫu:** `--limit N` lấy N instance đầu danh sách (xếp theo kịch bản, chỉ dùng để thử nhanh); muốn tập nhỏ đại
diện thì dùng `--per_scenario k` (mẫu phân tầng theo kịch bản ngay_thuong / vua / song_ban_le, seed `collect.seed`).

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

Kế hoạch so sánh frozen_gat vs standalone và lập luận pilot: `docs/gat.md` mục So sánh.

## Giới hạn hiện tại (cần biết khi đọc kết quả)

1. **Nhãn feasibility ít thông tin.** Giai đoạn 2 khóa số xe ở N\* nên có thất bại thật, nhưng tỷ lệ khả thi vẫn cao
   (lần chạy thử 08/12: 0,77 train, 0,96 trên ngày thật). Tín hiệu chính là delta.
2. **Phân phối state pretrain = quỹ đạo baseline roulette** (từ 08/12, `docs/gat_suggest.md` mục 9): giai đoạn 2
   chạy đúng `twostage.lns` + Roulette (chỉ tắt `no_improve`), lấy 4 incumbent ở mỗi độ sâu 0, 100, 1.000, 5.000,
   15.000 vòng; chỉ pool train/val. z vì vậy học trên state của roulette, không phải state do chính DSAC tạo ra:
   ghi rõ điều này trong báo cáo. Incumbent đầu quỹ đạo có F *tăng* so với nghiệm giai đoạn 1 (SA nhiệt cao nhận
   nghiệm tệ hơn), đó là hành vi của baseline.
   **Chi phí (ước lượng, chưa đo trên instance lớn):** pool trung bình 308 node (song_ban_le ~544 node, chiếm ~60% thời
   gian), ~20 phút mỗi instance tới độ sâu 15.000; đủ 340 instance ≈ 125 giờ CPU, ~20 giờ với 6 tiến trình. Pilot
   (`--per_scenario 30`, bỏ 15.000) ≈ 3 giờ collect (đo 09/12: instance song bán lẻ 376–589 s tới độ sâu 5.000 với 6
   tiến trình). Bổ sung 15.000 sau đó chỉ chạy thêm ~10.000 vòng mỗi instance nhờ ảnh chụp.
3. Chưa có đặc trưng toàn cục của nghiệm trong z (số xe / N\*, tổng SPLIT, tổng OT); một phần đã có trong phi.
4. Logic routing đã nằm trong `alns/vrp/` (05/12/2026). Các lỗi còn lại của ALNS legacy: xem `docs/ALNS_REMEDIATION_ROADMAP_v1.0.md`.
5. Các hyperparameter trong `config.yaml` chưa được tune. Checkpoint có loss tốt chỉ chứng minh điều đó trên auxiliary task, không chứng minh DSAC sẽ tốt hơn.
