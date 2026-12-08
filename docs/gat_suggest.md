# GAT: còn thiếu gì, nên sửa gì, tương tác với DSAC (08/12/2026)

Phân tích code `SAC-ALNS/GAT/` và phần dùng GAT trong `sacd/` (state, env, selector), đối chiếu với các bài trong
"Tài liệu cho Thesis". **Chưa sửa code.** Số đo chạy trong `thesis_env2` (torch 2.15 CPU) với encoder khởi tạo ngẫu
nhiên (chỉ để đo thời gian / bộ nhớ, không nói gì về chất lượng).

> **Cập nhật 08/12/2026 (alns.md v1.19):** đã sửa mục 1, 2, 3, 4, 5, 6, 8 (z chuẩn hóa bằng thống kê train, không
> dùng adapter). Chi tiết: `docs/changes_2026-12-08.md` mục 9. Còn mở: mục 7, 9, 10 (báo theo thời gian), 11, 12.
> **Cập nhật 08/12/2026 (alns.md v1.21):** đã sửa mục 9 (thu trên quỹ đạo roulette, độ sâu 0–15.000) và mục 12
> (không thu split test). Chi tiết: `docs/changes_2026-12-08.md` mục 10.

## 0. Hiện trạng: pipeline đã đủ khâu

collect (D27 SA) → pretrain (BCE feasible + Huber delta) → checkpoint (manifest, hash, normalizer, registry,
objective) → `FrozenGraphEncoder` (no_grad, luôn eval) → `StateBuilder` nối `[z (128) || phi]` → DSAC;
`assert_encoder_excluded` bảo đảm GAT không nằm trong optimizer SAC. Về cấu trúc, ablation
ALNS / DSAC / DSAC + Frozen GAT chạy được. Vấn đề nằm ở **quy mô, nhãn, đặc trưng và cách nối với DSAC**.

## 1. Số đo

| Ngày | Số node N | Dựng graph | Một lần embed (CPU) | edge_attr / graph | Tensor GATv2 một lớp, batch 32 |
|---|---|---|---|---|---|
| 19/09 | 84 | ~0 ms | 49 ms | 0,2 MB | 0,1 GB |
| 25/09 | 229 | 1 ms | 44 ms | 1,3 MB | 0,4 GB |
| 23/09 | 638 | 5 ms | **249 ms** | 9,8 MB | **3,3 GB** |

Một vòng ALNS ngày lớn mất ~45–90 ms, nên embed ở mỗi vòng làm DSAC + GAT chậm khoảng **3–5 lần** trên ngày T2/T4.

## 2. Vấn đề, theo mức ưu tiên

### Ưu tiên 1: chặn được việc pretrain / chạy thật

1. **Bộ nhớ O(N²) khi pretrain.** Encoder dense dựng tensor `[B, N, N, heads, C]`. Pool D31 có 40% kịch bản T2/T4
   (317–529 bán lẻ + NPP đã chia phần, N ≈ 500–650). Batch 32 với N = 638: 3,3 GB cho **một** tensor trung gian; mỗi
   lớp có vài tensor như vậy và backward giữ lại cả hai lớp, nên cần vài chục GB RAM. `GraphRecordDataset` còn cache
   nguyên `edge_attr` N×N×6 của **mọi** state (~14.000 state × tới 10 MB), và normalizer fit trên toàn bộ graph train
   cùng lúc. → Không chạy được trên laptop.
   *Sửa:* (a) graph thưa: k-NN tĩnh (k = 16–32 theo km) + cung thật của route (DAC-ALNS dùng đúng kiểu này; GRLOS chỉ
   dùng cung trong tour); (b) gom batch theo tổng số node thay vì số graph; (c) không cache graph, dựng lại khi lấy
   mẫu (dựng graph chỉ 1–5 ms); (d) fit normalizer bằng thống kê cộng dồn.
2. **Nhãn delta không cùng thang giữa các instance.** `delta = F(S_t) − F(S')` tính bằng km-tương-đương, chia cho
   `c_delta` = trung bình |delta| trên toàn train. Ngày T2/T4 (F ~3.000) lấn át ngày thường (F ~600), và head phải học
   thang của F thay vì chất lượng action. DSAC thì đã chuẩn hóa reward theo F0.
   *Sửa:* nhãn tương đối `delta / F(S_t)` (cùng nghĩa với reward DSAC), `c_delta` tính trên nhãn tương đối.
3. **Embed lại ở mọi vòng, kể cả khi incumbent không đổi.** `env._observe` và `PolicySelector.pick` gọi
   `encoder.embed` mỗi vòng. Phần lớn vòng bị từ chối hoặc repair thất bại (trong lần chạy thử, "rejected" chiếm
   ~60–85% mỗi operator), nên nghiệm giữ nguyên mà vẫn tốn 249 ms/vòng ở ngày lớn.
   *Sửa:* cache z theo incumbent: chỉ embed lại khi nghiệm được nhận (accepted / better / best). Kết quả giữ nguyên
   hoàn toàn, chỉ nhanh hơn.
4. **Loader không kiểm tra đủ contract.** Checkpoint chỉ so `registry_id` và objective. D23 (cap), D20 (chia phần),
   D28 (`site_key`), D31 (`pool_fit_days`) đổi dữ liệu / hành vi nhưng checkpoint cũ vẫn nạp được.
   *Sửa:* lưu `contract_id` (đã có ở `alns/vrp/outputs.contract_id`) vào manifest và so khi nạp.

### Ưu tiên 2: đặc trưng thiếu so với hàm mục tiêu của luận văn

5. **Encoder không "thấy" việc tách khách (SPLIT, c_s = 20) và gộp lần ghé (D28).** Schema v1 không có quan hệ
   "cùng `customer_key`" hay "cùng site". Các phần D20 chỉ nhận ra qua khoảng cách 0, nhưng các mã khác nhau cùng điểm
   (D28) cũng có khoảng cách 0, nên encoder không phân biệt được.
   *Sửa (schema v2):* thêm cạnh `same_customer`, `same_site`; đặc trưng node `n_routes_of_customer − 1` (số lần tách
   của khách), `is_part`. Đổi schema thì phải đổi `SCHEMA_ID`.
6. **Thiếu đặc trưng overtime / cap.** Có `route_duration` nhưng không có phần vượt 480 hay khoảng còn tới 720.
   *Sửa:* thêm `route_overtime = max(0, H_r − 480)/H_ref`, `cap_slack = (720 − H_r)/H_ref`.
7. **Không có đặc trưng toàn cục của nghiệm** (số xe so với N\*, tổng SPLIT, tổng OT). Một phần đã nằm trong phi
   (F / F0), nhưng GRLOS và DAC-ALNS đều nối thêm đặc trưng toàn cục vào embedding.

### Ưu tiên 3: nối GAT với DSAC

8. **Thang của z và phi lệch nhau.** z = đầu ra tuyến tính của readout (max |z| ~0,9, ‖z‖ ~3,7, 128 chiều), phi ∈ [0, 1]
   (31 chiều sau khi `state.py` thêm one-hot và tần suất). Policy / critic không có lớp chuẩn hóa đầu vào, nên z dễ lấn
   át phi.
   *Sửa:* lưu mean/std của z trên state train vào checkpoint và chuẩn hóa z trong `FrozenGraphEncoder`, hoặc thêm một
   lớp adapter nhỏ có học (Linear 128→32 + LayerNorm, **thuộc SAC**, GAT vẫn frozen). Ablation vẫn công bằng vì
   standalone không có z.
9. **State để pretrain khác state DSAC gặp khi đánh giá.** collect chỉ lấy 200 vòng đầu kể từ nghiệm giai đoạn 1,
   với action ngẫu nhiên. DSAC train mỗi episode 100 vòng nhưng đánh giá tới 25.000 vòng, khi nghiệm đã tốt hơn nhiều.
   *Sửa:* thu state trên quỹ đạo của baseline roulette ở nhiều độ sâu (ví dụ vòng 0, 100, 1.000, 5.000, 25.000), vẫn
   chỉ trên pool train/val (không chạm 8 ngày test). Ghi rõ trong báo cáo z được học trên phân phối nào.
10. **So sánh theo thời gian bất lợi cho GAT.** Mục 9.8 yêu cầu báo theo cùng số vòng *và* cùng thời gian. Với 249 ms
    mỗi lần embed, DSAC + GAT sẽ chạy ít vòng hơn hẳn trong cùng ngân sách giây. Mục 3 (cache z) và mục 1 (graph thưa)
    giảm thiệt hại này; vẫn nên báo cả hai cách.

### Dọn nhỏ

11. `GAT/instances.py`, `operators.py`, `routing.py` (shim) và `sacd/agent/shared_sacd.py` vẫn còn, dù `alns.md` v1.12
    ghi đã xóa.
12. `collect` thu cả split test (8 ngày thật). Pretrain không dùng nên không rò rỉ. Có thể bỏ để tiết kiệm thời gian,
    hoặc dùng để báo độ chính xác dự đoán trên ngày held-out (D31).

## 3. Ý tưởng từ tài liệu

| Bài | Nội dung liên quan | Gợi ý cho luận văn |
|---|---|---|
| Johnn et al. (2024), GRLOS, *Computers & OR* 172 | GAT 3 lớp, embedding 32, **sum pooling**; đặc trưng tối giản (x, y, demand, tour_id, pos_id, tw, service; cạnh = khoảng cách tới node kế tiếp trong tour); train trên Solomon ≤ 100 node, dùng thẳng cho GH 200–1.000 node. GNN học end-to-end bằng RL (không frozen). Chỉ ra state chỉ có đặc trưng toàn cục (như phi) vi phạm giả định Markov. Đề xuất cách giảm OOD khi budget train ngắn hơn budget đánh giá | Ủng hộ graph thưa và "train nhỏ, dùng lớn". Đây là lập luận chính cho nhánh GAT: phi không Markov, z bổ sung thông tin cấu trúc nghiệm. Có thể nêu "GAT fine-tune bằng RL" như hướng mở rộng (khác thiết kế frozen) |
| DAC-ALNS (Dual-actor-critic) | GCN 2 lớp, **k-NN tĩnh + cung route động**, pooling trung bình có trọng số attention + max; tách state destroy (g) và state repair (g' tính trên nghiệm đã destroy + ρ + id destroy). Bản DAC-T train nhỏ, **frozen** khi suy luận, vẫn chuyển được sang instance lớn | Ủng hộ đúng thiết kế frozen của luận văn và graph thưa. Nếu làm policy tách destroy/repair (dsac_suggest mục 4), có thể cho actor repair thêm ρ và id destroy (không cần graph nghiệm dở) |
| Voigt (2025), review 211 bài ALNS, *EJOR* 322 | Removal theo chuỗi (string / sequence, SISR) hiệu quả nhất; insertion có "nhìn trước" (regret) tốt nhất; không nên chỉ dựa vào adaptive layer mà nên thử bỏ operator kém | Portfolio hiện có string, sequence, regret: khớp khuyến nghị. Số liệu tần suất / kết quả operator (chart 3) có thể dùng để bàn việc bỏ operator kém, như D30 đã làm với degree 0.50 |
| Kool et al. (2019), Attention learn to solve routing | Attention có thể chạy trên graph thưa và cục bộ để mở rộng quy mô | Củng cố mục 1 (k-NN) |
| Zhou et al., GNN review (mục 5.2) | Pretrain tự giám sát / contrastive cho GNN | Phương án thay nhãn feasible (ít thông tin, ~0,88 là 1): pretrain contrastive giữa hai nghiệm gần nhau, hoặc dự đoán thành phần (SPLIT, km, OT) của nghiệm |

## 4. Thứ tự đề xuất

1. Graph thưa k-NN + route arcs, gom batch theo số node, bỏ cache graph (mục 1). Schema v2 thêm cạnh cùng khách /
   cùng site và đặc trưng OT / cap (mục 5–6). Làm cùng lúc vì đều đổi schema.
2. Nhãn delta tương đối (mục 2); `contract_id` trong checkpoint (mục 4).
3. Cache z theo incumbent trong env và selector (mục 3); chuẩn hóa z hoặc adapter (mục 8).
4. collect trên quỹ đạo roulette nhiều độ sâu (mục 9).
5. Sau đó mới collect → pretrain → train DSAC (GĐ7).
