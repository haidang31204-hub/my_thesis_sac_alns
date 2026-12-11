# GAT — phát triển mô hình

**Phạm vi:** lập luận thiết kế và kế hoạch thực nghiệm cho nhánh Frozen GAT (phần *model development* của luận văn).
**Liên quan:** `docs/gat_suggest.md` (phân tích và danh sách sửa), `docs/changes_2026-12-08.md` mục 9–10 (đã sửa gì),
`SAC-ALNS/GAT/README.md` (cách chạy), `docs/dsac.md` mục 10 (đánh giá DSAC trong lúc train), `docs/alns.md` mục 3.9
(baseline roulette chính thức).

## So sánh

### 1. Câu hỏi cần trả lời

Nhánh GAT chỉ có giá trị nếu nó giúp DSAC chọn toán tử tốt hơn. Câu hỏi của phần so sánh:
**DSAC có z từ Frozen GAT (`frozen_gat`) có chọn toán tử tốt hơn DSAC chỉ có phi (`standalone`) không?**

Lập luận ủng hộ: phi (đặc trưng toàn cục: F / F0, nhiệt độ, lịch sử action…) không mô tả cấu trúc nghiệm, nên state
không Markov theo nghĩa chặt; z mã hóa cấu trúc (route, tách, overtime, khoảng tới cap) có thể bổ sung phần còn thiếu
(Johnn et al. 2024, GRLOS). Đây là giả thuyết, phải kiểm bằng thực nghiệm; kết quả âm cũng là kết quả báo cáo được.

### 2. Vì sao làm pilot trước khi thu đầy đủ

Thu đầy đủ (340 instance train/val, độ sâu tới 15.000 vòng) tốn khoảng 125 giờ CPU, ~20 giờ với 6 tiến trình
(ước lượng từ thời gian đo ở pilot: song bán lẻ ~400 s, vừa và ngày thường ~190 s mỗi instance tới độ sâu 5.000).
Không nên bỏ chi phí đó khi:
- chưa biết GAT có giúp DSAC không;
- contract còn có thể đổi (c_d / c_ot còn TẠM; đổi thì `contract_id` đổi và dữ liệu, checkpoint GAT, checkpoint DSAC
  đều bị loader từ chối, phải làm lại);
- thời gian của lần thu đầy đủ dồn vào phần ít giá trị: độ sâu 15.000 chỉ cho 4/20 state mỗi instance nhưng chiếm ~2/3
  thời gian; kịch bản song bán lẻ (113 instance train, ~544 node) chiếm ~60% thời gian.

**Thiết kế pilot.**

| Thành phần | Lựa chọn | Lý do |
|---|---|---|
| Instance train | 90, mẫu phân tầng 30 mỗi kịch bản (ngày thường / vừa / song bán lẻ), seed `collect.seed` | `--limit N` lấy N instance đầu danh sách (xếp theo kịch bản) nên `--limit 100` ra 93 ngày thường, 0 vừa: lệch phân phối |
| Instance val | Đủ 40 | Thước đo val giống hệt lần thu đầy đủ sau này, và giống tập val DSAC dùng để chọn checkpoint |
| Độ sâu | 0, 100, 1.000, 5.000 vòng giai đoạn 2 | Bỏ 15.000 giảm thời gian ~3 lần; đổi lại encoder không thấy nghiệm sau vòng 5.000 |
| Quỹ đạo | Giai đoạn 2 của baseline roulette (`twostage.lns`, SA D27, làm nguội theo 25.000 vòng), chỉ tắt `no_improve` | State pretrain gần với state DSAC gặp khi đánh giá (`docs/gat_suggest.md` mục 9) |
| Lưu | Từng instance vào `GAT/data/gat_pilot_parts/`, kèm ảnh chụp quỹ đạo sau độ sâu cuối | Dừng giữa chừng không mất phần đã thu; thêm 15.000 sau này chạy tiếp từ ảnh chụp thay vì thu lại 5.000 vòng đầu (kết quả giống hệt, đã kiểm tra) |

**Nguồn của các độ sâu.** Không có bài báo nào cho đúng các số này. Ngân sách 25.000 vòng theo Ropke & Pisinger (2006)
(`search.stage2.iterations`); các độ sâu rải theo thang log trong ngân sách đó; cắt ở 15.000 cho lần thu đầy đủ vì
baseline thật dừng ở 7.120–22.012 vòng do `no_improve` = 5.000, tức lần cải thiện cuối ở khoảng vòng 2.100–17.000
(`results/20261208-15*_baseline_*`). Lý do lấy nhiều độ sâu: pretrain nên thấy cùng phân phối state mà encoder gặp khi
dùng (lệch phân phối / OOD; GRLOS bàn vấn đề này khi ngân sách train ngắn hơn ngân sách đánh giá). `states_per_depth: 4`
và `record_every: 5` là giá trị khởi điểm. Cần ghi trong báo cáo: z được học trên state do roulette tạo ra, không phải
state do DSAC tạo ra.

### 3. Các bước sau khi thu xong pilot

#### Bước 1. Pretrain và kiểm tra z có mang thông tin không

```
python -m GAT.pretrain --data GAT/data/gat_pilot.pkl --checkpoint_dir GAT/checkpoints/gat_pilot
```

Dữ liệu pilot: ~2.080 state (~1.440 train, ~640 val), ~12.480 record. Mỗi record = một action thử trên một state, với
nhãn khả thi và delta tương đối (F(S) − F(S')) / F(S). Encoder nén graph nghiệm thành z (128 chiều); hai đầu phụ học
đoán hai nhãn từ z và action. Đoán được nghĩa là z chứa thông tin về nghiệm; sau đó encoder đóng băng, DSAC chỉ dùng z.

**Đọc kết quả** (`GAT/checkpoints/gat_pilot/pretraining_metrics.json`):
- mốc: `constant_delta_mae` (luôn đoán delta trung bình), `constant_feas_accuracy` (luôn đoán khả thi);
- `val delta_mae` của GAT phải thấp hơn **rõ** `constant_delta_mae`. Gần bằng nhau sau 30 epoch nghĩa là z gần như
  không mang thông tin: xem lại đặc trưng / nhãn trước khi train DSAC;
- `feas_acc` thường chỉ ngang mốc vì phần lớn action khả thi; tín hiệu chính là delta.

Kiểm tra checkpoint nạp được vào DSAC (contract_id khớp, obs = phi + z = 158 chiều; số liệu không có ý nghĩa):
```
python train.py --mode frozen_gat --gat_checkpoint GAT/checkpoints/gat_pilot --seed 0 --num_steps 300
```

#### Bước 2. Chốt cấu hình DSAC chung

So sánh chỉ công bằng khi **chỉ khác đúng một thứ: có z hay không**. Chọn `target_entropy_ratio` từ các lần train
standalone (đang dò 0.3 / 0.5) theo **val** (`argmax_improvement_pct` / `stochastic_improvement_pct` trong
`logs/standalone/<run>/eval.csv`), rồi dùng đúng giá trị đó, cùng `num_steps`, cùng seed cho frozen_gat. Không dò riêng
cho frozen_gat ở pilot: nếu dò riêng thì không tách được phần chênh do GAT và phần do tham số.

#### Bước 3. Train frozen_gat, so với standalone trên val

```
python train.py --mode frozen_gat --gat_checkpoint GAT/checkpoints/gat_pilot --seed 0 --target_entropy_ratio <te> --num_steps <như standalone>
```

Nên có ít nhất 2–3 seed cho **cả hai** chế độ; một seed mỗi bên thì chênh nhỏ có thể chỉ là ngẫu nhiên. frozen_gat chậm
hơn một chút (chạy encoder khi nghiệm đổi; z cache theo incumbent); chưa đo trên lần train dài.

So bằng `eval.csv` (cùng 40 instance val, cùng seed ALNS 10.000 + i):

| Cột | Ý nghĩa | Tốt khi |
|---|---|---|
| `*_improvement_pct` | % cải thiện trung bình so với nghiệm giai đoạn 1 | cao |
| `*_gap_vs_roulette_pct` | chênh với roulette trên cùng instance, 100 vòng | âm |
| `*_win_rate_vs_roulette`, `*_win_rate_vs_random` | tỉ lệ instance thắng | cao |

Xem cả argmax và stochastic (mỗi cách một checkpoint `best_argmax` / `best_stochastic`, `docs/dsac.md` mục 10.1).
`eval_instances.csv` cho từng instance: xem frozen_gat hơn đều hay chỉ ở vài instance / một kịch bản. Mốc roulette ở
100 vòng gần như là chọn ngẫu nhiên (roulette chưa kịp cập nhật trọng số), nên thắng mốc này chưa có nghĩa thắng ở
25.000 vòng (`docs/dsac.md` mục 10.3).

#### Bước 4. Quyết định, rồi mới đánh giá trên 8 ngày thật

**Quy tắc chốt trước khi nhìn kết quả** (đề xuất): frozen_gat hơn standalone về % cải thiện val ở mọi seed, và mức hơn
lớn hơn chênh lệch giữa các seed của cùng một chế độ.
- **Đạt:** thu đầy đủ (thêm độ sâu 15.000 bằng cách chạy tiếp từ ảnh chụp, thêm các instance train còn lại), pretrain
  lại, train DSAC chính thức.
- **Không đạt:** không thu đầy đủ. Quay lại bước 1: nếu z không mang thông tin thì sửa encoder / nhãn
  (`docs/gat_suggest.md` mục 7: đặc trưng toàn cục; bảng ý tưởng mục 3: pretrain tự giám sát). Nếu vẫn không giúp:
  báo cáo GAT như kết quả âm (thêm cấu trúc nghiệm không giúp DSAC trên dữ liệu này) — vẫn là đóng góp hợp lệ.

**Chỉ sau khi chốt** mới chạy 8 ngày test (25.000 vòng, 5 seed), bằng checkpoint của cách chọn action thắng trên val:
```
python -m sacd.evaluate --mode frozen_gat --gat_checkpoint <ckpt GAT> --checkpoint logs/frozen_gat/<run>/model/best_stochastic --stochastic --seeds 5
python -m sacd.evaluate --mode standalone --checkpoint logs/standalone/<run>/model/best_stochastic --stochastic --seeds 5
```
(bỏ `--stochastic`, dùng `best_argmax` nếu argmax thắng trên val). So với baseline roulette (`docs/alns.md` mục 3.9) và
RAN (`python -m alns.vrp.twostage --seeds 5 --selector random --name ran`). Báo riêng số xe, số lần tách, km, phút OT;
tách theo cột `held_out` (D31).

**Nguyên tắc:** mọi lựa chọn (te, argmax hay stochastic, checkpoint, có dùng GAT hay không) chốt trên val; không quay
lại sửa sau khi đã xem kết quả test.

### 4. Rủi ro và giới hạn cần ghi trong báo cáo

- Contract còn có thể đổi (c_d / c_ot TẠM): nên chốt trước lần thu đầy đủ.
- Pilot không có độ sâu 15.000: encoder chưa thấy nghiệm giai đoạn cuối; nếu thắng ở pilot vẫn nên thêm 15.000 trước khi
  train chính thức.
- z học trên quỹ đạo roulette, không phải quỹ đạo DSAC.
- Nhãn khả thi ít thông tin (tỉ lệ khả thi cao); tín hiệu chính là delta.
- Chạy collect / pretrain song song với train DSAC thì tranh CPU, thời gian dài hơn ước lượng.

### 5. Trạng thái

| Ngày | Việc |
|---|---|
| 09–10/12/2026 | Pilot collect: 106/130 instance xong (00:40–03:11 ngày 10/12; còn 24 instance ngày thường / vừa nhỏ). Chưa pretrain |
