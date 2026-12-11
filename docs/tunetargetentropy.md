# Tune target entropy cho DSAC standalone

**Ngày:** 11/12/2026 · **Kết luận:** chốt **target_entropy_ratio = 0,3** (entropy mục tiêu = 0,3 · log 72 ≈ 1,28 nats). Đã đặt làm mặc định trong `config/sacd.yaml`.
Tài liệu liên quan: `docs/dsac.md` mục 9.1 (vì sao phải tune), 10.1–10.3 (cách đánh giá trên val), 10.6 (quy trình 70.000 bước).

---

## 1. Thiết lập

| Mục | Giá trị |
|---|---|
| Phương pháp | DSAC standalone (state φ 30 chiều, 72 action, reward ΔF/F0), `config/sacd.yaml` |
| Giá trị thử | ratio ∈ {0,3; 0,5; 0,7; 0,98}, entropy mục tiêu = ratio · log 72 |
| Ngân sách | 70.000 bước train, seed 0 (te0.3: 65.000 bước, xem mục 6) |
| Dữ liệu train | 300 instance pool train (sinh từ 5 ngày 17, 18, 21, 22, 24/09; D31), episode 100 vòng ALNS |
| Dữ liệu chọn | 40 instance pool val, mỗi 5.000 bước, theo **cả argmax và stochastic** (mục 10.1), seed env cố định 10.000 + i |
| Chỉ số | % cải thiện trung bình so với F0 sau 100 vòng (mục 10.2); kèm mức chênh và tỉ lệ thắng so với roulette / RAN chạy cùng điều kiện (mục 10.3) |
| Mốc trên val | roulette 15,58%, RAN 16,29% (cùng một `val_reference.csv` cho cả 4 lần chạy) |
| 8 ngày thật | **không dùng** khi tune |

Thư mục log: `logs/standalone/sacd-te0.3-seed0-20261210-003000`, `sacd-te0.5-seed0-20261210-110451`, `sacd-te0.7-seed0-20261210-215118`, `sacd-te0.98-seed0-20261210-235404`.
Thời gian train trên máy người dùng: te0.3 2,5 giờ (65k, máy tắt), te0.5 3,1 giờ, te0.7 2,0 giờ, te0.98 1,8 giờ.

## 2. Kết quả trên val

Để giảm nhiễu giữa các lần eval, so sánh chính dùng **trung bình 7 lần eval từ bước 35.000 đến 65.000** (bước chung của cả 4 lần chạy; giai đoạn % cải thiện đã ổn định), bên cạnh giá trị tốt nhất.

| Ratio | Cách chọn | Tốt nhất (bước) | **TB 35k–65k** | Độ lệch giữa các lần eval | So roulette (TB 35k–65k) | Thắng roulette (TB) |
|---|---|---|---|---|---|---|
| **0,3** | argmax | **21,19%** (50k) | **20,37%** | 0,68 | **−5,66%** | 89% |
| **0,3** | stochastic | **20,77%** (50k) | **20,24%** | 0,49 | **−5,52%** | 86% |
| 0,5 | argmax | 20,91% (70k) | 20,00% | 0,48 | −5,20% | 86% |
| 0,5 | stochastic | 20,54% (55k) | 19,64% | 0,66 | −4,73% | 83% |
| 0,7 | argmax | 20,65% (60k) | 20,12% | 0,37 | −5,33% | 85% |
| 0,7 | stochastic | 20,19% (40k) | 19,23% | 0,56 | −4,30% | 76% |
| 0,98 | argmax | 15,56% (5k) | 10,24% | 2,48 | +6,91% | 20% |
| 0,98 | stochastic | 16,40% (5k) | 15,16% | 0,57 | +0,76% | 46% |

(So roulette âm = DSAC tốt hơn. Roulette 15,58%, RAN 16,29%.)

![Eval trên val theo bước train](figures/tune_entropy_eval.png)

**Kiểm định có cặp** (Wilcoxon signed-rank, 40 instance val; mỗi instance lấy % cải thiện trung bình qua các lần eval 35k–65k):

| Cặp | argmax: Δ (thắng / 40, p) | stochastic: Δ (thắng / 40, p) |
|---|---|---|
| 0,3 vs 0,5 | +0,37 (19, p = 0,51) | **+0,60 (26, p = 0,015)** |
| 0,3 vs 0,7 | +0,25 (22, p = 0,22) | **+1,01 (31, p < 0,001)** |
| 0,5 vs 0,7 | −0,12 (22, p = 0,83) | +0,41 (26, p = 0,055) |
| 0,3 / 0,5 / 0,7 vs 0,98 | +9,8 đến +10,1 (39–40, p < 0,001) | +4,1 đến +5,1 (36–37, p < 0,001) |

Argmax so với stochastic trong cùng ratio: 0,3: +0,13 (p = 0,77, không khác); 0,5: +0,36 (p = 0,024); 0,7: +0,89 (p < 0,001); 0,98: −4,92 (p < 0,001).

## 3. Quá trình học

![Entropy, α và Q theo bước train](figures/tune_entropy_training.png)

| Ratio | entropy / log 72 (60k–65k) | α (60k–65k) | Q trung bình (60k–65k) |
|---|---|---|---|
| 0,3 | 0,30 | 0,027 | 6,9 |
| 0,5 | 0,50 | 0,049 | 8,9 |
| 0,7 | 0,70 | 0,105 | 16,6 |
| 0,98 | 0,98 | 35,9 (đỉnh **264** ở ~30k) | 8.258 (đỉnh **~33.000**) |

- Với 0,3 / 0,5 / 0,7, entropy hội tụ đúng mục tiêu sau ~5.000–10.000 bước, α giảm dần và ổn định, Q ổn định ở mức cùng bậc với tổng reward của một episode (reward chuẩn hóa theo F0, 1 đơn vị = 1% F0). Quá trình học bình thường.
- Với **0,98**, mục tiêu gần bằng entropy tối đa: policy gần như phải chọn đều 72 action. Để giữ entropy đó, α tăng tới **264**, phần thưởng entropy (α · H) lấn át reward thật (cỡ 0,5–4 mỗi bước), Q phình tới ~33.000 và critic gần như chỉ học giá trị của entropy. Kết quả: stochastic ≈ chọn ngẫu nhiên (15,2%, ngang roulette / RAN), còn argmax **tệ hơn cả RAN** (10,2%) vì action có xác suất cao nhất của một phân phối gần đều được chọn theo nhiễu chứ không theo chất lượng.

## 4. Quyết định: ratio = 0,3

1. **Tốt nhất ở cả hai cách chọn action:** cao nhất về giá trị tốt nhất (21,19% / 20,77%) và về trung bình ổn định 35k–65k (20,37% / 20,24%); hơn roulette ~5,6% và thắng roulette ở ~87% instance val.
2. **Có ý nghĩa thống kê khi lấy mẫu:** ở chế độ stochastic, 0,3 hơn 0,5 (p = 0,015) và hơn 0,7 (p < 0,001). Ở argmax, 0,3 không kém 0,5 / 0,7 (chênh +0,25 đến +0,37, không có ý nghĩa thống kê).
3. **Không nhạy với cách chọn action:** với 0,3, argmax và stochastic gần như bằng nhau (+0,13, p = 0,77), nên kết luận không phụ thuộc việc báo cáo bằng cách nào. Với 0,5 và 0,7, stochastic kém argmax rõ hơn (phân phối phẳng hơn nên lấy mẫu hay rơi vào action yếu).
4. **0,98 (giá trị mặc định của SAC-Discrete) bị loại rõ ràng:** critic mất ổn định (α 264, Q ~33.000) và không học được policy có ích. Đây là bằng chứng cụ thể cho nhận định ở mục 9.1 của `docs/dsac.md`: mục tiêu 0,98 · log|A| quá cao với bài toán chọn toán tử này.

**Cách viết trong báo cáo:** "Hệ số entropy mục tiêu được chọn trong {0,3; 0,5; 0,7; 0,98} trên 40 instance validation (70.000 bước, seed 0). Giá trị 0,3 cho % cải thiện trung bình cao nhất ở cả chính sách argmax và lấy mẫu, hơn 0,5 và 0,7 có ý nghĩa khi lấy mẫu (Wilcoxon p = 0,015 và p < 0,001); giá trị mặc định 0,98 của SAC-Discrete làm α tăng tới 264, critic phân kỳ, và chính sách không tốt hơn chọn ngẫu nhiên."

## 5. Việc tiếp theo

1. **Train cấu hình cuối:** ratio 0,3, 100.000 bước, seed 0, 1, 2 (`docs/dsac.md` mục 10.6). Bị ngắt thì `--resume_run`.
   ```powershell
   python train.py --mode standalone --seed 0 --target_entropy_ratio 0.3
   python train.py --mode standalone --seed 1 --target_entropy_ratio 0.3
   python train.py --mode standalone --seed 2 --target_entropy_ratio 0.3
   ```
   (0,3 đã là mặc định trong `config/sacd.yaml`, có thể bỏ cờ `--target_entropy_ratio`; giữ cờ để thư mục log ghi rõ `-te0.3`.)
2. **Chọn cách argmax / stochastic** trên val của 3 model cuối theo quy tắc mục 10.1 (ở bản tune hai cách gần như bằng nhau, nên chọn theo kết quả val của model cuối, không theo test).
3. **Đánh giá trên 8 ngày thật** (25.000 vòng, 5 seed) và chạy baseline RAN; báo cáo tách nhóm held-out (19, 23, 25/09).
4. DSAC-GAT dùng **cùng ratio 0,3** để so sánh chỉ khác state.

## 6. Giới hạn

- **Một seed** cho mỗi ratio. Độ lệch giữa các lần eval của cùng một lần chạy là 0,4–0,7 điểm %, cùng cỡ với chênh lệch giữa 0,3 / 0,5 / 0,7 ở argmax, nên khác biệt giữa ba giá trị này là nhỏ; chỉ khác biệt với 0,98 là rất lớn. 3 seed của cấu hình cuối sẽ cho biết độ biến thiên giữa các lần train.
- **0,3 là đầu dưới của lưới.** Chưa thử 0,1–0,2. Xu hướng 0,7 → 0,5 → 0,3 tăng nhẹ ở stochastic nên giá trị thấp hơn có thể tốt hơn chút ít, nhưng entropy quá thấp làm policy dễ dồn vào ít action và mất đa dạng hóa khi chạy 25.000 vòng (`docs/dsac.md` mục 10.1). Nếu còn thời gian có thể thử thêm 0,2 làm kiểm tra độ nhạy; không bắt buộc.
- **te0.3 chạy 65.000 bước** (máy tắt ở ~70.000, mục 10.5) trong khi ba giá trị kia chạy 70.000. So sánh dùng cửa sổ chung 35k–65k nên không bị ảnh hưởng; giá trị tốt nhất của te0.3 có ít hơn một lần eval.
- **Đánh giá ở 100 vòng.** Ở mốc này roulette gần như chưa kịp thích nghi (trọng số cập nhật mỗi 100 vòng), nên "hơn roulette 5,6%" ở val chưa phải là kết quả chính; kết luận DSAC so với baseline phải lấy từ 8 ngày thật, 25.000 vòng.
