# sen_anl — độ nhạy theo trọng số overtime c_ot

**Câu hỏi:** c_ot = 0,5 (1 phút overtime = 0,5 km) là giả định, không có nguồn văn liệu (Ropke & Pisinger coi thời
lượng tuyến là ràng buộc cứng). Nghiệm baseline có đổi không khi c_ot ∈ {0,1; 0,5; 1,0}? (`docs/alns.md` mục 3.3,
việc 3.)

**Cách làm.** Chạy đúng baseline roulette hai giai đoạn (`alns.vrp.twostage.run_days`, cùng code với `results/`),
chỉ đổi `objective.overtime` và `objective.id` (`_ot0.1_`, `_ot1_`), nên `contract_id` trong mọi file kết quả ghi đúng
c_ot đã dùng. c_ot có trong F1, F và chi phí chèn của repair (D21), nên giai đoạn 1 tính lại cho từng c_ot, cache riêng
`sen_anl/stage1_cot<c>.pkl` (không đụng `data/stage1_cache.pkl`). c_ot = 0,5 dùng baseline chính thức (mục 3.9).

**Output.** Không đổi cấu trúc: `summary.csv` của mỗi đợt đã có `N`, `splits`, `km`, `overtime`,
`n_routes_over_480`, `max_duration`, `F`; `routes.csv` có overtime từng tuyến; `runs/*.json` lưu nghiệm (routes) nên
mọi chỉ số khác tính lại được sau mà không phải chạy lại.

## Lệnh (từ thư mục `SAC-ALNS`)

```
python -m sen_anl.run --c_ot 0.1 --seeds 5
python -m sen_anl.run --c_ot 1.0 --seeds 5
```
Hai lệnh độc lập, chạy song song ở hai terminal được. Thời gian ước theo baseline chính thức: giai đoạn 2 cả 8 ngày
~2 giờ mỗi seed (21/09 và 23/09 chiếm ~55%), cộng giai đoạn 1 tính lại; 5 seed ≈ 10 giờ mỗi c_ot (3 seed ≈ 6 giờ).
Bị dừng: chạy bù bằng `--days ... --seed_start k --seeds m` (đợt mới, thư mục mới; compare gộp được).

Bảng so sánh:
```
python -m sen_anl.compare --runs results/20261208-1502_baseline_A results/20261208-1505_baseline_B results/20261208-1505_baseline_C results/20261208-2303_bu_21 results/20261208-2304_bu_23 results/20261208-2304_bu_25 sen_anl/results/<...>_cot0.1 sen_anl/results/<...>_cot1
```
-> `sen_anl/sensitivity.csv`: từng ngày × c_ot: số xe, tách, km, phút OT, số tuyến > 480 phút, tuyến dài nhất, F theo c_ot
riêng, và F quy về c_ot = 0,5 (cùng thước, ± sd giữa seed).

**Đọc kết quả.** Với c_ot = 0,5, OT = 0 ở 6/8 ngày; chỉ 21/09 và 23/09 có OT (~910–935 phút, do cấu trúc: tuyến bán lẻ
~29 lần ghé × 15 phút, số xe khóa ở N\*). Cần xem: (1) N\* có đổi không; (2) c_ot = 0,1 có làm xuất hiện OT ở ngày khác
(đổi OT lấy km) không; (3) mức đánh đổi km ↔ OT ở 21/23. Nếu thay đổi nhỏ, kết luận so sánh phương pháp không phụ
thuộc giả định c_ot.
