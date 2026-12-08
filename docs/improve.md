# Đề xuất cải tiến có bằng chứng

**Tạo:** 08/12/2026. Mỗi mục là một đề xuất thay đổi mô hình, kèm thực nghiệm và số liệu để viết vào báo cáo. Đề xuất chỉ được áp dụng khi chốt và ghi thành quyết định D-số trong `docs/alns.md`.

---

## 1. Thu hẹp degree (tỉ lệ khách bị xóa) từ {0,1 … 0,5} xuống {0,1 … 0,4}

**Trạng thái:** **đã áp dụng 08/12/2026 (D30, `docs/alns.md` v1.17)**. Contract: `degrees: [0.10, 0.20, 0.30, 0.40]` (72 action). Trước đó: `[0.10 … 0.50]`, 90 action.

### 1.1. Nội dung
Bỏ degree 0,5. Action còn 6 destroy × 3 repair × 4 degree = **72** (thay vì 90). Mọi thứ khác giữ nguyên: `max_remove` 100 (D19), objective v17, SA, dừng sớm.

### 1.2. Lý do (tóm tắt để đưa vào báo cáo)
1. **Degree 0,5 trùng với degree khác trên phần lớn dữ liệu.** Vì số khách bị xóa bị chặn trên ở 100 (D19, theo Ropke & Pisinger 2006), mọi degree có ρ·n ≥ 100 đều xóa **đúng 100** lần ghé. Với n ≥ 250 node thì 0,4 và 0,5 cho cùng một action; với n ≥ 500 thì 0,2–0,5 trùng nhau.
2. **Degree càng lớn thì vòng ALNS càng tốn và càng ít hiệu quả.** Trên 8 ngày thật × 3 seed × 5.000 vòng: từ 0,1 lên 0,5, tỉ lệ thất bại tăng 5,5% → 11,5%, tỉ lệ tạo best mới giảm 1,51% → 0,72%, tỉ lệ bị SA từ chối tăng 37,1% → 77,8%, thời gian mỗi vòng tăng 17,1 → 51,3 ms (gấp 3 lần).
3. **Bỏ 0,5 không làm kết quả xấu đi.** A/B có cặp (cùng ngày, cùng seed, cùng nghiệm giai đoạn 1): F trung bình chênh −0,47% nghiêng về bản bỏ 0,5 (trung vị −0,03%); bản bỏ 0,5 tốt hơn ở 13/24 cặp, kém ở 10, hòa 1. Khác biệt **không có ý nghĩa thống kê** (Wilcoxon p = 0,48). Bản bỏ 0,5 chạy nhanh hơn 10% cho cùng số vòng. Lần chạy trước trên code trước D28/D29 cho cùng kết luận (−0,38%, p = 0,29, nhanh hơn 11%).
4. **Với DSAC:** không gian action nhỏ hơn 20%, và không còn action trùng nhau. Action trùng làm agent tốn lượt khám phá cho cùng một hành vi và làm sai mục tiêu entropy (ratio · log|A| tính như thể 90 action đều khác nhau).

**Cách viết trong báo cáo:** "Degree 0,5 được loại vì (i) trùng lặp với degree 0,4 trên các instance từ 250 node do trần 100 khách / lần xóa, (ii) có tỉ lệ thất bại và từ chối cao nhất, chi phí mỗi vòng gấp 3 lần degree 0,1, và (iii) thực nghiệm A/B có cặp không cho thấy loại nó làm giảm chất lượng (Wilcoxon p = 0,48), trong khi giảm 10% thời gian chạy."

**Không được viết:** "bỏ 0,5 làm nghiệm tốt hơn". Số liệu chưa chứng minh điều đó (p = 0,48, nhiễu giữa các seed 2–5% lớn hơn khác biệt giữa hai cấu hình).

### 1.3. Bằng chứng 1: số lần ghé bị xóa thực tế
`count = min(n, max(1, ⌈ρ·n⌉), 100)` (`OperatorBridge.removal_count`), n = số node (phần của khách, D20).

| Ngày | n | ρ = 0,1 | 0,2 | 0,3 | 0,4 | 0,5 | Số mức khác nhau |
|---|---|---|---|---|---|---|---|
| 17.09 | 152 | 16 | 31 | 46 | 61 | 76 | 5 |
| 18.09 | 140 | 14 | 28 | 42 | 56 | 70 | 5 |
| 19.09 | 83 | 9 | 17 | 25 | 34 | 42 | 5 |
| 21.09 | 538 | 54 | **100** | **100** | **100** | **100** | 2 |
| 22.09 | 121 | 13 | 25 | 37 | 49 | 61 | 5 |
| 23.09 | 637 | 64 | **100** | **100** | **100** | **100** | 2 |
| 24.09 | 145 | 15 | 29 | 44 | 58 | 73 | 5 |
| 25.09 | 228 | 23 | 46 | 69 | 92 | **100** | 5 (0,5 gần 0,4) |

Pool dùng để train DSAC (`data/pool.json` sinh lại theo D31, chỉ từ 5 ngày fit; đo lại 08/12/2026 chiều):

| Tập | Số instance | Node min / trung vị / max | n ≥ 200 (0,5 xóa 100) | n ≥ 250 (0,4 ≡ 0,5) | n ≥ 500 (0,2–0,5 trùng nhau) |
|---|---|---|---|---|---|
| train | 300 | 77 / 204 / 661 | 156 (52%) | 125 (42%) | 87 (29%) |
| val | 40 | 93 / 178 / 610 | 12 (30%) | 10 (25%) | 7 (18%) |

→ Trên 42% số instance train, 18 trong 90 action (mọi action có degree 0,5) là **bản sao** của action degree 0,4; với 52% instance, degree 0,5 đã bị trần chặn ở 100. Pool cũ (trước D31, sinh từ cả 8 ngày, trung vị 251 node) cho các tỉ lệ 67% / 52% / 36%; lý do bỏ 0,5 ban đầu dùng số 52% của pool cũ.

### 1.4. Bằng chứng 2: hiệu quả từng degree (roulette, 90 action)
Cấu hình: code sau D28/D29 (08/12/2026), baseline roulette giai đoạn 2, 5.000 vòng (làm nguội tự chỉnh theo 5.000 vòng), 8 ngày thật × seed 0–2, cùng nghiệm giai đoạn 1 (cache seed 0, D26). Roulette chọn degree **đều ngẫu nhiên**, nên mỗi degree được dùng ~24.000 lần và các tỉ lệ so sánh được trực tiếp.

| Degree | Lần dùng | Thất bại % | Best mới % | Tốt hơn current % | Nhận nghiệm tệ hơn % | Bị từ chối % | Phần số lần có best mới % | Phần tổng mức giảm F_best % | ms / vòng |
|---|---|---|---|---|---|---|---|---|---|
| 0,1 | 23.999 | 5,45 | 1,51 | 10,35 | 45,56 | 37,13 | 29,3 | 17,5 | 17,1 |
| 0,2 | 23.976 | 8,71 | 0,97 | 7,32 | 23,77 | 59,22 | 18,8 | 16,9 | 30,6 |
| 0,3 | 24.235 | 9,16 | 1,10 | 6,06 | 14,05 | 69,63 | 21,6 | 27,0 | 37,9 |
| 0,4 | 23.986 | 10,61 | 0,85 | 4,74 | 8,58 | 75,22 | 16,5 | 18,9 | 45,9 |
| 0,5 | 23.804 | 11,49 | 0,72 | 4,11 | 5,91 | 77,76 | 13,8 | 19,7 | 51,3 |

Đọc bảng:
- Tỉ lệ tốt hơn current, nhận nghiệm tệ hơn giảm đều theo degree; best mới giảm gần đều (0,3 nhỉnh hơn 0,2); thất bại, bị từ chối và thời gian tăng đều. Degree 0,5 tệ nhất ở cả bốn chỉ số: best mới, thất bại, bị từ chối, thời gian.
- **Điểm cần nói thật trong báo cáo:** tính theo *mức* giảm F_best, degree 0,5 vẫn góp ~20%, đúng bằng phần nó được dùng (0,1 chỉ góp 17,5% dù tạo nhiều best mới nhất). Nghĩa là 0,5 ít khi tạo best mới, nhưng mỗi lần tạo thì giảm nhiều hơn (thường ở đầu lần chạy, khi nghiệm còn xa tối ưu và mọi degree đều dễ cải thiện). Bảng này không đủ để nói 0,5 vô dụng. Lập luận bỏ 0,5 dựa vào trùng lặp (1.3), chi phí (bảng này) và A/B (1.5).

Thất bại % theo ngày (thất bại = repair không xếp lại hết khách vào N\* xe đã khóa):

| Ngày | 0,1 | 0,2 | 0,3 | 0,4 | 0,5 |
|---|---|---|---|---|---|
| 17.09 | 3,2 | 5,1 | 4,9 | 3,6 | 2,2 |
| 18.09 | 1,8 | 4,5 | 4,6 | 4,1 | 2,9 |
| 19.09 | 0,6 | 1,8 | 4,9 | 16,4 | **32,4** |
| 21.09 | 1,2 | 3,2 | 2,6 | 2,5 | 2,3 |
| 22.09 | 1,5 | 2,9 | 3,0 | 2,6 | 1,4 |
| 23.09 | 28,3 | 41,1 | 41,5 | 42,9 | 40,8 |
| 24.09 | 1,3 | 2,8 | 4,0 | 3,4 | 3,1 |
| 25.09 | 5,0 | 8,5 | 9,0 | 8,2 | 7,2 |

- Ngày 19 (8 xe, N\* = lb, xe gần đầy): xóa 42/83 lần ghé thì gần 1/3 số lần không xếp lại được.
- Ngày 23: 0,2–0,5 cùng xóa 100 nên tỉ lệ thất bại gần như bằng nhau (~41–43%), đúng như dự đoán từ 1.3.
- Ở các ngày khác thất bại thấp và không tăng rõ theo degree: lý do bỏ 0,5 **không** nằm ở thất bại trên mọi ngày, mà ở chi phí và trùng lặp.

### 1.5. Bằng chứng 3: A/B có cặp {0,1–0,5} và {0,1–0,4}
Cùng cấu hình như 1.4, chỉ khác danh sách degree trong giai đoạn 2. Hai bản xuất phát từ **cùng nghiệm giai đoạn 1** và cùng seed, nên ghép cặp được.

| Ngày | F1 (sau giai đoạn 1) | F tb, 0,1–0,5 | F tb, 0,1–0,4 | ΔF % tb (4 − 5) | Cặp bản 4 thắng / thua | Giây, 0,1–0,5 | Giây, 0,1–0,4 |
|---|---|---|---|---|---|---|---|
| 17.09 | 1.786,4 | 1.080,8 | 1.064,3 | −1,52 | 2 / 0 (1 hòa) | 155,5 | 132,0 |
| 18.09 | 1.260,4 | 931,1 | 914,2 | −1,80 | 2 / 1 | 103,4 | 88,4 |
| 19.09 | 688,8 | 589,3 | 584,3 | −0,85 | 2 / 1 | 47,5 | 43,4 |
| 21.09 | 3.086,1 | 2.368,7 | 2.369,4 | +0,04 | 2 / 1 | 280,5 | 276,1 |
| 22.09 | 1.486,4 | 980,6 | 971,8 | −0,88 | 2 / 1 | 93,5 | 73,1 |
| 23.09 | 4.556,8 | 3.259,0 | 3.268,8 | +0,32 | 1 / 2 | 322,3 | 317,0 |
| 24.09 | 1.299,1 | 1.102,0 | 1.116,6 | +1,32 | 1 / 2 | 116,3 | 94,9 |
| 25.09 | 3.014,9 | 1.899,2 | 1.892,1 | −0,36 | 1 / 2 | 342,1 | 284,2 |
| **Tổng** | | | | **−0,47** (trung vị −0,03) | **13 / 10** (1 hòa) | **4.383** | **3.928** |

- % cải thiện so với F1: 27,25% (0,1–0,5) và 27,56% (0,1–0,4).
- Kiểm định: Wilcoxon signed-rank trên 24 cặp p = 0,48; kiểm định dấu p = 0,68 → **không khác biệt có ý nghĩa**.
- Thời gian giai đoạn 2 giảm 10,4% (4.383 → 3.928 s). Ngày 21 và 23 gần như không đổi, vì ở đó 0,4 và 0,5 cùng xóa 100.
- Nhiễu giữa các seed lớn hơn khác biệt giữa hai cấu hình (ví dụ ngày 18: 914–944 với bản 5, 892–958 với bản 4).
- **Lặp lại trên code cũ** (trước D28/D29, cùng cấu hình): ΔF −0,38%, 15/24 cặp bản 4 tốt hơn, Wilcoxon p = 0,29, nhanh hơn 11%. Hai lần chạy cùng kết luận.

### 1.6. Giới hạn của thực nghiệm (ghi trong báo cáo)
- 5.000 vòng, không phải 25.000 vòng như baseline chính thức; 3 seed. Muốn chắc hơn: chạy lại A/B với ngân sách đầy đủ và 5–10 seed khi chạy baseline chính thức.
- Chỉ đo với roulette. Với DSAC, lợi ích dự kiến lớn hơn (không gian action nhỏ hơn, không có action trùng), nhưng chưa đo.
- Chỉ đổi degree ở giai đoạn 2. Nếu áp dụng thì giai đoạn 1 cũng đổi (registry dùng chung), nên N\* có thể khác; cần chạy lại cache giai đoạn 1.
- Chưa so ở **cùng thời gian**. Vì bản 4 nhanh hơn 10%, so cùng thời gian chỉ có thể có lợi cho bản 4.

### 1.7. Việc đã làm khi áp dụng (08/12/2026) và việc còn lại
1. ✅ `config/alns_contract.yaml`: `degrees: [0.10, 0.20, 0.30, 0.40]`; quyết định **D30** trong `docs/alns.md` (v1.17), dẫn về mục này.
2. ⏳ (việc của người chạy) `registry_id` đổi, nên: cache giai đoạn 1 cũ bị bỏ qua tự động (chạy lại `python -m alns.vrp.twostage --stage1_cache data/stage1_cache.pkl --workers 3`); checkpoint GAT / DSAC cũ bị loader từ chối; kết quả baseline phải chạy lại.
3. ✅ φ của DSAC tự đổi theo registry: 31 → 30 chiều (bỏ `freq_k_0.5`); đã kiểm: registry 72 action, `tests/check_twostage.py` đạt, train DSAC ngắn chạy được (obs 30, 72 action).
4. Báo cáo: dùng đoạn "Cách viết trong báo cáo" ở 1.2 và bảng 1.3–1.5.

### 1.8. Phương án khác (chưa thực nghiệm)
Vấn đề gốc là trần 100 làm degree mất ý nghĩa trên instance lớn. Có thể định nghĩa mức xóa theo **số tuyệt đối** thay vì tỉ lệ, ví dụ {10, 25, 50, 75, 100} lần ghé chặn bởi n. Mọi mức khi đó khác nhau trên mọi instance từ 100 node. Đổi theo hướng này là thay thiết kế D19, cần thực nghiệm riêng.

### 1.9. Tái lập
Dữ liệu thô và script: `SAC-ALNS/results/20261208_degree_ab/`
- `exp_degree.py`: chạy thực nghiệm. Đối số: thư mục SAC-ALNS, file cache giai đoạn 1, file kết quả, số vòng, số seed, số tiến trình. Ví dụ: `python results/20261208_degree_ab/exp_degree.py . data/stage1_cache.pkl out.jsonl 5000 3 2`.
- `main.jsonl`: 48 dòng (8 ngày × 3 seed × 2 cấu hình), code sau D28/D29 — số liệu dùng trong các bảng trên. Mỗi dòng gồm F, km, tách, OT, giây, và theo từng degree: số lần dùng / kết quả, tổng mức giảm F_best, ms mỗi vòng.
- `main_preD28.jsonl`, `analysis_preD28.txt`: lần chạy đầu trên code trước D28/D29 (dùng cho dòng "Lặp lại trên code cũ").
- `analyze.py` → `analysis.txt`: các bảng 1.4–1.5 và kiểm định.
- Máy: Linux, 2 nhân, Python 3. Hai thực nghiệm chạy song song 2 tiến trình, nên giây là tương đối (so giữa hai cấu hình), không phải thời gian tuyệt đối trên máy người dùng.
