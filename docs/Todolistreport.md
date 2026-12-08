# Todo cho phần kết quả và báo cáo

**Tạo:** 07/12/2026. Ghi lại các việc cần làm khi phân tích kết quả ALNS / DSAC và viết báo cáo, để không quên. Bối cảnh: `docs/alns.md` mục 9 (thiết kế hệ thống, đặc tả đầu ra).

Đánh dấu `[x]` khi xong, ghi ngày và file kết quả liên quan.

---

## A. Thước đo để so sánh

Dữ liệu cho phần này gần như đã có trong thư mục kết quả của mỗi đợt chạy (`summary.csv`, `routes.csv`, `runs/*.json`).

- [ ] **Số seed**: ít nhất 5, tốt hơn 10 seed mỗi ngày. Báo trung bình, độ lệch chuẩn, tốt nhất, trung vị.
- [ ] **Kiểm định có cặp**: Wilcoxon signed-rank theo cặp (ngày, seed) giữa các phương pháp. Cùng ngày và cùng seed thì cùng nghiệm giai đoạn 1 (D26), nên ghép cặp được.
- [ ] **Mốc tham chiếu mỗi ngày (best known)** để tính gap %:
  - cách 1: nghiệm tốt nhất trong mọi lần chạy của mọi phương pháp;
  - cách 2 (chắc hơn): một lần chạy rất dài, ví dụ 100.000 vòng × nhiều seed, chỉ để làm mốc.
  - gap % = (F − F_tham_chiếu) / F_tham_chiếu × 100.
- [ ] **% cải thiện so với điểm xuất phát giai đoạn 2**: (F_stage1 − F) / F_stage1 × 100 (cột `improvement_pct`). Đây là thước đo công bằng nhất vì mọi phương pháp xuất phát từ cùng nghiệm.
- [ ] **Hiệu năng theo thời gian (anytime)**: từ `runs/*.json` → `stage2.trace`:
  - đường F_best theo vòng và theo giây, nhiều phương pháp trên cùng một trục;
  - thời gian để đạt một mức mục tiêu (ví dụ trong 1% so với mốc tham chiếu);
  - diện tích dưới đường hội tụ (chuẩn hóa).
- [ ] **Báo theo thứ tự ưu tiên** (D11), không chỉ báo F: số xe → số lần tách **tùy chọn** (`splits_opt`, bỏ phần bắt buộc) → km → overtime.
- [ ] **Riêng DSAC**: phân bố action được chọn (destroy / repair / degree), tỷ lệ action thất bại, entropy của chính sách; so với trọng số roulette cuối của baseline (`stage2.operators`, `stage2.roulette_weights`).
- [ ] **Cùng ngân sách**: báo kết quả theo cùng số vòng **và** theo cùng thời gian (DSAC mỗi bước tốn thêm thời gian chạy mạng). Có thể chạy thêm baseline với `stage2.time_limit_sec` bằng thời gian DSAC.
- [ ] **Chỉ dùng kết quả hợp lệ**: lọc `valid == True` trong `summary.csv` (kiểm tra độc lập sau mỗi lần chạy).

## B. Mốc so sánh bên ngoài

- [ ] **Mốc thấp**:
  - chỉ Clarke–Wright (nghiệm ban đầu, có sẵn: `N0`, cần thêm km / overtime của CW);
  - Clarke–Wright + tìm kiếm cục bộ đơn giản (2-opt / relocate) — cho thấy ALNS đóng góp bao nhiêu.
- [ ] **Kế hoạch thực tế của công ty**: số xe thực tế mỗi ngày từ Daily Outbound Report / khung xe. So với số xe của mô hình. Ghi rõ giả định khác nhau (time window theo loại khách D18, cap 720 phút D23, 16 m³, tốc độ 30/50 km/h, không kẹt xe).
- [ ] **Tập test rộng hơn 8 ngày thật**: sinh thêm ~40 instance từ thư viện làm **test riêng** (pool hiện chỉ có train / val), báo kết quả ngày thật và instance sinh thành hai nhóm riêng.
- [ ] **Độ nhạy tham số** (mỗi biến thể là một `contract_id` khác):
  - c_ot ∈ {0,1; 0,5; 1,0};
  - cap thời lượng ∈ {720 phút, không cap};
  - (tùy) c_s ∈ {10, 20, 50} — đã có số liệu hiệu chỉnh ở `docs/alns.md` mục 3.6.
- [ ] **Độ dài episode khi train và khi đánh giá DSAC**: train với `env.horizon` (hiện 100) nhưng đánh giá theo ngân sách giai đoạn 2 (tới 25.000 vòng). Các đặc trưng phi đã chuẩn hóa theo tiến độ (t / M, T / T0) nhưng vẫn nên thử đánh giá ở 100 / 1.000 / 25.000 vòng và báo trong phần giới hạn.

## C. Phần giới hạn cần nêu trong báo cáo

- [ ] Time window theo loại khách, chưa xác nhận với doanh nghiệp (D18).
- [ ] Không có kẹt xe; tốc độ cố định 30 / 50 km/h (D13).
- [ ] Rò rỉ nhẹ: bộ sinh pool lấy phân phối nhu cầu từ chính 8 ngày test (`SAC-ALNS/report.md` mục 4).
- [ ] Chia phần lũy thừa 2 (D20) là cách hiện thực của tác giả, không theo thùng thật.
- [ ] Các điểm khác bài gốc Ropke & Pisinger (2006): D24 làm nguội tự chỉnh, D25 dừng sớm (`min_bank: 0`, `no_improve`), D26 giai đoạn 1 chạy một lần.
- [ ] DSAC train với episode 100 vòng nhưng đánh giá tới 25.000 vòng (`docs/dsac.md` mục 9.3): φ[6] (không cải thiện / M) bị co lại khi M lớn, và F/F0 khi chạy dài xuống thấp hơn vùng agent đã thấy lúc train. Không dùng DSAC-Hybrid; train horizon 1.000 để mở.
- [ ] Không dùng factorized policy (`docs/dsac.md` mục 9.4): một softmax chung cho 90 action; ghi là hướng phát triển.
