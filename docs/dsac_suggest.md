# DSAC — đề xuất cải thiện từ tài liệu SAC / SAC-Discrete

**Tạo:** 07/12/2026 · **Trạng thái:** đề xuất, **chưa code, chưa có số liệu kiểm chứng**.
**Liên quan:** `docs/dsac.md` (thiết kế và vấn đề mở mục 6), `docs/alns.md` (contract ALNS), `docs/Todolistreport.md`.
**Phạm vi:** ba ablation chính là **ALNS (roulette)**, **DSAC-ALNS** (standalone) và **DSAC-GAT-frozen-ALNS**.
PPO / PPO-ALNS **không thuộc luận văn**: không trích dẫn, không dùng làm phương pháp so sánh.

Nguồn đã đọc (thư mục `Tài liệu cho Thesis/`):
- Christodoulou (2019), *Soft Actor-Critic for Discrete Action Settings* — `SAC for discrete action.pdf`
- Haarnoja et al. (2019), *Soft Actor-Critic Algorithms and Applications* — `SAC algorithm.pdf` (trùng `SAC again.pdf`)
- Johnn et al. (2024), *A Graph Reinforcement Learning Framework for Neural ALNS* (GRLOS) — `[GNN] A Graph reinforcêmnt Learning Framework for Neural ALNS key 2.pdf`
- Yu et al. (2026), *New Adaptive Mechanism for LNS using Dual Actor-Critic* (DAC-ALNS) — `Dual-actor-critic-ALNS kry1.pdf`
- Charpigny (2024), luận văn thạc sĩ ALNS + RL (SAC) cho lập lịch chăm sóc tại nhà — `[SAC] SAC-PPO-SA comparison.pdf` (chỉ dùng phần SAC)

---

## 1. Target entropy gần mức tối đa → policy gần như ngẫu nhiên (ưu tiên cao nhất)

**Hiện trạng.** `target_entropy = 0,98 · log 90 ≈ 4,41` nats (`sacd/agent/sacd.py`), mức tối đa là log 90 ≈ 4,50. α tự học (Haarnoja 2019, mục 5) giữ entropy policy quanh mức này, nên policy gần chọn đều.

**Vì sao đáng lo.**
- Hệ số 0,98 lấy nguyên từ Christodoulou (2019), thử trên Atari với 6–18 action, **không tune**; bài tự nhận kết quả có game thua Rainbow tới −99%.
- Ngày > 200 node: nhiều degree cho cùng `count` (D19), nên một phần entropy là đa dạng giả giữa các action trùng tác dụng.

**Đề xuất.**
- Đưa `target_entropy_ratio` vào lưới tune: {0,3; 0,5; 0,7; 0,98}.
- Hoặc tính target theo số action **khác tác dụng** trong mask (log của số tổ hợp (d, r, count) khác nhau).
- Hoặc giảm dần target khi train; phương án đối chứng: α cố định nhỏ.

## 2. Reward không cùng thang giữa các instance (`dsac.md` 6.4)

**Hiện trạng.** R = 0,01 · [ΔF + β·1(best mới) − λ·1(thất bại)]. F ngày nhỏ ~600, ngày T2/T4 tới ~8.000 → reward lệch hàng chục lần giữa instance.

**Cơ sở.** Christodoulou (2019) clip reward về [−1, 1]; Haarnoja (2019) chỉ ra thang reward và α tương tác; DAC-ALNS dùng cải thiện chuẩn hóa theo C_best.

**Đề xuất.** R = (F_t − F_{t+1}) / F0 + β·1(best mới) − λ·1(thất bại), β và λ ở đơn vị tương đối. Không đổi contract ALNS, nhưng checkpoint DSAC phải train lại.

## 3. Train 100 vòng, đánh giá tới 25.000 vòng (`dsac.md` 6.1)

**Cơ sở.** GRLOS gặp đúng vấn đề này (ngân sách train B_MDP < ngân sách ALNS B_ALNS, gọi là *out-of-distribution*) và đề xuất:
- **GRLOS-M:** sau số vòng đã train, chọn operator theo tần suất policy đã dùng lúc train;
- **Hybrid:** policy học trong phần đã train, sau đó chuyển sang roulette.
Cả hai cải thiện rõ kết quả trong bài.

**Đề xuất.**
- Báo kết quả ở ba ngân sách 100 / 1.000 / 25.000 vòng.
- Thêm biến thể **DSAC-Hybrid** làm ablation phụ (không thay ba ablation chính).
- Thử train horizon 1.000–2.000; SA làm nguội tự chỉnh (D24) đã giữ φ[1] = T/T0 cùng thang ở mọi độ dài.

## 4. Biểu diễn 90 action gộp

**Cơ sở.** DAC-ALNS tách actor destroy và actor repair; repair có điều kiện theo destroy đã chọn và nghiệm đã bị phá, vì chất lượng nghiệm do cả hai cùng quyết định.

**Đề xuất (giữ registry 90 action, contract không đổi).**
- (a) Policy dạng tích π(d)·π(r | d)·π(k | d, r) → vẫn ra 90 xác suất; các action cùng destroy chia sẻ tham số, học nhanh hơn với cùng số bước.
- (b) Đơn giản hơn: thêm one-hot action vừa chọn vào φ.
- Ghi rõ đây là thiết kế của luận văn, không phải SAC-Discrete gốc.

## 5. State φ chưa đủ thông tin / không Markov

**Cơ sở.** GRLOS nhận xét đặc trưng lịch sử (tỷ lệ nhận, số vòng không cải thiện) vi phạm giả định Markov, và dùng embedding đồ thị + đặc trưng toàn cục. Charpigny (2024) kết luận state nghèo là một nguyên nhân ALNS-SAC thua ALNS.

**Đề xuất.**
- Thêm vào φ: tần suất dùng từng destroy / repair / degree trong cửa sổ gần đây; kết quả của action vừa rồi (best / better / accept / reject / fail).
- φ[5] (số xe / N\*) gần như luôn = 1 ở giai đoạn 2 → thay bằng đặc trưng có thông tin hơn, ví dụ SPLIT tùy chọn / n, tỷ lệ tuyến có overtime.
- Đây cũng là lập luận cho chế độ frozen_gat (z mô tả nghiệm hiện tại, bù cho φ chỉ mô tả lịch sử tìm kiếm).

## 6. Mask và thất bại (`dsac.md` 6.5)

**Quan sát (chạy thử rút gọn 07/12, 5 instance nhỏ, 160 record):** tỷ lệ action khả thi khi thu dữ liệu GAT = 0,95; mask gần như luôn toàn True.

**Đề xuất.** Không đầu tư thêm vào mask; ưu tiên đầu dự đoán delta của GAT; ghi `fail_rate` theo từng action khi train để kiểm tra lại trên dữ liệu đầy đủ.

## 7. Kỳ vọng kết quả và cách báo cáo

- Charpigny (2024): ALNS-SAC chưa thắng ALNS roulette; hạn chế nằm ở state và reward.
- DAC-ALNS trích Turkeš et al. (2021): lớp adaptive cổ điển chỉ cải thiện trung bình 0,14% so với không thích nghi.
- GRLOS: policy greedy (argmax) đủ tốt khi đánh giá vì operator vốn ngẫu nhiên → ủng hộ cách `sacd.evaluate` đang làm.

**Đề xuất.**
- Thêm mốc phụ **RAN** (chọn đều ngẫu nhiên trong 90 action, cùng vòng lặp `lns`) để đọc kết quả: roulette và DSAC hơn ngẫu nhiên bao nhiêu.
- Nếu DSAC không hơn ở 25.000 vòng, vẫn báo đóng góp ở **ngân sách ngắn** (anytime) và **độ ổn định giữa seed**.

## 8. Kế hoạch chọn tham số thủ công cho DSAC

Quy tắc: chỉ dùng **40 instance val** (8 ngày test không được nhìn khi tune); mỗi cấu hình 3 seed; chỉ số `improvement_pct` trung bình trên val ở ngân sách 100 và 1.000 vòng. Mỗi đợt train ngắn (~20.000 bước); cấu hình thắng cuối cùng mới train đủ 100.000 bước.

| Đợt | Tham số | Giá trị thử | Cố định |
|---|---|---|---|
| A | Dạng reward | ΔF·0,01 (hiện tại) vs ΔF/F0 | còn lại mặc định |
| B | `target_entropy_ratio` | 0,3 / 0,5 / 0,7 / 0,98 | reward tốt nhất của A |
| C | `horizon` | 100 / 500 / 2.000 (cùng tổng số bước) | A, B |
| D | `lr`, `batch_size` | {1e-4, 3e-4, 1e-3} × {64, 128} | A–C |
| E | β, λ | β ∈ {0, 1, 5}, λ ∈ {0, 1} (đơn vị tương đối) | A–D |
| F (phụ) | PER, dueling, `multi_step` = 3 | bật / tắt | A–E |

- Mỗi đợt chỉ đổi một nhóm, theo thứ tự A → E.
- Ghi mọi cấu hình đã thử (log trong `logs/`, bảng tổng hợp trong `docs/dsac.md`) để báo cáo nêu rõ đã tune gì, trên tập nào.
- Cùng cấu hình cho standalone và frozen_gat; chỉ tune riêng nếu số liệu cho thấy cần.

## 9. Trở ngại thực tế (chạy thử 07/12)

- Với cap 720 phút (D23), giai đoạn 1 trên một instance train ~90 node chạy hết Φ = 25.000 vòng (~420 giây). Cache giai đoạn 1 cho pool 348 instance có thể mất nhiều giờ → chạy riêng, song song, trước GĐ7.
- `alns/vrp/real_instances.py` cần `pandas` nhưng `environment.yml` / `requirements.txt` chưa khai báo.
- Env `thesis_env2` chưa có `torch` và `tensorboard` → chưa chạy được GAT / DSAC trong env đó.

---

## Lịch sử

| Ngày | Thay đổi |
|---|---|
| 07/12/2026 | Tạo file: đề xuất 1–9 từ đọc tài liệu SAC / SAC-Discrete / GRLOS / DAC-ALNS / Charpigny. Bỏ mọi tham chiếu PPO / PPO-ALNS (không thuộc luận văn) |
