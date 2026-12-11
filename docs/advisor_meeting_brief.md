# Chuẩn bị báo cáo với giảng viên (GAT-DSAC-ALNS)

Cập nhật 10/12/2026. Hạn nộp khoảng 23/12/2026 (còn 13 ngày). Số liệu lấy từ `docs/alns.md` (v1.24), `docs/dsac.md`, `docs/gat.md` và log tune; mục nào chưa có số lưu trong `logs/` hoặc `results/` thì không đưa vào như kết luận.

## 1. Thông điệp chính (nói trong 30 giây đầu)

1. Bài toán: VRPTW giao hàng đô thị trên dữ liệu thật HCM (8 ngày), ưu tiên ít xe, rồi ít lần tách khách, rồi km và overtime.
2. Phương pháp: ALNS hai giai đoạn (Ropke và Pisinger 2006); DSAC chỉ thay bộ chọn operator ở giai đoạn 2; GAT đóng băng chỉ cung cấp vector mô tả nghiệm.
3. Đã chắc: baseline roulette chạy xong 8 ngày × 5 seed, 40/40 nghiệm hợp lệ, có kiểm tra độc lập.
4. Đang có tín hiệu nhưng chưa kết luận: DSAC thắng roulette và RAN trên val ở 1 seed.
5. Chưa có: kết quả GAT, đánh giá DSAC trên test, độ nhạy c_ot.

## 2. Thứ tự trình bày (khoảng 20 phút)

| Phút | Nội dung | Cho xem gì |
| --- | --- | --- |
| 2 | Bài toán và quy ước dữ liệu | 1 slide: bảng contract (xe 16 m³, time window, chia phần, site, cap 720) |
| 3 | Hàm mục tiêu hai giai đoạn và vì sao | Công thức F1 và F, mô hình MILP (mục 7 doc cheatsheet) |
| 3 | Kiến trúc: 72 action, vòng ALNS, DSAC, GAT | 1 sơ đồ luồng |
| 4 | Baseline và độ tin cậy | Bảng 8 ngày (F ± sd, N\*/cận dưới), cột `valid` |
| 4 | DSAC: tune và kết quả val | Log Eval, bảng roulette / RAN / DSAC |
| 2 | GAT: kế hoạch và quy tắc quyết định | Quy tắc trong `docs/gat.md` |
| 2 | Rủi ro, kế hoạch 13 ngày, câu hỏi cần ý kiến | Mục 6 và 7 dưới đây |

## 3. Kết quả nên show

**Luôn báo riêng từng thành phần** (số xe, số lần tách, km, phút OT), không chỉ F.

| Kết quả | Có thể nói gì | Không nên nói |
| --- | --- | --- |
| Baseline 8 ngày × 5 seed | F ổn định giữa các seed (sd khoảng 0,2–3% tùy ngày); 40/40 hợp lệ | "ALNS gần tối ưu" (chưa có cận) |
| N\* so với cận dưới số xe | 17/09, 18/09, 19/09, 22/09, 24/09 sát cận dưới; 21/09 (25 so với 15) và 23/09 (32 so với 24) cách xa | Giải thích nguyên nhân là cap 720 như chuyện đã chứng minh (chưa có thí nghiệm tách riêng) |
| DSAC val (1 seed) | Hơn roulette và RAN; thắng khoảng 85% instance val; argmax và stochastic gần nhau | "DSAC tốt hơn roulette" như kết luận cuối (chưa nhiều seed, chưa test, chỉ 100 vòng) |
| RAN | RAN đã tốt gần bằng roulette; bằng chứng học thật là khoảng cách DSAC so với RAN | Bỏ RAN khỏi bảng |
| MILP | Định nghĩa chính thức bài toán; khớp code trên instance 9 phần (hai chiều); chỉ giải nổi vài chục phần | Dùng MILP như baseline cho instance thật |

Gợi ý bảng cho DSAC: cột = roulette, RAN, DSAC argmax, DSAC stochastic; hàng = % cải thiện F, % instance thắng, và số xe, số lần tách, km, OT trung bình. Ghi rõ "val, seed 0, 40 instance, 100 vòng".

## 4. Code nên show (ngắn, đúng chỗ)

| File | Show gì | Lý do |
| --- | --- | --- |
| `alns/vrp/routing.py` | `evaluate_schedule`, `service_eff`, `objective_parts` | Nguồn duy nhất của quy tắc F; thầy thấy ngay hàm mục tiêu khớp lý thuyết |
| `alns/vrp/twostage.py` | Vòng `lns`: chọn action, destroy/repair, `validate_complete`, SA | Chứng minh DSAC và roulette dùng cùng vòng lặp (so sánh công bằng) |
| `sacd/env.py` | Một step và công thức reward | Giải thích reward 100·[ΔF/F0 + 0,002·best − 0,002·fail] |
| `GAT/` (`FrozenGraphEncoder`, `assert_encoder_excluded`) | Cách đóng băng và loại khỏi optimizer | Trả lời "GAT có bị train chung không" |
| `milp_/milp_model.py` | Hàm `build_model` | Liên hệ trực tiếp với công thức trong báo cáo |
| `tests/check_twostage.py`, `verify.py` | Một lần chạy kiểm tra | Cho thấy kết quả được kiểm chứng độc lập |

Không cần mở: `destroyopt.py`, `repairopt.py`, `fastinsert.py` (chỉ nói tăng tốc, trừ khi được hỏi).

## 5. Biểu đồ nên có

1. Đường hội tụ F theo số vòng: roulette so với DSAC trên cùng 1–2 ngày (`plot_results.py --run_dir ... --days 25.09.2026 --seeds 3`).
2. Đường eval theo bước train (% cải thiện, roulette, RAN) để thấy DSAC vượt hai mốc.
3. Bản đồ tuyến của một ngày nhỏ (19/09), nếu `outputs.py` đã vẽ.

## 6. Điểm yếu nên nói trước (thầy sẽ hỏi)

- DSAC mới 1 seed, 1 cấu hình tune, chỉ val; horizon 100 vòng, trong khi baseline chạy tới 25.000 vòng.
- GAT chưa có kết quả so sánh; thu dữ liệu đầy đủ mất khoảng 20 giờ; có quy tắc dừng: nếu frozen_gat không thắng standalone ở mọi seed vượt độ lệch seed thì báo là kết quả âm.
- Time window và chia phần khách là giả định mô hình hóa (D18, D20), không phải quy tắc của công ty.
- c_d và c_ot còn tạm; sẽ có bảng độ nhạy c_ot ∈ {0,1; 0,5; 1,0}.
- N\* cách xa cận dưới ở 21/09 và 23/09: cần giải thích hoặc thí nghiệm bỏ cap 720 để xác nhận.
- Pool train sinh từ dữ liệu 5 ngày; 3 ngày test (19, 23, 25/09) được giữ ngoài; báo kết quả tách theo cột `held_out`.

## 7. Câu hỏi nên xin ý kiến thầy

1. Nếu GAT không thắng standalone, có chấp nhận báo kết quả âm kèm phân tích không?
2. Cần bao nhiêu seed và so sánh nào là tối thiểu cho chương Result Analysis?
3. Có cần so với một metaheuristic khác (ngoài roulette) không?
4. Có chấp nhận MILP chỉ ở mức định nghĩa và kiểm tra trên instance nhỏ không?
5. Báo cáo viết lại bằng tiếng Anh; cần nộp bản nháp nào, mốc nào?

## 8. Kế hoạch 13 ngày (đề xuất)

| Giai đoạn | Việc | Ghi chú |
| --- | --- | --- |
| Ngay | Chốt tune DSAC (ratio tốt nhất theo val) | Không chọn theo test |
| Ngay | Cổng quyết định GAT dựa trên pilot | Nếu âm, bỏ thu dữ liệu đầy đủ |
| Giữa | Chạy DSAC nhiều seed, đánh giá trên test 8 ngày, độ nhạy c_ot | Khoảng 10 giờ CPU mỗi phương pháp cho 5 seed |
| Song song | Viết lại báo cáo (tiếng Anh, 6 chương) | Chương 3–5 viết khi có số liệu |
| Cuối | Rà soát nhất quán docs, hình, tài liệu tham khảo (APA) | |

## 9. Checklist trước buổi họp

- [ ] Có file `summary.csv` của baseline và của DSAC, cột `valid` đều `True`.
- [ ] Có log tune lưu lại (không chỉ ảnh chụp màn hình), ghi rõ ratio, seed, số bước.
- [ ] Bảng kết quả có đủ 4 thành phần (xe, tách, km, OT) và mô tả "val" hay "test".
- [ ] Sơ đồ luồng 1 trang và bảng contract 1 trang.
- [ ] `CLAUDE.md` và `docs/alns.md` không còn mâu thuẫn (CLAUDE.md đang cũ: v1.8, 90 action).
- [ ] Biết câu trả lời cho: vì sao hai giai đoạn, vì sao c_s = 20 và γ = 2000, vì sao đóng băng GAT, vì sao không giải chính xác.
