# Báo cáo cải tiến: nạp dữ liệu thật và tăng tốc ALNS

*Ngày 06/12/2026. Tài liệu dùng để chuẩn bị vấn đáp: thay đổi gì, vì sao, bằng chứng, giới hạn, câu hỏi có thể gặp.*

## 1. Tóm tắt

| Vấn đề | Trước | Sau |
|---|---|---|
| Dữ liệu dùng cho ALNS / GAT / DSAC | Instance ngẫu nhiên 20 khách trong ô [0,1] (giống PPO-ALNS); **không đọc dữ liệu HCM** | 8 ngày thật + instance sinh từ thư viện khách hàng HCM, đơn vị thật (km, phút, m³) |
| Số instance để huấn luyện | 8 ngày thật → chia ngẫu nhiên 70/15/15 = 5 train | Pool 300 train + 40 val sinh từ thư viện; 8 ngày thật **chỉ để test** |
| Dung lượng / thời gian nạp pool 348 instance | 443 MB (lưu cả ma trận N×N) | 8,8 MB, nạp 0,6 s |
| 1 vòng ALNS, ngày 445–493 điểm | 2,4–7,2 s | ~10–23 ms (nhanh hơn khoảng 200–600 lần) |
| 1 bước DSAC (AlnsEnv) trên ngày 493 điểm | vài giây | ~13–19 ms → 100k bước ≈ 25–30 phút |
| regret_repair | Định nghĩa regret sai, mở route thừa | Đúng định nghĩa Ropke & Pisinger (2006); bằng hoặc tốt hơn cả km lẫn số xe |

## 2. Nạp dữ liệu thật vào ALNS / GAT / DSAC

### 2.1 Hiện trạng trước khi sửa
- `alns/vrp/instances.py` chỉ đọc file `*.pkl` theo định dạng PPO-ALNS, hoặc sinh instance R-type: 20 khách, toạ độ ngẫu nhiên trong [0,1], demand và time window ngẫu nhiên.
- Thư viện `Data/Transcational Data/Library` (916 điểm giao, ma trận OSRM, 1.435 khách, time window theo tuần) và 8 file `instance_<ngày>.json` **không được nối vào** SAC-ALNS.

### 2.2 Đã làm: `alns/vrp/real_instances.py`
- Lớp `Library` đọc thư viện **một lần** thành mảng numpy. Mỗi instance chỉ là một phép cắt ma trận theo `point_id`, nên sinh 60 instance mất khoảng 0,14 s.
- Chuyển thành `data` dict đúng routing contract (dùng chung cho ALNS, GAT, DSAC), giữ đơn vị thật:
  - `capacity` = 16 m³, `demand` tính bằng m³.
  - `time_windows` tính bằng phút từ 00:00; depot [0, 2880].
  - `service_times` = 15 + 2·m³.
  - `edge_weight` = km OSRM. Ô OSRM còn NaN được thay bằng haversine × 1,35.
  - `travel_times` = km / tốc độ × 60, tốc độ theo khách đến (đêm 50, ngày 30 km/h); chặng về nhà máy theo khách vừa giao.
  - `node_coord` = toạ độ km chiếu phẳng quanh nhà máy (dùng cho GAT).
- **Kiểm chứng:** ma trận thời gian khớp `Library/load_instance.travel_time_matrix` (sai số lớn nhất 4,6·10⁻⁶ phút). Dựng lại 8 ngày thật từ pool cho kết quả trùng khớp với bản đọc trực tiếp từ JSON.

### 2.3 Sinh instance mới (vì 8 ngày là quá ít để học)
Dữ liệu thật có **hai chế độ rất khác nhau**, nên mình sinh theo kịch bản thay vì trộn ngẫu nhiên:

| Kịch bản | Thứ | Bán lẻ | NPP | Căn cứ |
|---|---|---|---|---|
| `song_ban_le` | T2, T4 | 380–480 | 20–40 | 21/09: 423 + 22; 23/09: 457 + 36 |
| `ngay_thuong` | T3, T5, T6, T7 | 5–35 | 15–40 | các ngày còn lại: 5–29 bán lẻ, 16–35 NPP |
| `vua` | T2–T6 | 40–120 | 10–30 | cỡ trung gian, dùng để học từ dễ đến khó và pretrain GAT |

- **Chọn khách:** lấy từ thư viện, chỉ những khách có nhận hàng vào thứ đó. Khách từng xuất hiện nhiều trong 8 ngày được chọn nhiều hơn (trọng số = số lần xuất hiện + 1).
- **Nhu cầu:** lấy ngẫu nhiên từ lịch sử của chính khách đó. Nếu khách chưa xuất hiện, lấy theo phân phối của loại khách (bán lẻ / NPP).
- **Khách > 16 m³:** chia đều thành ⌈d/16⌉ phần, xấp xỉ bước First-Fit Decreasing theo DO của pipeline thật.
- **Pool:** `pool.json` chỉ lưu "spec" (point_id, demand, tw, service), không lưu ma trận. Khi nạp mới dựng ma trận từ thư viện. Có seed nên tái lập được.
- **Chia tập:** theo tiền tố tên (`train_`, `val_`, `test_`), 8 ngày thật luôn nằm trong test. Bật bằng `data.pool`, `data.library_root`, `data.split_mode: prefix` trong `config/alns_contract.yaml`; nếu không bật thì hành vi cũ giữ nguyên.

Lệnh tạo pool (từ thư mục SAC-ALNS):
```
python -m alns.vrp.real_instances --data "../Data/Transcational Data" --out data/pool.json
```

### 2.4 Đặc điểm dữ liệu rút ra (nên nhớ khi bị hỏi)
- **Bán lẻ:** trung vị **0,036 m³/điểm**, trung bình 0,31 m³. Sức chứa 16 m³ gần như **không ràng buộc**; cái giới hạn tuyến là khung giờ đêm 21:00–06:00 (540 phút) và 15 phút phục vụ mỗi điểm.
- **NPP:** trung vị 7,6 m³/điểm (sau khi chia). Gần với bài toán xếp hàng vào xe, mỗi xe chỉ 1–2 điểm.
- Vì vậy độ khó và tín hiệu học cho DSAC chủ yếu đến từ các ngày T2/T4. Đây cũng chính là các instance trước đây chạy không nổi.
- Nghiệm ban đầu Clarke–Wright trên ngày thật: 21/09 có 28 xe, 2.133 km; 23/09 có 35 xe, 2.759 km.

## 3. Gỡ nút thắt tốc độ

### 3.1 Chẩn đoán (đo trên ngày 21/09, 445 điểm, trước khi sửa)

| Destroy (số khách bị gỡ) | greedy | criticality | regret |
|---|---|---|---|
| random_customer (16) | 7 ms | 5 ms | 1.002 ms |
| random_route (4) | 1 ms | 1 ms | 13 ms |
| string (~200) | 59 ms | 57 ms | **60.458 ms** |
| worst (15) | 7 ms | 7 ms | 1.361 ms |
| sequence (63) | 27 ms | 24 ms | 8.193 ms |
| related (15) | 7 ms | 7 ms | 731 ms |

Thời gian chạy riêng phần destroy: related_removal **288 ms**, các operator khác ≤ 5 ms. `validate_complete` chỉ 0,6 ms. Như vậy nút thắt **không phải** ở việc nạp dữ liệu hay kiểm tra nghiệm, mà ở ba chỗ:
1. **Kiểm tra chèn:** mỗi vị trí phải copy cả tuyến rồi duyệt lại từ đầu bằng `is_time_feasible`, tốn O(L). Chi phí tìm vị trí chèn tốt nhất cho 1 khách là O(n·L).
2. **regret_repair:** sau mỗi lần chèn lại tính chi phí cho **mọi** khách còn lại trên **mọi** tuyến, tổng cộng khoảng O(q²·n·L) với q là số khách bị gỡ.
3. **Số khách bị gỡ tăng theo n:** `string_removal` gỡ tới khoảng 200/445 khách, `sequence_removal` tới 63.

### 3.2 Sửa 1: kiểm tra chèn O(1) (`alns/vrp/fastinsert.py`)
Mỗi tuyến 0 → c₁ → … → c_L → 0 tính sẵn:
- `dep[j]`: thời điểm rời điểm j (= max(giờ đến, giờ mở cửa) + thời gian phục vụ).
- `lat[j]`: giờ bắt đầu phục vụ **muộn nhất** ở điểm j mà phần sau tuyến vẫn đúng giờ, tính ngược từ cuối tuyến:
  `lat[nhà máy cuối] = giờ đóng cửa nhà máy`, `lat[j] = min(đóng_j, lat[j+1] − phục_vụ_j − t(j, j+1))`.
- Hai cờ: tiền tố 0..j khả thi, và hậu tố j.. khả thi (giờ mở cửa ≤ lat).

Chèn khách c giữa p (vị trí j) và s (vị trí j+1) khả thi **khi và chỉ khi**:
```
tiền tố đến p khả thi  và  hậu tố từ s khả thi
đến_c = dep[p] + t(p,c) ≤ đóng_c
đến_s = max(đến_c, mở_c) + phục_vụ_c + t(c,s) ≤ lat[s]
tải_tuyến + d_c ≤ 16
```
**Vì sao đúng:** xe được phép chờ khi đến sớm, nên giờ bắt đầu phục vụ ở mỗi điểm phía sau là hàm không giảm theo giờ đến. Do đó phần sau tuyến khả thi khi và chỉ khi xe đến s không muộn hơn `lat[s]`. Đây là kỹ thuật forward/backward time slack chuẩn trong VRPTW (Savelsbergh 1992; Kindervater & Savelsbergh 1997). Mỗi vị trí chỉ cần vài phép so sánh, và được tính vector hóa bằng numpy cho mọi (khách × vị trí) cùng lúc. Sau mỗi lần chèn, chỉ tính lại tuyến vừa thay đổi.

**Kiểm chứng:** 69.928 phép chèn trên 8 ngày thật và 4 instance sinh, gồm cả những tuyến bị cố ý xáo trộn cho vi phạm. Kết quả trùng `is_time_feasible` cũ **100% (0 sai lệch)**. Chạy lại: `python -m tests.check_fastinsert`.

### 3.3 Sửa 2: ba repair operator (`alns/vrp/repairopt.py`)
- **greedy_repair:** cùng logic, chỉ thay phần kiểm tra chèn. Cho nghiệm **giống hệt** bản cũ (54/54 lần thử trên cùng trạng thái và seed).
- **criticality_repair:** cùng logic. Xác suất 1% dừng sớm giờ dùng `rng` của operator thay cho `random` toàn cục, nên chạy lại cho cùng kết quả. Hệ quả: chuỗi ngẫu nhiên khác bản cũ.
- **regret_repair:** viết lại theo đúng định nghĩa Ropke & Pisinger (2006), vì bản cũ có hai lỗi:
  1. Bản cũ tính regret trên các **vị trí** sắp theo chi phí, mà các vị trí này thường nằm trong **cùng một tuyến**. Regret-k đúng là so chi phí tốt nhất ở **k tuyến khác nhau**.
  2. Khi mọi regret bằng 0 (ví dụ khách chỉ có một vị trí khả thi), bản cũ **mở tuyến mới** cho một khách bất kỳ, kể cả khi khách đó chèn được vào tuyến có sẵn. Điều này tạo thừa xe.

  Bản mới:
  - Lưu ma trận `best[khách, tuyến]`; khách có ít hơn k tuyến khả thi được ưu tiên (tuyến thiếu tính như chi phí rất lớn).
  - Hòa regret thì chọn khách có chi phí chèn nhỏ hơn. (Theo bài báo, regret-k = Σ_{j=1..k}(Δf_{i,x_ij} − Δf_{i,x_i1}), với x_ij là tuyến có chi phí chèn nhỏ thứ j của khách i.)
  - Chỉ mở tuyến mới khi **không khách nào** chèn được.
  - Sau mỗi lần chèn chỉ cập nhật cột của tuyến vừa đổi.

  **So sánh** trên 45 lần thử (2 ngày thật + 3 instance `vua`, 3 loại destroy, cùng trạng thái đã gỡ):

  | | Số xe TB | km TB | Thời gian TB |
  |---|---|---|---|
  | regret cũ | 20,62 | 1.298,6 | 3,6 ms |
  | regret mới | 20,29 | 1.287,9 | 0,7 ms |

  Regret mới **bằng hoặc tốt hơn ở cả 45/45 lần**, về cả km lẫn số xe. Trên ngày 445 điểm: 2,6 ms (bản cũ: 1–60 s).

### 3.4 Sửa 3: trần số khách bị gỡ (`actions.max_remove: 100`)
- Thêm tham số `max_remove` vào `get_destroy_params` và vào mọi destroy operator, truyền qua `OperatorBridge` (dùng trong `GAT/collect.py` và `sacd/env.py`). Đặt `null` thì quay lại cách cũ (tỉ lệ theo n).
- **Căn cứ:** Ropke & Pisinger (2006) mỗi vòng gỡ ρ request với 4 ≤ ρ ≤ min(100, ξn), ξ = 0,4 (giá trị ξ được tinh chỉnh trong bài). Em giữ đúng trần 100 của bài báo.
- Đã đo cả trần 60: nhanh hơn một chút ở ngày 493 điểm (~12 ms so với ~23 ms mỗi vòng), nhưng chọn 100 để bám sát tài liệu gốc. Cả hai đều đủ nhanh để huấn luyện.
- Các operator hiện tại vốn đã gỡ ít (worst / related chỉ khoảng 5% khi n > 100), nên trần chủ yếu tác động lên `string_removal` (trước đây ~200 khách) và `sequence_removal` (~63 khách).
- `related_removal`: vector hóa, giữ nguyên công thức 1/(d_ij/d_max + cùng_tuyến + 0,1). Bản cũ gọi `np.max(D)` cho **từng cặp** khách và duyệt mọi tuyến để kiểm tra cùng tuyến.

### 3.5 Kết quả sau khi sửa
Đo bằng `python -m tests.bench_alns`: 90 vòng, quay vòng đủ 18 action. Máy cloud Intel Xeon 2,3 GHz, 2 nhân, Python 3.13. Số liệu dao động khoảng ±50% giữa các lần chạy; trên laptop có thể khác.

| Instance | Trước (TB / vòng) | Sau, trần 60 | Sau, trần 100 (đang dùng) | Chậm nhất (trần 100) |
|---|---|---|---|---|
| 17/09, 34 điểm | 0,4 ms | 0,9–1,2 ms | 0,8 ms | 1,3 ms |
| `vua`, ~110 điểm | 14 ms | 2,1–2,3 ms | 2,1 ms | 5,4 ms |
| 21/09, 445 điểm | 2.376 ms | 9,7–13,4 ms | 13,2 ms | 38 ms |
| 23/09, 493 điểm | 7.162 ms | 11,6–17,2 ms | 22,6 ms | 66 ms |

- **AlnsEnv** (một bước DSAC, gồm dựng state và mask) ở 493 điểm: 12,5–14,3 ms với trần 60, 18,5 ms với trần 100. Reset (Clarke–Wright) khoảng 0,5–0,6 s.
- Instance rất nhỏ chậm hơn một chút do chi phí khởi tạo numpy, nhưng vẫn dưới 1,5 ms nên không ảnh hưởng.
- **Ý nghĩa:** 100k bước DSAC trên ngày lớn còn khoảng 30 phút thay vì nhiều ngày. Thu dữ liệu GAT (200 vòng + 40 trạng thái × 6 lần thử) còn khoảng 10 s cho mỗi instance lớn thay vì khoảng 30 phút.

## 4. Giới hạn và rủi ro cần nói thật

1. **Rò rỉ nhẹ giữa bộ sinh và tập test:** phân phối nhu cầu và trọng số chọn khách được ước lượng từ chính 8 ngày thật dùng làm test. Tập khách hàng thực tế vốn dùng chung, nhưng để chặt chẽ nên ước lượng trên một phần số ngày rồi test trên các ngày còn lại (ví dụ giữ 23/09 và 25/09 hoàn toàn ngoài). **Đã làm 08/12/2026 (D31):** bộ sinh chỉ ước lượng từ 17, 18, 21, 22, 24/09; 19, 23, 25/09 là test giữ ngoài; khách train/val mang m³ của ngày giữ ngoài giảm từ 30,7% xuống 0,2% (`docs/data-scope-decisions.md`).
2. **Chia khách > 16 m³ trong bộ sinh** là chia đều, không theo DO / dòng hàng như pipeline thật. Số phần giống nhau, nhưng m³ từng phần có thể khác.
3. **Khung giờ theo loại khách là giả định** (bán lẻ 21:00–06:00, NPP 08:00–17:00), chưa xác nhận với doanh nghiệp.
4. **Kịch bản sinh** lấy khoảng quy mô từ 8 ngày, tức là mẫu rất nhỏ. Các khách trong cùng một ngày được chọn độc lập, không mô hình hoá tương quan (ví dụ cả chuỗi WinMart cùng đặt hàng).
5. **Thay đổi hành vi operator:** regret (sửa lỗi), trần 100 và cách dùng `rng` mới. Mọi dữ liệu GAT và checkpoint DSAC tạo bằng code cũ **phải thu và huấn luyện lại**.
6. **Trần 100 khách** (khoảng 22% của 450 điểm) theo Ropke & Pisinger (2006). Khi cài tham số degree ρ (GĐ3, ρ đến 0,5), cần quyết định số khách gỡ = min(⌈ρn⌉, 100) hay bỏ trần. Hiện `OperatorBridge.removal_count` chưa áp trần.
7. **Fastinsert giả định xe rời nhà máy lúc `time_windows[0][0]`** như code hiện tại. Quy ước v1.5 ("xe rời nhà máy vừa kịp tới khách đầu") không làm thay đổi tính khả thi, vì xe vẫn được phép chờ; nó chỉ thay đổi thời lượng tuyến và overtime.
8. **Chưa sửa:** các hệ số chuẩn hóa đang đặt cho dữ liệu [0,1] (GAT `L_ref` = 1 → nên khoảng 30 km, `H_ref` → 1440; DSAC `n_ref` = 20 → khoảng 500 hoặc dùng log). Bộ nhớ đệm của `GraphBuilder` không bao giờ xóa, nên sẽ phình dần nếu sinh instance liên tục.

## 5. Câu hỏi có thể gặp và gợi ý trả lời

**Q1. Vì sao không huấn luyện trực tiếp trên 8 ngày thật?**
8 instance quá ít: chia 70/15/15 chỉ còn 5 instance train, và DSAC/GAT sẽ học thuộc. Hơn nữa 8 ngày thuộc hai chế độ khác hẳn nhau (2 ngày khoảng 450 điểm, 6 ngày 22–64 điểm). Vì vậy em sinh instance từ thư viện khách thật, theo quy mô và thứ trong tuần của dữ liệu thật, và giữ 8 ngày thật làm tập test độc lập.

**Q2. Instance sinh có đại diện cho thực tế không?**
Điểm giao, ma trận đường (OSRM), khung giờ, thời gian phục vụ và tốc độ đều giống hệt dữ liệu thật. Nhu cầu lấy lại từ lịch sử của chính khách đó. Phần giả định là số lượng khách mỗi ngày (khoảng lấy từ 8 ngày) và việc chọn khách độc lập. Kiểm tra sơ bộ: instance `song_ban_le` 480 điểm cho Clarke–Wright 32 xe, 2.351 km, nằm giữa hai ngày thật 21/09 (445 điểm: 28 xe, 2.133 km) và 23/09 (493 điểm: 35 xe, 2.759 km). Giới hạn: xem mục 4.1, 4.2, 4.4.

**Q3. Làm sao chắc kiểm tra chèn O(1) không sai?**
Có lập luận (xem 3.2): xe được phép chờ nên giờ bắt đầu phục vụ là hàm không giảm, do đó chỉ cần so giờ đến với `lat`. Có kiểm chứng thực nghiệm: so với hàm cũ trên khoảng 70.000 phép chèn, kể cả tuyến vi phạm, không sai lệch lần nào. Script `tests/check_fastinsert.py` chạy lại được.

**Q4. Tăng tốc có làm thay đổi kết quả thuật toán không?**
- Greedy: không, nghiệm giống hệt (54/54).
- Criticality: logic giữ nguyên, chỉ đổi nguồn ngẫu nhiên để tái lập được.
- Regret: có thay đổi, **có chủ đích**, vì bản cũ cài sai định nghĩa và mở tuyến thừa. Bản mới bằng hoặc tốt hơn trong cả 45/45 lần so sánh.
- Trần 100: thay đổi phạm vi phá nghiệm trên instance lớn (chủ yếu string / sequence removal), dùng đúng giá trị của Ropke & Pisinger (2006).

**Q5. Vì sao chọn trần 100?**
Đó là giá trị trong Ropke & Pisinger (2006): mỗi vòng gỡ ρ request với 4 ≤ ρ ≤ min(100, 0,4n). Không có trần thì một vòng trên ngày 450 điểm mất tới 60 s, vì `string_removal` gỡ khoảng 200 khách, nên không thể huấn luyện DSAC. Em đã đo cả trần 60 và 100; cả hai đều đủ nhanh, và em chọn 100 để bám tài liệu gốc. Có thể làm thêm phân tích độ nhạy (60 / 100 / không trần) theo chất lượng nghiệm nếu hội đồng yêu cầu.

**Q6. Độ phức tạp trước và sau?**
Gọi n là số điểm, L là độ dài tuyến, q là số khách bị gỡ, R là số tuyến.
- Kiểm tra 1 vị trí chèn: O(L) → O(1).
- Tìm vị trí tốt nhất cho 1 khách: O(n·L) → O(n), vector hóa.
- Regret: O(q²·n·L) → O(q·n) để khởi tạo cộng O(q·L) cho mỗi lần cập nhật một tuyến.

**Q7. Vì sao chọn tốc độ theo khách đến?**
Bán lẻ nhận hàng ban đêm (đường thoáng, 50 km/h), NPP nhận ban ngày (30 km/h). Chặng đi tới một khách diễn ra trong khung giờ của khách đó. Chặng về nhà máy diễn ra ngay sau khi giao khách cuối, nên lấy theo khách vừa giao.

**Q8. Vì sao sức chứa gần như không ảnh hưởng với bán lẻ?**
Trung vị 0,036 m³/điểm: 450 điểm chỉ khoảng 25–35 m³. Ràng buộc thực sự là thời gian: 15 phút phục vụ mỗi điểm trong khung 540 phút, nên mỗi xe chỉ phục vụ tối đa khoảng 30 điểm, chưa tính thời gian chạy. Vì vậy số xe của ngày T2/T4 do khung giờ quyết định, không phải do thể tích.

**Q9. Số liệu đo thời gian có tin được không?**
Đo trên một máy cloud (Xeon 2,3 GHz, 2 nhân), 90 vòng quay đủ 18 action, cùng seed. Dao động khoảng ±50% giữa các lần chạy, nhưng mức cải thiện là 2–3 bậc độ lớn (giây → mili giây), nên kết luận không phụ thuộc vào dao động. Chạy lại: `python -m tests.bench_alns`.

**Q10. Vì sao pool chỉ lưu "spec" mà không lưu ma trận?**
Ma trận là hàm xác định của danh sách điểm và thư viện, nên lưu lại là dư thừa (443 MB so với 8,8 MB). Khi thư viện được cập nhật (ví dụ thêm ô OSRM), dựng lại từ spec sẽ tự dùng ma trận mới. Có seed nên pool tái lập được.

## 6. Danh sách file thay đổi

| File | Loại | Nội dung |
|---|---|---|
| `alns/vrp/real_instances.py` | mới | Nạp ngày thật, sinh instance theo kịch bản, pool.json |
| `alns/vrp/instances.py` | sửa nhẹ | Thêm `data.pool`, `split_mode: prefix`; mặc định không đổi |
| `alns/vrp/fastinsert.py` | mới | Kiểm tra chèn O(1), chỉ số chèn theo tuyến |
| `alns/vrp/repairopt.py` | sửa | greedy/criticality dùng fastinsert; regret viết lại |
| `alns/vrp/destroyopt.py` | sửa | Tham số `max_remove`; related_removal vector hóa |
| `alns/vrp/actions.py` | sửa | `OperatorBridge(..., max_remove)` |
| `GAT/collect.py`, `sacd/env.py` | sửa 1 dòng | Truyền `max_remove` |
| `config/alns_contract.yaml` | sửa | `actions.max_remove: 100` |
| `tests/check_fastinsert.py` | mới | Kiểm chứng tương đương với `is_time_feasible` |
| `tests/bench_alns.py` | mới | Đo thời gian vòng ALNS và bước AlnsEnv |

## Tài liệu tham khảo
- Ropke, S., & Pisinger, D. (2006). An adaptive large neighborhood search heuristic for the pickup and delivery problem with time windows. *Transportation Science*, 40(4), 455–472.
- Savelsbergh, M. W. P. (1992). The vehicle routing problem with time windows: Minimizing route duration. *ORSA Journal on Computing*, 4(2), 146–154.
- Kindervater, G. A. P., & Savelsbergh, M. W. P. (1997). Vehicle routing: Handling edge exchanges. In E. Aarts & J. K. Lenstra (Eds.), *Local Search in Combinatorial Optimization* (pp. 337–360). Wiley.
