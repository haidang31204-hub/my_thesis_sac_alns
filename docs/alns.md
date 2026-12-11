# ALNS — Thông số đã chốt

**Ngày chốt:** 05–06/12/2026 · **Phiên bản:** 1.25
**Phạm vi:** routing contract của `SAC-ALNS/alns/`. Baseline roulette ALNS, môi trường DSAC (`sacd/env.py`) và nhãn pretrain GAT đều phải dùng đúng các thông số này.
**Liên quan:** `docs/ALNS_REMEDIATION_ROADMAP_v1.0.md` (lộ trình sửa code), `SAC-ALNS/config/alns_contract.yaml` (file cấu hình máy đọc), tài liệu project `claude/data-scope-decisions.md` (phạm vi và cách dựng dữ liệu).

**Nguyên tắc phân vai giữa hai tài liệu (chốt 06/12/2026):**
- `data-scope-decisions.md` là chuẩn cho **dữ liệu**: xe, sức chứa, time window, thời gian phục vụ, tốc độ, node, cách chia khách quá tải.
- `alns.md` (tài liệu này) là chuẩn cho **thuật toán**: action, hàm mục tiêu, giảm số xe, tách đơn trong ALNS.
- Hai tài liệu không được nói khác nhau. Nếu sửa một bên thì phải sửa bên kia.

> **Trọng số trong hàm mục tiêu (mục 3.3):** `c_s = 20` và `γ = 2000` **đã chốt** (06/12/2026, hiệu chỉnh trên dữ liệu thật, mục 3.6). `c_d = 1` và `c_ot = 0.5` vẫn là giá trị TẠM, chốt khi viết báo cáo (dựa trên chi phí thật, hoặc ghi rõ là giả định).

---

## 0. Đọc nhanh: mô hình đang giải bài toán gì

Mỗi ngày giao hàng là một bài toán. Nhà máy có **đội xe giống hệt nhau, mỗi xe chở tối đa 16 m³, không giới hạn số xe, mỗi xe đi một chuyến**. Mỗi điểm cần giao là một **khách trong ngày đó**. Khách bán lẻ nhận hàng ban đêm (21:00–06:00), nhà phân phối và công ty nhận ban ngày (08:00–17:00). Xe chạy 50 km/h ban đêm và 30 km/h ban ngày, không tính kẹt xe.

ALNS phải xếp mọi khách lên các xe sao cho, theo thứ tự quan trọng giảm dần:
1. **dùng ít xe nhất**;
2. **ít phải chia hàng của một khách cho nhiều xe nhất**;
3. **đi ít km nhất và ít phải làm quá giờ nhất**.

Ưu tiên 1 được làm như bài báo gốc của ALNS (Ropke & Pisinger 2006): trước tiên cố bớt xe đến mức không bớt được nữa, rồi mới tối ưu phần còn lại.

---

## 1. Quyết định chung

| # | Quyết định | Giá trị chốt | Nguồn chuẩn |
|---|---|---|---|
| D1 | Khôi phục ALNS v0.3 | **Không.** Viết lại theo lộ trình trên nền code hiện tại | alns.md |
| D2 | Portfolio | **6 destroy × 3 repair × 4 degree = 72 action** (từ D30; trước đó 5 degree = 90 action) | alns.md |
| D3 | Degree | **[0.10, 0.20, 0.30, 0.40]** (từ D30; trước đó có 0.50), là tỷ lệ số **node** bị xóa | alns.md |
| D4 | Giờ xuất phát | **Không có giờ chung.** Mỗi xe rời nhà máy vừa kịp tới khách đầu tiên đúng giờ mở nhận hàng (mục 4) | data-scope (time window) + alns.md (quy tắc) |
| D5 | Giới hạn thời lượng tuyến | ~~Không có~~ → **thay bằng D23** (hard cap 720 phút, 07/12/2026) | alns.md |
| D6 | Ngưỡng overtime | Tuyến dài quá **480 phút** kể từ lúc xe xuất phát thì phần vượt là overtime (chi phí mềm) | alns.md |
| D7 | Hệ số overtime | **0.5 / phút** (tạm) | alns.md |
| D8 | Số xe | **Không giới hạn**. Giai đoạn 2 khóa số xe bằng số tìm được ở giai đoạn 1 (D12) | data-scope + alns.md |
| D9 | Sức chứa xe | **16 m³**, một loại xe | data-scope |
| D10 | Chia hàng của một khách cho nhiều xe | (a) **Bắt buộc**, làm ở bước dựng dữ liệu: khách > 16 m³ được chia theo DO, DO > 16 m³ chia theo dòng hàng (First-Fit Decreasing). (b) **Tùy chọn**, làm trong ALNS: một node ≤ 16 m³ được chia theo **thùng** chỉ khi việc đó giúp bớt xe. Mỗi phần phải đúng time window (mục 4c) | data-scope (a) + alns.md (b) |
| D11 | Thứ tự ưu tiên | **(1) ít xe → (2) ít tách → (3) km + overtime** | alns.md |
| D12 | Cách đạt "ít xe nhất" | **Hai giai đoạn** theo Ropke & Pisinger (2006, mục 3.7). Bỏ route **ít m³ nhất**; DSAC chọn operator ở **giai đoạn 2** (mục 3.5) | alns.md |
| D13 | Thời gian chạy | `τ = km / v × 60`, **50 km/h tới khách bán lẻ (đêm), 30 km/h tới NPP/công ty (ngày)**; không xét kẹt xe | data-scope |
| D14 | Đơn vị node | **(ngày, customer_key)**: gộp các DO của cùng một khách trong ngày | data-scope |
| D15 | Thời gian phục vụ | **15 phút + 2 phút/m³** cho mỗi lần ghé | data-scope |
| D16 | Phạt tách đơn ở giai đoạn nào | **Chỉ giai đoạn 2.** Giai đoạn 1 tách theo thùng miễn phí (`c_s = 0` trong F1), để việc tách không bao giờ cản bớt xe. Đây là cách hiện thực đúng thứ tự D11 (mục 3.6) | alns.md |
| D18 | Time window | **Chốt làm giả định của mô hình:** NPP/Công ty T2–T6 08:00–17:00, T7 08:00–12:00, CN không nhận; Bán lẻ T2–CN 21:00–06:00 (mục 4). Ghi trong báo cáo là giả định theo loại khách, chưa xác nhận với doanh nghiệp | data-scope + alns.md |
| D19 | Trần số lần ghé bị xóa | **count = min(⌈ρ·n⌉, 100)**, trần 100 theo Ropke & Pisinger (2006), áp cho mọi degree (mục 2.2) | alns.md |
| D20 | Cách làm D10b trong code | Mỗi khách NPP/Công ty được **chia sẵn thành các phần d/2, d/4, …, d/2^k, d/2^k** (phần nhỏ nhất ≤ 0,5 m³, `data.split_min_part_m3`), cùng `customer_key`, vị trí, time window. Mỗi phần là một node; ALNS tự do xếp các phần lên các xe. Các phần **liền kề trên cùng xe là một lần ghé** (15 phút cố định tính một lần). Bán lẻ không chia (mục 4c) | alns.md |
| D21 | Chi phí chèn của repair | Δkm + c_ot·ΔOT + c_s·ΔSPLIT ở **cả hai giai đoạn** (heuristic chọn vị trí). Hàm mục tiêu không đổi: F1 giai đoạn 1 vẫn không có c_s (D16) | alns.md |
| D22 | Tách mới ở giai đoạn 2 | **Được**, nếu lợi hơn c_s (đúng cách đã dùng khi hiệu chỉnh c_s, mục 3.6). Thay quy tắc cũ "giai đoạn 2 không tạo thêm lần tách" | alns.md |
| D23 | Hard cap thời lượng tuyến | **H_r ≤ 720 phút (12 giờ)**, ràng buộc cứng; overtime sau 480 phút vẫn là chi phí mềm (D6). Lý do: không có cap thì ngày T2/T4 một xe giao NPP ban ngày rồi bán lẻ ban đêm, tuyến ~23 giờ (mục 3.8) | alns.md |
| D24 | Làm nguội SA | **Tự chỉnh theo số vòng**: c = end_temp_frac^(1/số vòng), end_temp_frac = 0,002 (`search.stageX.cooling: auto`). Với 25.000 vòng c ≈ 0,99975 như Ropke; chạy ít vòng thì vẫn nguội hết khi kết thúc (mục 9.3.1) | alns.md |
| D25 | Dừng sớm | Giai đoạn 1: mỗi lần thử dừng khi 2.000 vòng liền bank không giảm, **kể cả khi bank < 5** (`min_bank: 0`; Ropke: 5). Giai đoạn 2: dừng khi **5.000 vòng liền best không giảm** (`no_improve`), tối đa 25.000 vòng; tùy chọn `time_limit_sec` | alns.md |
| D26 | Giai đoạn 1 khi chạy nhiều seed | Chạy **một lần mỗi ngày, seed 0**, lưu `data/stage1_cache.pkl`; mọi seed và mọi phương pháp (baseline, DSAC) bắt đầu giai đoạn 2 từ cùng nghiệm. Seed chỉ ảnh hưởng giai đoạn 2 | alns.md |
| D27 | DSAC đánh giá trong cùng vòng lặp | DSAC chỉ thay **bộ chọn operator** (`sacd/selector.PolicySelector`) trong `twostage.lns`; SA, làm nguội, dừng sớm, ngân sách, file đầu ra giống baseline. Khi train, `sacd/env.py` cũng dùng T0 Ropke và làm nguội tự chỉnh theo horizon (bỏ `env.sa` cũ: T0 = 0,05·F0, c = 0,97). Thu dữ liệu GAT (`GAT/collect.py`) cũng dùng cùng SA từ 08/12/2026 (bỏ `sa_start_ratio` 0,05 và `sa_cooling` 0,98); từ v1.21 chạy chính giai đoạn 2 của baseline (`twostage.lns` + Roulette, làm nguội theo `search.stage2.iterations`, chỉ tắt `no_improve`) và lấy state ở các độ sâu `collect.depths` | alns.md |
| D28 | Gộp lần ghé theo địa chỉ giao (`site_id`) | Các mã khách **cùng `point_id`** (cùng địa chỉ giao, kể cả khác `customer_key` / `customer_id`) là một **site**. Trên một xe, các stop cùng site **phải liền nhau** (ràng buộc cứng) và là **một lần ghé**: 15 phút cố định tính một lần. SPLIT vẫn đếm theo `customer_key`. Contract `data.site_key: point_id` (null = site theo `customer_key`). Chỉ áp trong code (`prepare`), **không sửa dữ liệu** trong `Data/`. Lý do: thư viện có 363 điểm chung ≥ 2 mã khách; trước D28 ALNS xếp xen kẽ các mã ở cùng điểm (0 km) thành nhiều lần ghé, ví dụ 25/09 có 14 lần ghé lặp không liền kề, đều ở điểm 513 (08/12/2026) | alns.md |
| D30 | Bỏ degree 0.50 | Degree còn [0.10, 0.20, 0.30, 0.40], **72 action**. Lý do: (i) vì trần 100 (D19), 0.50 cho cùng số lần ghé bị xóa như 0.40 trên mọi instance từ 250 node (42% pool train sau D31; 52% ở pool cũ); (ii) 0.50 có tỉ lệ thất bại / bị từ chối cao nhất và tốn gấp 3 lần mỗi vòng so với 0.10; (iii) A/B có cặp 8 ngày × 3 seed không cho thấy bỏ nó làm xấu kết quả (ΔF −0,47%, Wilcoxon p = 0,48) và nhanh hơn 10%. Không được viết là bỏ 0.50 làm nghiệm tốt hơn. Bằng chứng: `docs/improve.md` mục 1 (08/12/2026) | improve.md |
| D31 | Tách ngày cho bộ sinh pool | Bộ sinh train/val chỉ ước lượng nhu cầu, tần suất khách, quy mô kịch bản từ 17, 18, 21, 22, 24/09 (`data.pool_fit_days`); 19, 23, 25/09 là test giữ ngoài (held-out). `summary.csv` có cột `held_out`; kết quả DSAC/GAT báo tách hai nhóm. Chi tiết và số đo: `docs/data-scope-decisions.md` (08/12/2026) | data-scope |
| D29 | `related_removal` = Shaw removal của Ropke & Pisinger (2006) | Trọng số khoảng cách / giờ phục vụ / khối lượng = 9 / 3 / 2, chọn ngẫu nhiên với p = 6 như bài gốc (mục 2.3). Thay công thức cũ không có nguồn (08/12/2026) | alns.md |
| D17 | `c_s`, `γ` | **c_s = 20** (1 lần tách ≈ 20 km ≈ 40 phút overtime); **γ = 2000** (mỗi node trong bank). Hiệu chỉnh trên 3 ngày thật (mục 3.6) | alns.md |

---

## 2. Không gian hành động

### 2.1. Thứ tự registry

Thứ tự dưới đây quyết định `action_id`. **Không được đổi thứ tự** khi đã có checkpoint. Đổi thứ tự là đổi registry, và phải thu dữ liệu, pretrain GAT, train DSAC lại.

| d | Destroy | r | Repair | k | Degree |
|---:|---|---:|---|---:|---:|
| 0 | `random_customer_removal` | 0 | `greedy_repair` | 0 | 0.10 |
| 1 | `random_route_removal` | 1 | `criticality_repair` | 1 | 0.20 |
| 2 | `string_removal` | 2 | `regret_repair` | 2 | 0.30 |
| 3 | `worst_removal` | | | 3 | 0.40 |
| 4 | `sequence_removal` | | | | |
| 5 | `related_removal` | | | | |

```text
action_id = (d · 3 + r) · 4 + k          (0 … 71; trước D30: · 5, 0 … 89)
```

### 2.2. Degree → số node bị xóa

```text
count = min(n, max(1, ceil(rho · n)), 100)   n = số node của instance (sau khi chia khách quá tải)
                                              100 = trần của Ropke & Pisinger (2006), D19
```

| n | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 (đã bỏ, D30) | Số mức khác nhau (5 degree cũ) |
|---:|---:|---:|---:|---:|---:|---:|
| 22 | 3 | 5 | 7 | 9 | 11 | 5 |
| 64 | 7 | 13 | 20 | 26 | 32 | 5 |
| 110 | 11 | 22 | 33 | 44 | 55 | 5 |
| 200 | 20 | 40 | 60 | 80 | 100 | 5 |
| 250 | 25 | 50 | 75 | 100 | 100 | 4 |
| 445 | 45 | 89 | 100 | 100 | 100 | 3 |
| 493 | 50 | 99 | 100 | 100 | 100 | 3 |

- Các ngày dữ liệu thật có từ 22 đến 493 node sau khi chia bắt buộc, và 83–637 node sau khi chia phần D20 (`split_min_part_m3 = 0,5`). Với n ≤ 200 cả 5 mức khác nhau.
- **Hệ quả của trần (D19), cần nêu trong báo cáo:** với n > 200, các mức cao bị trần cắt về 100 và cho cùng số lần ghé bị xóa. Ở ngày T2/T4 (538–637 node sau D20), degree 0.2 đến 0.5 đều cho 100, nên thực chất chỉ còn 2 mức. Trước D30 registry giữ 90 action và DSAC thấy các action trùng tác dụng trên instance lớn; **D30 bỏ degree 0.50** vì trùng với 0.40 trên mọi instance từ 250 node (`docs/improve.md` mục 1). Sau D30, ngày T2/T4 vẫn chỉ còn 2 mức (0.20–0.40 cùng cho 100). Lý do chấp nhận: không có trần thì một vòng trên ngày ~450 node mất tới 60 giây (`SAC-ALNS/report.md` mục 3.4), không huấn luyện được.
- Degree 0.40–0.50 làm repair chậm rõ rệt (đo 05/12 với repair legacy, n = 50: regret khoảng 33–46 ms, so với khoảng 11 ms ở degree 0.20). Với ngày gần 500 node, một vòng ALNS ở degree 0.50 sẽ chậm đáng kể; cần đo lại khi có repair mới.
- Entropy của phân phối đều: log 72 ≈ 4,28 nats (90 action cũ: log 90 ≈ 4,50).
- Nếu một node đã bị chia trong ALNS (D10b), mỗi phần là một lần ghé; `count` vẫn đếm theo **lần ghé**.

### 2.3. Cách mỗi destroy dùng `count` (đã code 07/12/2026, `alns/vrp/destroyopt.py`)

Quy tắc chung: **mọi destroy phải xóa đúng `count` lần ghé**, và tổng hàng trong các route cộng phần bị xóa phải bằng đúng tổng hàng của instance.

| Destroy | Cách chọn `count` lần ghé |
|---|---|
| `random_customer_removal` | Chọn đều ngẫu nhiên |
| `random_route_removal` | Chọn route theo xác suất tỷ lệ nghịch độ dài, xóa cả route; lặp đến khi đủ `count`. Route cuối có thể chỉ bị xóa một phần (phần đầu route) |
| `string_removal` | Xóa các đoạn liên tiếp quanh các node gần một tâm ngẫu nhiên, mỗi route một đoạn mỗi lượt, dài tối đa bằng số lần ghé trung bình mỗi route, **không vòng qua hai đầu route**, đến khi đủ `count` |
| `worst_removal` | Lặp `count` lần: xếp lần ghé theo km tiết kiệm giảm dần (**tính cả nhà máy ở hai đầu route**), chọn vị trí ⌊y^3·L⌋, y ~ U(0,1) (Ropke & Pisinger 2006, p = 3) |
| `sequence_removal` | Nối các route thành một chuỗi, xóa đúng `count` lần ghé liên tiếp |
| `related_removal` | **Shaw removal theo Ropke & Pisinger (2006, mục 3.1.1), D29.** Độ liên quan R(i,j) = 9·d_ij/d_max + 3·\|T_i − T_j\|/(T_max − T_min) + 2·\|q_i − q_j\|/q_max (R nhỏ = liên quan nhiều; T = giờ bắt đầu phục vụ trong nghiệm hiện tại). Chọn node gốc ngẫu nhiên; mỗi bước lấy một node đã xóa làm tham chiếu, xếp các node còn lại theo R tăng dần, xóa node ở vị trí ⌊y^6·\|L\|⌋, y ~ U(0,1), đến khi đủ `count`. Bản cũ 1/(d/d_max + cùng_route + 0,1) coi hai node cùng tuyến là ÍT liên quan (ngược Shaw) và luôn lấy argmax |

Mọi destroy chỉ xóa node đang nằm trên route (ở giai đoạn 1, node trong request bank giữ nguyên).

Repair: số route tối đa lấy từ `state.max_routes`. Dựng nghiệm ban đầu: mở route tự do. Giai đoạn 1: số route = số xe đang thử; không chèn được thì node ở lại request bank. Giai đoạn 2: **không được** vượt N\*; không chèn hết thì action thất bại (`try_action` trả `None`). Ba repair chọn vị trí theo chi phí chèn D21.

---

## 3. Hàm mục tiêu (objective function)

### 3.1. Công thức

Bài toán được giải theo **hai giai đoạn** (D12, mục 3.5):

```text
Giai đoạn 1 (giảm xe):     cực tiểu  F1(S) = γ · |bank(S)| + c_d · D(S) + c_ot · OT(S)   trên số route đang thử
                           (không có c_s: tách đơn miễn phí ở giai đoạn này, D16)
Giai đoạn 2 (tối ưu):      cực tiểu  F(S)  = c_s · SPLIT(S) + c_d · D(S) + c_ot · OT(S)
                           với số xe khóa ở N* tìm được từ giai đoạn 1
```

| Ký hiệu | Định nghĩa | Đơn vị |
|---|---|---|
| `N_xe(S)` | Số route không rỗng = số xe dùng. **Không nằm trong F**; được cực tiểu ở giai đoạn 1 | xe |
| `bank(S)` | Các node (hoặc phần node) chưa được xếp lên xe nào. Chỉ được phép tồn tại ở giai đoạn 1 | node |
| `SPLIT(S)` | Σ_khách (số xe ghé khách đó − 1) | lần tách |
| `D(S)` | Tổng km mọi route, gồm cả chặng từ nhà máy ra và chặng về | km |
| `OT(S)` | Σ_route max(0, H_r − 480), với H_r = giờ về nhà máy − giờ xuất phát của route đó | phút |
| `γ` | Phạt mỗi node chưa xếp, lớn hơn chi phí chèn đắt nhất của một node | |

*(Trước v1.4: F có thêm `c_v · N_xe` với `c_v = 100`. Đã bỏ, vì với overtime tối đa nhiều giờ, một nghiệm bớt xe vẫn có thể bị chấm tệ hơn, tức không giữ được ưu tiên 1.)*

### 3.2. Ràng buộc cứng (vi phạm là nghiệm không hợp lệ)

1. **Giao đủ hàng:** với mỗi khách, tổng hàng qua mọi lần ghé đúng bằng hàng của khách. Không thiếu, không thừa. Ở giai đoạn 2 không còn hàng nào trong bank.
2. **Sức chứa:** tổng m³ trên mỗi xe ≤ **16 m³**.
3. **Time window** là cửa sổ **bắt đầu phục vụ**: `A_i = B_j + s_j + τ_ji`, `B_i = max(A_i, e_i)`, và phải có `B_i ≤ l_i`. Đến sớm thì chờ. Mỗi lần ghé (kể cả từng phần của một khách bị chia) đều phải thỏa.
4. **Mỗi xe một chuyến.** Một xe ghé mỗi site (địa chỉ giao, D28) tối đa một lần: các stop cùng site trên một xe phải liền nhau (`routing.sites_contiguous`, lý do `site_not_contiguous` trong `validate_complete`; `verify.py` kiểm lại độc lập).
5. **Giai đoạn 2:** số xe ≤ N\*.

Thời lượng tuyến tối đa 720 phút (D23, ràng buộc cứng). Từ 480 đến 720 phút: hợp lệ, bị tính overtime.

### 3.3. Trọng số

| Trọng số | Giá trị | Trạng thái | Ý nghĩa |
|---|---:|---|---|
| `c_v` (mỗi xe) | **không dùng** | Thay bằng giai đoạn 1 (D12) | |
| `c_s` (mỗi lần tách) | **20** | **Chốt** 06/12/2026 (mục 3.6). Chỉ dùng ở giai đoạn 2 (D16). Không tài liệu nào trong `Tài liệu cho Thesis` cho sẵn giá trị | Một khách nhận hàng từ thêm một xe = 20 km = 40 phút overtime |
| `c_d` (mỗi km) | **1** | Tạm | Đơn vị gốc |
| `c_ot` (mỗi phút overtime) | **0.5** | Tạm (bản v0.3 từng dùng 0.1) | 1 phút overtime = 0,5 km |
| `γ` (mỗi node trong bank) | **2000** | **Chốt** 06/12/2026 (mục 3.6). Theo bài gốc: "giá trị rất lớn"; đặt γ = 0 khi tính nhiệt độ SA ban đầu | Giá trị nhỏ nhất mà kết quả không còn đổi khi tăng γ |

Việc cần làm khi chốt báo cáo:
1. Lấy chi phí thật (chi phí mỗi km, tiền làm thêm mỗi phút) hoặc ghi rõ đây là giả định.
2. ~~Chọn `c_s` từ dữ liệu~~: đã làm (mục 3.6). Chạy lại kiểm tra trên code chính khi xong GĐ2–GĐ5.
3. Phân tích độ nhạy, ít nhất `c_ot ∈ {0.1, 0.5, 1.0}`: công cụ ở `SAC-ALNS/sen_anl/` (`sen_anl.run`, `sen_anl.compare`; v1.25), chưa chạy.
4. Báo cáo riêng từng thành phần (số xe, số lần tách, km, phút overtime), không chỉ F.

### 3.4. F được dùng ở đâu

| Nơi dùng | Cách dùng |
|---|---|
| `alns/vrp/routing.py` → `objective`, `objective_parts` | Nguồn duy nhất tính F và các thành phần |
| SA (`sa_accept`) | `delta = F(candidate) − F(current)` (giai đoạn 1 dùng F1) |
| Reward DSAC (`sacd/env.py`) | Giai đoạn 2: `R = scale · [F(S_t) − F(S_{t+1}) + beta_best·1(best mới) − lambda_fail·1(fail)]` |
| Nhãn pretrain GAT (`GAT/collect.py`, `GAT/dataset.py`) | `collect` lưu `delta = F(S_t) − F(S'_t)` (trước SA, giai đoạn 2); pretrain dùng nhãn tương đối `delta / F(S_t)` (từ v1.19, cùng thang với reward DSAC) |
| Đánh giá | N\*, rồi F_best trung bình trên validation/test, kèm từng thành phần |

`CvrptwState.objective()` legacy (chỉ cộng arc cost, và thực tế đang cộng thời gian) **không được dùng**.

### 3.5. Giảm số xe theo bài gốc (D12) — ghi chú cho báo cáo

**Nguồn:** Ropke, S. & Pisinger, D. (2006). *An Adaptive Large Neighborhood Search Heuristic for the Pickup and Delivery Problem with Time Windows.* Transportation Science 40(4). Mục 1 (hàm mục tiêu), 3.5 (nhiệt độ đầu), 3.7 (*Minimizing the number of vehicles used*), 4.4.3 (α = β = 1). Bản trong thư mục: `Tài liệu cho Thesis/An_adaptive_large_neighborhood_search.pdf`.

**Bài gốc làm gì:**
- Hàm mục tiêu là `α·quãng đường + β·tổng thời gian xe chạy + γ·số yêu cầu trong request bank`. Không có chi phí xe; γ "rất lớn".
- Coi "ít xe nhất" là ưu tiên số 1 theo thông lệ VRP, và giải bằng **hai giai đoạn dùng cùng một ALNS**:
  1. **Giảm xe:** từ một nghiệm hợp lệ, **bỏ một route**, đưa các yêu cầu của route đó vào **request bank**, chạy ALNS với γ lớn để xếp lại hết. Xếp được thì có số xe tối thiểu mới; dừng ngay, bỏ tiếp một route. Không xếp được thì **lùi về nghiệm hợp lệ gần nhất**.
  2. **Tối ưu thứ cấp:** từ nghiệm đó chạy ALNS bình thường để giảm quãng đường.
- Ngân sách: toàn bộ giai đoạn 1 tối đa **Φ = 25.000** vòng; một lần chạy dừng sớm khi còn **≥ 5** yêu cầu trong bank và **τ = 2.000** vòng liền không giảm. Khi tính nhiệt độ SA ban đầu thì đặt γ = 0.
- Giả định: **đội xe đồng nhất, số xe không giới hạn**. Cả hai khớp với dữ liệu của luận văn (D8, D9).

**Áp vào mô hình này:**

| Bước | Cách làm | Ai quyết định |
|---|---|---|
| Nghiệm ban đầu | Clarke–Wright (bản song song) có kiểm tra hợp lệ: saving theo **km**, nối i (cuối route) → j (đầu route), không đảo chiều route (có time window); kiểm tra tải, time window, cap 720 phút, liền khối site (D28). Khách còn ở đầu/cuối route thì vẫn ghép tiếp được (bản trước 08/12/2026 khóa khách sau lần ghép đầu và dùng saving theo phút). Các khách quá tải đã được chia ở bước dựng dữ liệu | Thiết kế luận văn |
| Giai đoạn 1 | Bỏ route có **ít m³ nhất**; cực tiểu `F1 = γ·|bank| + c_d·D + c_ot·OT` (không có `c_s`, D16). Request bank chỉ tồn tại trong giai đoạn này. Một khách ≤ 16 m³ chỉ được chia theo thùng (D10b) trong giai đoạn này, vì chỉ ở đây việc chia mới có thể bớt xe | Tiêu chí chọn route là của luận văn (bài gốc không nói) |
| Giai đoạn 2 | Khóa số xe = N\*; cực tiểu `F = c_s·SPLIT + c_d·D + c_ot·OT`. DSAC chọn operator ở giai đoạn này | Thiết kế luận văn |
| Ngân sách | Theo bài gốc: Φ = 25.000, τ = 2.000, ngưỡng 5. Có thể thu nhỏ theo kích thước instance nhưng phải ghi lại | Bài gốc |
| So sánh công bằng | Giai đoạn 1 chạy bằng **cùng một quy trình (roulette ALNS)** cho mọi phương pháp, nên mọi phương pháp bắt đầu giai đoạn 2 từ cùng N\* | Thiết kế luận văn |

**Ghi chú cho báo cáo:**
1. Ưu tiên "ít xe nhất" được xử lý **lexicographic bằng hai giai đoạn** theo Ropke & Pisinger (2006), không bằng chi phí cố định mỗi xe. Hệ quả: mô hình không bao giờ đánh đổi "thêm xe để giảm km/overtime".
2. Vì số xe bị khóa ở giai đoạn 2, reward DSAC chỉ phản ánh tách đơn, km và overtime, không bị chi phối bởi các lần đổi số xe.
3. Phần là thiết kế của tác giả (không phải của bài gốc): chọn route ít m³ nhất để bỏ, DSAC chỉ ở giai đoạn 2, việc chia khách theo thùng.
4. **Nhiệt độ SA ban đầu T0** tính **một lần** trên nghiệm Clarke–Wright (công thức Ropke mục 3.5, γ = 0) và **dùng lại cho giai đoạn 2** (`twostage.solve` truyền `start_info["T0"]`), không tính lại trên nghiệm bắt đầu giai đoạn 2. Ví dụ 25/09 (trước D28): T0 = 125 trong khi F lúc vào giai đoạn 2 là 2.946, tức SA giai đoạn 2 khá "lạnh" (nhận nghiệm tệ hơn ~4% F với xác suất 0,5 ở vòng đầu). Đây là lựa chọn có chủ ý để mọi phương pháp dùng cùng T0; cần ghi rõ khi báo cáo.

### 3.6. Hiệu chỉnh `c_s` và `γ` (06/12/2026) — số liệu cho báo cáo

**Cách làm.**
- Dùng một prototype độc lập, viết đúng các quyết định v1.5:
  - D4 xuất phát theo từng xe;
  - D6/D7 overtime sau 480 phút, `c_ot = 0.5`;
  - D9 16 m³;
  - D10b chia theo thùng;
  - D12 hai giai đoạn;
  - D13 tốc độ 30/50 km/h;
  - D15 phục vụ 15 + 2·m³.
- Mỗi nghiệm được kiểm tra khả thi độc lập: giao đủ hàng, sức chứa, time window.
- Dữ liệu là 3 ngày thật:

  | Ngày | Cận dưới số xe | Ghi chú |
  |---|---|---|
  | 17/09 | 16 | ngày nhẹ |
  | 24/09 | 16 | ngày nhẹ |
  | 25/09 | 26 | 64 node, 413,9 m³, xe đầy trung bình 99,5% |

- Mỗi cấu hình chạy 5 seed. Ngân sách thu nhỏ: Φ = 3.000, τ = 300, 2.000 vòng ở giai đoạn 2.
- Prototype có 4 destroy (random, worst, related, route) và 1 repair (greedy có chia theo thùng). Vì vậy số liệu tuyệt đối có thể khác code chính, nhưng xu hướng thì dùng được.

**(1) Phạt tách ở giai đoạn 1 làm hỏng ưu tiên "ít xe" → D16.**

Khi tính `c_s` ở cả hai giai đoạn (γ = 2000), ngày 25/09:

| c_s | 0 | 10 | 20 | 50 | 500 |
|---|---:|---:|---:|---:|---:|
| Số xe N\* | 26 | 26,6 | 26,8 | 27 | 27,8 |

Nghĩa là thuật toán chấp nhận thêm xe để khỏi tách đơn, trái với D11. Khi giai đoạn 1 tách miễn phí, N\* = cận dưới ở **mọi** mức `c_s` trên cả 3 ngày.

**(2) Quét `c_s`** (giai đoạn 1 tách miễn phí, γ = 2000; trung bình 5 seed):

| Ngày | c_s | Số lần tách | km | Overtime (phút) |
|---|---:|---:|---:|---:|
| 17/09 | 0 | 8,4 | 928 | 356 |
| | 10 | 3,0 | 942 | 351 |
| | **20** | **1,0** | **963** | **361** |
| | 50 | 0,4 | 981 | 370 |
| | 100 | 0,0 | 998 | 374 |
| 24/09 | 0 | 9,8 | 978 | 395 |
| | 10 | 3,4 | 986 | 400 |
| | **20** | **2,8** | **997** | **418** |
| | 50 | 2,2 | 1.037 | 511 |
| | 100 | 1,8 | 1.027 | 571 |
| | 500 | 1,6 | 1.018 | 885 |
| 25/09 | 0 | 43,8 | 1.694 | 1.226 |
| | 10 | 28,0 | 1.719 | 1.216 |
| | **20** | **25,2** | **1.703** | **1.216** |
| | 50 | 21,0 | 1.688 | 1.371 |
| | 100 | 16,8 | 1.684 | 1.440 |
| | 500 | 15,0 | 1.670 | 2.814 |

- **Từ 0 lên 20:** số lần tách giảm 88% (17/09), 71% (24/09) và 42% (25/09), trong khi km chỉ tăng 0,5–4% và overtime gần như không đổi.
- **Từ 50 trở lên:** số lần tách giảm thêm rất ít, nhưng overtime tăng mạnh (24/09: +23% ở 50, gấp 2,2 lần ở 500; 25/09: gấp 2,3 lần ở 500). Đây là điểm gãy của đường cong.
- **Ngày 25/09 tách nhiều là do cấu trúc**, không phải do phạt yếu: xe đầy 99,5% nên phải chia hàng mới đủ chỗ.
- **Chốt `c_s = 20`.** Diễn giải trong báo cáo: một lần tách đơn tương đương 20 km chạy thêm, hay 40 phút overtime.

**(3) Quét `γ`** (`c_s = 20`, giai đoạn 1 tách miễn phí). Số xe N\*:

| Ngày (cận dưới) | γ = 60 | 200 | 500 | 2000 | 10000 |
|---|---:|---:|---:|---:|---:|
| 17/09 (16) | 17 | 16,2 | 16 | 16 | 16 |
| 24/09 (16) | 17 | 16,8 | 16 | 16 | 16 |
| 25/09 (26) | 28,2 | 27,0 | 26,4 | **26** | 26 |

- **γ nhỏ:** để node trong bank rẻ hơn nhồi node vào xe khác và chịu thêm overtime, nên không bớt được xe.
- **Từ γ = 2000 trở lên:** kết quả trùng khớp ở mọi seed.
- **Chốt `γ = 2000`**, giá trị nhỏ nhất bão hòa trên cả 3 ngày. Diễn giải: γ lớn hơn chi phí chèn đắt nhất của một node (km + 0,5·overtime), nên "một node chưa giao luôn tệ hơn mọi cách chèn khả thi", đúng tinh thần Ropke & Pisinger (2006).

**(4) Đánh đổi cần nêu trong báo cáo.**

Ngày 25/09, `c_s = 20`:

| Phương án | Số xe | km | Overtime |
|---|---:|---:|---:|
| γ = 2000 | 26 | 1.703 | ~1.216 phút |
| γ = 200 | 27 | 1.600 | 0 |

Bớt 1 xe tốn khoảng 20 giờ overtime cộng dồn. Theo D11 mô hình chọn 26 xe. Nếu doanh nghiệp tính chi phí thật (lương tài xế, thuê xe) thì đây là điểm để thảo luận lại D11 hoặc `c_ot`.

**Giới hạn.**
- Chỉ 3 ngày và 5 seed.
- Prototype chưa có đủ 6 × 3 operator.
- Ở giai đoạn 2, prototype vẫn cho tạo lần tách mới nếu lợi hơn `c_s` (bản 4c cũ quy định giai đoạn 2 không tạo thêm lần tách). Trên thực tế giai đoạn 2 chủ yếu **gộp** các phần lại (25/09: 35,6 lần tách sau giai đoạn 1 xuống 25,2), nên kết luận về `c_s` không đổi. Từ v1.8 code chính làm giống prototype (D22).
- Phải chạy lại kiểm tra trên code chính khi xong GĐ2–GĐ5.
- Mã và dữ liệu thô: `Claude outputs/calibration_cs_gamma/` (`proto.py`, `sweep.py`, `gfree.py`, `cs.csv`, `free.csv`, `g50.csv`, `gfree.csv`).

### 3.7. Kết quả baseline roulette ALNS trên 8 ngày thật (07/12/2026, sau đợt sửa gộp, **trước D23**)

> Bảng này chạy khi chưa có hard cap 720 phút. Kết quả sau D23: mục 3.8.

Chạy `python -m alns.vrp.twostage` (1 seed; giai đoạn 1 theo contract Φ = 25.000, τ = 2.000; **giai đoạn 2 rút xuống 10.000 vòng** thay vì 25.000 để kịp thời gian; máy cloud 2 nhân). File: `SAC-ALNS/results/baseline_real.csv`. Mọi nghiệm qua `tests/check_twostage.py` (kiểm tra độc lập).

| Ngày | Thứ | Node (sau D20) | Xe ban đầu (CW) | Xe N\* | Cận dưới | Tách tối thiểu* | Tách | km | Overtime (phút) | F |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17/09 | T5 | 152 | 17 | **16** | 16 | 6 | 6 | 935,6 | 384 | 1.247,7 |
| 18/09 | T6 | 140 | 15 | **14** | 14 | 3 | 5 | 840,6 | 0 | 940,6 |
| 19/09 | T7 | 83 | 9 | **8** | 8 | 0 | 2 | 561,8 | 0 | 601,8 |
| 21/09 | T2 | 538 | 25 | **15** | 15 | 2 | 7 | 1.421,5 | 10.699 | 6.910,8 |
| 22/09 | T3 | 121 | 15 | **14** | 14 | 3 | 5 | 856,7 | 366 | 1.139,5 |
| 23/09 | T4 | 637 | 33 | **24** | 24 | 10 | 14 | 2.057,7 | 10.928 | 7.801,5 |
| 24/09 | T5 | 145 | 18 | **16** | 16 | 4 | 6 | 997,1 | 407 | 1.320,7 |
| 25/09 | T6 | 228 | 30 | **26** | 26 | 11 | 38 | 1.789,7 | 530 | 2.814,5 |

\* Tách tối thiểu = Σ_khách (⌈m³ / 16⌉ − 1), tức số lần tách không tránh được vì khách lớn hơn một xe.

Nhận xét:
- **Giai đoạn 1 chạm cận dưới số xe ở cả 8 ngày**, chỉ sau 1–12 vòng (≤ 1 giây). Lý do: được tách phần miễn phí (D16, D20) và không có giới hạn thời lượng tuyến (D5).
- Ngày 25/09 xe đầy trung bình 99,5% nên còn 38 lần tách (27 lần ngoài phần bắt buộc). Bản prototype hiệu chỉnh (mục 3.6) cũng cần ~25 lần tách tùy chọn ở 26 xe.
- **Ngày T2/T4 (21/09, 23/09): overtime ~10.700–10.900 phút**, khoảng 450–710 phút mỗi xe. Một xe giao NPP ban ngày (08:00–17:00) rồi bán lẻ ban đêm (21:00–06:00) thành tuyến ~20 giờ. Hợp lệ theo mô hình hiện tại (D5, D11) nhưng không thực tế với một tài xế. Xem mục 5.
- Thời gian giai đoạn 2: 67–576 giây cho 10.000 vòng (~7–60 ms/vòng tùy số node).

### 3.8. Ảnh hưởng của hard cap 720 phút (D23, 07/12/2026)

Cấu trúc một tuyến ngày 21/09 **khi chưa có cap** (tuyến dài nhất, 15 xe): xuất phát 07:03 → giao 1 NPP lúc 08:00 → **chờ ~12 giờ** → giao 28 cửa hàng bán lẻ 21:00–05:54 → về 06:27 hôm sau. Thời lượng 23,4 giờ, trong đó 716 phút là chờ. Cả 15 tuyến dài 21–23 giờ. Thuật toán làm vậy vì giai đoạn 1 chỉ nhắm số xe ít nhất (D11); thêm xe không bao giờ "rẻ hơn" overtime, mà overtime lúc đó chỉ là chi phí mềm.

Số xe N\* sau giai đoạn 1 (1 seed):

| Ngày | Cận dưới (m³) | Không cap (mục 3.7) | Cap 720 phút | Ngân sách giai đoạn 1 khi có cap |
|---|---:|---:|---:|---|
| 21/09 (T2) | 15 | 15 | **26** | Φ = 25.000 |
| 23/09 (T4) | 24 | 24 | **33** | Φ = 3.000 (thử ngắn) |
| 25/09 | 26 | 26 | **27** | Φ = 25.000 |
| 17/09 | 16 | 16 | **17** | Φ = 3.000 (thử ngắn) |
| 19/09 | 8 | 8 | **8** | Φ = 3.000 (thử ngắn) |

- Với cap, overtime ngày 21/09 giảm từ ~10.700 xuống ~1.370 phút (tính cả giai đoạn 2 ngắn), đổi lại thêm 11 xe. Cận dưới theo m³ (15) không còn là giới hạn thực: ràng buộc chính là khung đêm 9 giờ của bán lẻ và 15 phút phục vụ mỗi cửa hàng.
- Các ngày thường chỉ thêm 0–1 xe.
- Các ô ghi "thử ngắn" cần chạy lại với Φ = 25.000 khi chạy bộ kết quả chính thức.

---

---

### 3.9. Baseline roulette CHÍNH THỨC (08/12/2026) — số liệu cho báo cáo

**Cấu hình:** contract hiện tại (D1–D31, 72 action, cap 720, gộp lần ghé D28); 8 ngày thật × seed 0–4 = **40 lần chạy, 40/40 hợp lệ** (`verify.py`). Giai đoạn 2 tối đa 25.000 vòng, dừng sớm khi 5.000 vòng liền không cải thiện (D25); giai đoạn 1 lấy từ cache seed 0 (D26). Thư mục: `results/20261208-1502_baseline_A`, `-1505_baseline_B`, `-1505_baseline_C` (commit `7cc6080`) và `-2303_bu_21`, `-2304_bu_23`, `-2304_bu_25` (chạy bù seed còn thiếu bằng `--seed_start`, commit `fbbd153`; hai commit chỉ khác CLI và GAT, không khác ALNS). Cả hai commit `git_dirty: false`. (Bảng 3.7 là số cũ, không dùng cho báo cáo.)

| Ngày | n | N\* / lb | F1 (sau GĐ1) | F tb ± sd (5 seed) | CV % | F tốt nhất | Cải thiện % | km tb | Tách tb (tối thiểu) | OT tb (phút) | Tuyến > 480 phút | Dừng GĐ2 | Vòng tb | Giây GĐ2 tb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 17.09 | 152 | 17 / 16 | 1.428,2 | 1.065,7 ± 1,9 | 0,18 | 1.064,3 | 25,4 | 945,7 | 6,0 (6) | 0 | 0 | no_improve 5/5 | 13.730 | 466 |
| 18.09 | 140 | 14 / 14 | 1.261,2 | 908,1 ± 17,3 | 1,90 | 892,1 | 28,0 | 824,1 | 4,2 (3) | 0 | 0 | no_improve 5/5 | 14.135 | 326 |
| 19.09 | 83 | 8 / 8 | 688,8 | 576,8 ± 5,1 | 0,88 | 572,9 | 16,3 | 564,8 | 0,6 (0) | 0 | 0 | no_improve 5/5 | 9.853 | 117 |
| 21.09 | 538 | 25 / 15 | 3.108,8 | 2.351,2 ± 38,0 | 1,62 | 2.308,6 | 24,4 | 1.783,5 | 5,6 (2) | 911 | 12,8 | budget 3/5 | 21.482 | 1.671 |
| 22.09 | 121 | 15 / 14 | 1.486,3 | 966,7 ± 20,1 | 2,07 | 945,1 | 35,0 | 882,7 | 4,2 (3) | 0 | 0 | no_improve 5/5 | 14.151 | 289 |
| 23.09 | 637 | 32 / 24 | 4.893,0 | 3.148,4 ± 26,0 | 0,82 | 3.107,2 | 35,7 | 2.320,8 | 18,0 (10) | 935 | 14,0 | budget 4/5 | 23.197 | 2.254 |
| 24.09 | 145 | 17 / 16 | 1.299,7 | 1.091,9 ± 8,5 | 0,78 | 1.081,4 | 16,0 | 1.003,9 | 4,4 (4) | 0 | 0 | no_improve 5/5 | 12.455 | 372 |
| 25.09 | 228 | 27 / 26 | 3.014,9 | 1.863,0 ± 12,3 | 0,66 | 1.841,2 | 38,2 | 1.567,0 | 14,8 (11) | 0 | 0 | no_improve 5/5 | 20.180 | 1.832 |

(F1 tính bằng hàm mục tiêu giai đoạn 2 trên nghiệm giai đoạn 1. Giây đo trên máy người dùng, 3 tiến trình chạy song song.)

**Hội tụ.** 6 ngày nhỏ / vừa đều dừng vì `no_improve`; best cuối cùng tìm được ở vòng 2.200–17.100 và F_best ở 75% số vòng đã bằng F cuối. Ngày **21 và 23 chưa hội tụ**: 7/10 lần chạy hết ngân sách 25.000 vòng, best cuối ở vòng 21.000–24.900, ở 75% số vòng F_best còn cao hơn F cuối 0,4–0,6%, và trong 2.000 vòng cuối vẫn giảm tới 0,4–0,7% ở một số seed. Thêm vòng có thể giảm thêm khoảng ≤ 1% ở hai ngày này.

**Biến thiên giữa seed nhỏ:** CV ≤ 2,1%, F tốt nhất thấp hơn trung bình ≤ 2,3%. 5 seed là đủ cho so sánh có cặp.

**Cấu trúc tuyến** (seed 0):
- Tuyến NPP: 1,5–2,1 lần ghé, tải 94–100%, 160–200 phút → gần như bài toán xếp thùng, ít chỗ cho ALNS cải thiện km.
- Tuyến bán lẻ ngày 21 / 23: 13–14 tuyến, ~29 lần ghé, **550 phút, trong đó phục vụ 448 phút** (15 phút cố định × ~29 lần ghé), chạy xe chỉ ~100 phút, không chờ. Toàn bộ OT (~910–935 phút/ngày) nằm ở các tuyến này. Nguyên nhân là cấu trúc mô hình, không phải thuật toán: cửa sổ bán lẻ 21:00–06:00 dài 540 phút > 480 phút chuẩn, giai đoạn 1 đã giảm xe tới mức mỗi tuyến bán lẻ gần lấp đầy cửa sổ, còn giai đoạn 2 khóa số xe nên chỉ có thể đổi OT lấy km chứ không thêm xe. Khoảng cách N\* − lb lớn (10 và 8 xe) vì lb tính theo m³; với bán lẻ, ràng buộc thật là thời gian (cửa sổ + 15 phút/lần ghé), nên lb theo m³ không sát.

**Toán tử (giai đoạn 2, gộp 40 lần chạy):**

| Toán tử | Lần dùng | Best mới % | Tốt hơn % | Thất bại % | Thất bại % ở ngày 21/23 |
|---|---|---|---|---|---|
| worst_removal | 205.718 | 0,48 | 18,2 | 6,8 | 11,5 |
| random_customer_removal | 175.624 | 0,37 | 16,3 | 8,8 | 12,1 |
| related_removal (Shaw) | 111.598 | 0,25 | 10,4 | 8,7 | 16,4 |
| string_removal | 104.419 | 0,18 | 8,5 | 8,1 | 22,5 |
| random_route_removal | 24.453 | 0,06 | 2,0 | 7,7 | 44,3 |
| sequence_removal | 24.112 | 0,05 | 2,1 | 9,3 | 28,9 |
| regret_repair | 364.885 | 0,49 | 18,1 | 5,6 | 11,1 |
| criticality_repair | 171.209 | 0,16 | 9,0 | 5,5 | 26,5 |
| greedy_repair | 109.830 | 0,09 | 5,6 | 19,9 | 30,6 |
| degree 0,1 / 0,2 / 0,3 / 0,4 | ~161.000 mỗi mức | 0,44 / 0,31 / 0,29 / 0,28 | 19,1 / 13,9 / 11,7 / 9,5 | 5,2 / 8,4 / 8,9 / 9,4 | |

Roulette học đúng hướng: số lần dùng dồn về worst / random_customer / regret; trọng số cuối (ví dụ ngày 23 seed 0) gần 0 cho random_route, sequence, greedy, criticality. random_route_removal và sequence_removal gần như không tạo cải thiện (≤ 2% vòng tốt hơn, ~0,05% best mới). Đây là điểm DSAC có thể khai thác (chọn toán tử theo trạng thái thay vì trung bình), nên **giữ nguyên bộ 6 × 3 × 4** để so sánh với DSAC.

**Đánh giá (09/12/2026): ALNS đủ ổn để làm mốc so sánh.** Không cần sửa thuật toán trước khi sang GAT / DSAC. Những điểm cần ghi trong báo cáo:
1. Ngày 21 / 23 chưa hội tụ ở 25.000 vòng (≤ 1% còn lại); so sánh DSAC phải cùng ngân sách vòng (và báo thêm thời gian).
2. OT ở ngày 21 / 23 là hệ quả cấu trúc (cửa sổ bán lẻ 540 phút, khóa N\*), không phải lỗi tìm kiếm.
3. lb theo m³ không sát ở ngày nhiều bán lẻ; nếu cần, báo thêm một cận dưới theo thời gian.
4. Toán tử yếu được giữ lại có chủ đích (bộ toán tử chuẩn Ropke & Pisinger, và là chỗ để bộ chọn học được phân biệt).

## 4. Thời gian và đơn vị

| Mục | Giá trị chốt |
|---|---|
| Đơn vị thời gian | phút tính từ 00:00 của ngày giao; > 1440 là sang hôm sau |
| Đơn vị khoảng cách | km |
| Time window (D18, đã chốt) | NPP/Công ty: T2–T6 08:00–17:00 [480, 1020], T7 08:00–12:00 [480, 720], CN không nhận. Bán lẻ: T2–CN 21:00–06:00 [1260, 1800]. Nguồn: `time_window_config.json` trong thư viện dữ liệu |
| **Giờ xuất phát (D4)** | Không có giờ chung. Mỗi xe rời nhà máy lúc `e_đầu − τ_nhà máy→khách đầu`, tức tới khách đầu tiên đúng lúc khách mở nhận hàng, không phải chờ |
| Thời lượng tuyến | H_r = giờ về nhà máy − giờ xuất phát của tuyến đó. Tối đa 720 phút (D23) |
| Ngưỡng overtime (D6) | H_r > 480 phút thì phần vượt tính overtime |
| Thời gian phục vụ (D15) | 15 phút + 2 phút/m³, tính **cho mỗi lần ghé** (khách bị chia cho 2 xe thì tốn 2 lần 15 phút) |
| **Thời gian chạy (D13)** | `τ_ij = km_ij / v × 60` phút |
| Tốc độ | Chặng **tới khách bán lẻ: 50 km/h** (đêm). Chặng **tới NPP/công ty: 30 km/h** (ngày). Chặng về nhà máy: theo tốc độ của khách vừa giao |
| Quãng đường | km đường bộ OSRM (`dist_osrm_km.npy`) nếu có; nếu dùng đường chim bay (haversine) thì nhân hệ số vòng 1,35 |

**Quy tắc giờ xuất phát là thiết kế của luận văn.** Dữ liệu không có giờ xuất phát. Khi giờ xuất phát tự do và không giới hạn thời lượng tuyến, cho xe tới khách đầu đúng giờ mở cửa là cách đơn giản để không tính thời gian chờ vô ích vào H_r và overtime. Có thể cải tiến sau bằng cách lùi giờ xuất phát để giảm chờ ở các khách sau (forward time slack).

**Ghi chú cho báo cáo (D18):** time window được gán **theo loại khách**, không theo từng khách, và chưa xác nhận với doanh nghiệp. Đây là giả định của mô hình, cần nêu trong phần giới hạn. Mọi số liệu về số xe và overtime phụ thuộc giả định này, nhất là khung đêm 540 phút của bán lẻ (giới hạn số điểm mỗi xe ở ngày T2/T4).

**Ghi chú cho báo cáo (D13):** thời gian chạy là **tất định, tốc độ hằng theo ngày/đêm**, không mô hình hóa kẹt xe hay thời gian chạy phụ thuộc giờ (time-dependent VRP). Kết quả thời gian, overtime và mức thỏa time window chỉ đúng trong giả định này; cần nêu trong phần giới hạn của mô hình.

## 4b. Đội xe

| Mục | Giá trị chốt |
|---|---|
| Loại xe | Một loại, đồng nhất |
| Sức chứa | **16 m³** |
| Số xe | **Không giới hạn**; mỗi xe một chuyến/ngày |
| Cận dưới số xe | ceil(tổng m³ của ngày / 16). Ví dụ ngày 23/09 (T4): 377 m³ → tối thiểu 24 xe |

*(Trước v1.5: giới hạn 15 m³ với biên an toàn 1 m³, và tối đa 90 xe. Đã thay theo dữ liệu chuẩn. Nếu muốn giữ biên an toàn thì đổi sức chứa trong dữ liệu, không đổi trong thuật toán.)*

## 4c. Chia hàng của một khách cho nhiều xe (D10, D11)

### Hai loại chia

| Loại | Khi nào | Ở đâu | Đơn vị chia |
|---|---|---|---|
| **(a) Bắt buộc** | Khách có hơn 16 m³ trong ngày | **Bước dựng dữ liệu** (trước ALNS) | Theo DO (giữ nguyên DO nếu ≤ 16 m³); DO > 16 m³ chia theo dòng hàng (Material); xếp bằng First-Fit Decreasing. Mỗi phần thành một node riêng, cùng vị trí |
| **(b) Tùy chọn** | Khách NPP/Công ty; giai đoạn 1 tách miễn phí để bớt xe, giai đoạn 2 mỗi lần tách tốn c_s (D16, D22) | **Trong ALNS** | Theo **phần d/2, d/4, …** chia sẵn (D20), phần nhỏ nhất ≤ 0,5 m³ |

**Ví dụ cho (b).** Xe 1 còn trống 3 m³, khách A có 5 m³. Nếu nhờ chia A mà bớt được một xe, xe 1 chở 3 m³ đầu của A (số thùng nguyên) và 2 m³ còn lại lên xe 2 cùng các khách khác. A được ghé hai lần, mỗi lần đều phải đúng time window và tốn thời gian phục vụ riêng.

### Ràng buộc khi chia

1. Tổng số thùng (hoặc m³) qua mọi phần = hàng của khách.
2. Mỗi phần ≥ 1 thùng (phần nhỏ nhất ≤ 0,5 m³ nhưng luôn lớn hơn nhiều so với một thùng 0,03–0,06 m³; số thùng mỗi phần chưa làm tròn).
3. Một xe ghé mỗi khách tối đa một lần; hai phần trên cùng xe thì gộp lại.
4. Mỗi lần ghé đúng time window.

### Đại lượng

| Ký hiệu | Định nghĩa |
|---|---|
| `SPLIT(S)` | Σ_khách (số xe ghé khách − 1) |
| `SPLIT_bắt buộc` | Phần do chia ở bước dựng dữ liệu; là hằng số với mỗi instance |
| `SPLIT_tùy chọn` | SPLIT − SPLIT_bắt buộc |

### Dữ liệu liên quan

- Ngày 23/09: 2 DO lớn hơn 16 m³ (19,36 m³ và 17,00 m³), mỗi DO cần ít nhất 2 xe. Với sức chứa 16 m³, hai DO 15,24 và 15,58 m³ không còn phải chia.
- Mỗi thùng chỉ khoảng 0,03–0,06 m³, nên chia theo thùng gần như không lãng phí chỗ trên xe.
- Thể tích thùng lấy trung bình theo DO (CBM/Qty). Muốn chính xác hơn thì dùng từng dòng hàng (sheet `SAP`).

### Ảnh hưởng tới các thành phần (đã code 07/12/2026)

| Thành phần | Thay đổi |
|---|---|
| `alns/vrp/real_instances.py` | `Library.split_cartons(data, min_part_m3)`: chia phần D20; `service_times` = 2 phút/m³, `service_fixed` = 15 phút |
| `alns/vrp/routing.py` | `service_eff`: 15 phút cố định ở đầu mỗi lần ghé; `count_splits` đếm theo `customer_key`; F / F1; giờ xuất phát D4 |
| `alns/vrp/fastinsert.py` | Kiểm tra chèn theo `service_eff`; không chèn khách khác vào giữa hai phần liền kề; chi phí chèn D21 |
| Destroy | Xóa theo node (phần); `related_removal` hay xóa các phần cùng khách cùng lúc (khoảng cách 0) |
| GAT (schema graph) | Node = phần; từ v1.19 schema `routing_graph_v2_sparse` (graph thưa, cạnh cùng khách / cùng site, đặc trưng tách / OT / khoảng tới cap), phải thu và pretrain lại |
| DSAC | Hoạt động ở giai đoạn 2; reward theo F (có SPLIT) |

**Ghi chú cho báo cáo (D20).** Chia thành các phần theo lũy thừa 2 cho phép xếp một lượng bất kỳ của khách (sai số ≤ 0,5 m³) bằng một tập con các phần, chỉ với k + 1 node mỗi khách (chia đều thành phần 0,5 m³ thì cần d/0,5 node). Cái giá là số node tăng: ngày 25/09 từ 64 lên 228, ngày 23/09 từ 493 lên 637. Đây là cách hiện thực của tác giả, không có trong Ropke & Pisinger (2006).

---

## 5. Còn mở

| Mục | Ghi chú |
|---|---|
| ~~Tuyến ~20 giờ ở ngày T2/T4~~ | Đã giải quyết bằng D23 (hard cap 720 phút), mục 3.8 |
| Ngân sách Φ / τ | Contract giữ như bài gốc (Φ = 25.000, τ = 2.000, ngưỡng 5). Thực tế giai đoạn 1 chạm cận dưới sau vài vòng trên cả 8 ngày (mục 3.7), nên Φ hầu như không dùng hết |
| ~~Thể tích thùng~~ | Không cần cho D20 (chia theo m³) |
| ~~Trần số lần ghé bị xóa~~ | Đã chốt D19 |
| `R_max` (số lần thử repair) | Lộ trình đề xuất 3; contract hiện để 1 |
| ~~Ngữ nghĩa `count`~~ | Đã code theo bảng 2.3 |
| FRESH/DRY | Đang gộp chung (theo data-scope) |
| LIFO, nhiều chuyến/xe, đội xe không đồng nhất, kẹt xe | Ngoài phạm vi |

---

## 6. Trạng thái code so với thông số đã chốt (đợt sửa gộp GĐ2–GĐ5 + GĐ3b, 07/12/2026)

| Thông số | Đã chốt | Code | File |
|---|---|---|---|
| Portfolio | 6 × 3 × 5 = 90 | **Đã áp** (`degrees: [0.1 … 0.5]`) | `config/alns_contract.yaml`, `destroyopt.py` |
| Degree | count = min(⌈ρn⌉, 100) (D19) | **Đã áp**; destroy xóa đúng `count` | `actions.py`, `destroyopt.py` |
| Repair thất bại | Khi vượt N\* ở giai đoạn 2 | **Đã áp** qua `state.max_routes` | `repairopt.py`, `actions.py` |
| Số xe | Không giới hạn; giai đoạn 2 khóa N\* | **Đã áp** | `twostage.py` |
| Sức chứa | 16 m³ | **Đã áp** (dữ liệu thật) | `real_instances.py` |
| Giờ xuất phát | Tới khách đầu đúng giờ mở (D4) | **Đã áp** | `routing.py`, `fastinsert.py` |
| Overtime | Sau 480 phút kể từ xuất phát, 0,5 | **Đã áp** (`overtime_after: 480`) | `routing.py` |
| Hard cap thời lượng | 720 phút (D23) | **Đã áp** (`data.max_route_duration: 720`): repair, Clarke–Wright, validate | `fastinsert.py`, `repairopt.py`, `routing.py`, `instances.py` |
| Thời gian phục vụ | 15 + 2/m³ mỗi lần ghé | **Đã áp** (`service_eff`) | `routing.py`, `fastinsert.py`, `repairopt.py` |
| Thời gian chạy | km / (30 hoặc 50 km/h) | **Đã áp** (dữ liệu thật) | `real_instances.py` |
| Chia khách | (a) dựng dữ liệu; (b) D20 | **Đã áp** (`split_min_part_m3: 0.5`) | `real_instances.py` |
| Hai giai đoạn | Request bank, bỏ route ít m³ nhất, γ | **Đã áp**; baseline roulette + cache giai đoạn 1 cho DSAC/GAT | `twostage.py`, `sacd/env.py`, `GAT/collect.py` |
| `c_s`, `γ` | 20, 2000; F1 không có c_s | **Đã áp** (objective `v17_s20_d1_ot0.5_g2000`) | `routing.py` |
| Dữ liệu mặc định | Thật | **Đã áp**: pool tự sinh 300 train + 40 val, 8 ngày thật ở test | `instances.py` |
| Thu dữ liệu GAT, pretrain, train DSAC lại | — | **Chưa** (GĐ7) | |

Kiểm tra đã chạy: `tests/check_fastinsert.py` (109.459 phép chèn, 0 sai lệch), `tests/check_twostage.py` (kiểm tra độc lập giao đủ hàng theo khách, sức chứa, time window, km/SPLIT/overtime; 8/8 ngày đạt), chạy thử ngắn `train.py` cả hai chế độ và `GAT.collect` + `GAT.pretrain`.

---

## 7. Lịch sử thay đổi

| Ngày | Thay đổi |
|---|---|
| 05/12/2026 | v1.0: chốt D1–D7, công thức objective, ràng buộc cứng, đơn vị thời gian |
| 05/12/2026 | v1.1: D8 tối đa 90 xe; D9 sức chứa 16 m³ kết cấu / 15 m³ giới hạn |
| 05/12/2026 | v1.2: D10 "xe chính / xe gom" (hậu xử lý); câu hỏi X1–X6 |
| 05/12/2026 | v1.3: hủy xe chính/xe gom; D10 tách đơn theo thùng; D11 thứ tự ưu tiên; thêm `SPLIT` vào F |
| 06/12/2026 | v1.4: D12 giảm số xe hai giai đoạn theo Ropke & Pisinger (2006), bỏ `c_v`; D13 tốc độ 30/50 km/h; mục 8 liệt kê mâu thuẫn với data-scope |
| 06/12/2026 | v1.5: **giải quyết mâu thuẫn**: data-scope là chuẩn cho dữ liệu, alns.md cho thuật toán. D4 không còn giờ chung 06:00 (xe tới khách đầu đúng giờ mở); D5 bỏ hard cap 720; D8 không giới hạn xe; D9 sức chứa 16 m³; D10 tách thành (a) chia bắt buộc ở bước dựng dữ liệu và (b) chia theo thùng tùy chọn trong ALNS giai đoạn 1; thêm D14 (node = ngày × khách), D15 (phục vụ 15 + 2 phút/m³); D12 chốt bỏ route ít m³ nhất và DSAC ở giai đoạn 2; thêm mục 0 "Đọc nhanh" |
| 06/12/2026 | v1.6: **chốt `c_s = 20`, `γ = 2000`** (D17) từ hiệu chỉnh trên 3 ngày thật; D16 phạt tách chỉ ở giai đoạn 2; thêm mục 3.6 (phương pháp, số liệu, đánh đổi cho báo cáo) |
| 06/12/2026 | v1.7: D18 chốt time window theo loại khách làm giả định mô hình; D19 trần 100 lần ghé bị xóa áp cho mọi degree, kèm hệ quả: ngày > 200 node còn ít hơn 5 mức khác nhau |
| 07/12/2026 | v1.8: **code xong đợt sửa gộp** (mục 6). Thêm D20 (chia phần lũy thừa 2 cho D10b), D21 (chi phí chèn của repair), D22 (giai đoạn 2 được tách nếu lợi hơn c_s); mục 2.3 theo code; mục 3.7 kết quả baseline trên 8 ngày thật; mục 5 thêm vấn đề tuyến ~20 giờ ngày T2/T4 |
| 10/12/2026 | v1.25: thêm `SAC-ALNS/sen_anl/` (độ nhạy c_ot): chạy baseline với `objective.overtime` khác contract (id đổi theo, cache giai đoạn 1 riêng), bảng so sánh từng thành phần. `twostage.main` tách thành `load_real_days` + `run_days` (hành vi không đổi) |
| 10/12/2026 | v1.24: `twostage.lns` thêm tham số tùy chọn `best` (chạy tiếp quỹ đạo; mặc định như cũ). `GAT/collect.py` lưu ảnh chụp quỹ đạo trong mỗi phần, thêm độ sâu lớn hơn thì chạy tiếp thay vì thu lại từ vòng 0 (kết quả giống hệt) |
| 09/12/2026 | v1.23: `GAT/collect.py` thêm mẫu phân tầng theo kịch bản (`collect.per_scenario`, chỉ train), lưu từng instance + chạy tiếp theo chữ ký cấu hình (`<output>_parts/`); `GAT/pretrain.py` thêm `--data`, `--checkpoint_dir`, `--epochs`. Pilot GAT: 30 train mỗi kịch bản + 40 val, độ sâu 0–5.000 (`docs/changes_2026-12-08.md` mục 10) |
| 09/12/2026 | v1.22: mục **3.9 baseline roulette chính thức** (8 ngày × 5 seed, 40/40 hợp lệ): bảng F / km / tách / OT / hội tụ / toán tử / cấu trúc tuyến; đánh giá ALNS đủ ổn làm mốc, chuyển sang GAT |
| 08/12/2026 | v1.21: **thu dữ liệu GAT trên quỹ đạo roulette** (`docs/gat_suggest.md` mục 9, 12): `GAT/collect.py` chạy giai đoạn 2 baseline qua `twostage.lns` (Roulette, SA D27, làm nguội 25.000 vòng, tắt `no_improve`), lấy 4 incumbent ở mỗi độ sâu `collect.depths` = [0, 100, 1.000, 5.000, 15.000], probe bằng RNG riêng (quỹ đạo giống hệt khi không thu); mặc định chỉ split train/val (`collect.splits`), chạy song song `--workers`. Bỏ `collect.steps_per_instance`. Record có thêm `step`, `depth` |
| 08/12/2026 | v1.20: sửa số liệu D30 theo pool mới (D31): degree 0,5 trùng 0,4 trên 42% instance train (pool cũ 52%); bảng pool ở `docs/improve.md` mục 1.3 đo lại. Kiểm tra cache giai đoạn 1 (`data/stage1_cache.pkl`, 348 instance): khóa khớp contract, mọi nghiệm qua `verify.py`, chạy lại 4 instance cho kết quả giống hệt |
| 08/12/2026 | v1.19: **GAT schema v2 + nối DSAC** (`docs/gat_suggest.md` mục 1–3, 5, 6, 8): graph thưa (k-NN 16 theo km + depot + cùng khách + cùng site + cung route), encoder GATv2 thưa O(ΣE); thêm 5 node feature (`customer_splits`, `route_overtime`, `duration_slack`, `is_part`, `site_shared`) và 3 edge feature (`same_customer`, `same_site`, `same_route`); dataset theo state, batch theo tổng số node, không cache graph, normalizer cộng dồn; nhãn delta tương đối `delta / F(S_t)`; checkpoint lưu và so `contract_id`, lưu `z_normalizer.json` (z chuẩn hóa theo state train); `FrozenGraphEncoder` cache z theo incumbent. Không đổi routing contract; checkpoint GAT cũ (`gat_v1`) bị từ chối |
| 08/12/2026 | v1.18: **D31 tách ngày cho bộ sinh pool** (`data.pool_fit_days`, `Library(fit_days)`, kịch bản tính lại từ ngày fit, `load_pool` từ chối pool sai `fit_days`, khóa cache giai đoạn 1 và `contract_id` có `fit_days`, cột `held_out`); tạo `docs/data-scope-decisions.md` (phụ lục D28, D31, chờ gộp bản gốc từ Project) |
| 08/12/2026 | v1.17: **D30 bỏ degree 0.50** → 72 action (`actions.degrees: [0.10, 0.20, 0.30, 0.40]`); bằng chứng `docs/improve.md` mục 1. `registry_id` đổi: cache giai đoạn 1, dữ liệu GAT, checkpoint DSAC cũ bị bỏ qua / từ chối; kết quả baseline phải chạy lại; φ DSAC 31 → 30 chiều |
| 08/12/2026 | v1.16: `GAT/collect.py` dùng SA theo D27 (T0 Ropke từ giai đoạn 1, làm nguội auto theo số vòng); bỏ `collect.sa_start_ratio`, `collect.sa_cooling` trong `GAT/config.yaml` |
| 08/12/2026 | v1.15: sửa các vấn đề mức vừa/nhỏ: **D29** `related_removal` theo Shaw/Ropke; Clarke–Wright saving theo km và không khóa khách sau lần ghép đầu; ghi chú T0 giai đoạn 2 (mục 3.5); cột `sec` không cộng giai đoạn 1 từ cache, thêm `stage1_cached`; `verify.py` kiểm N\*; `plot_results.py` viết lại (mục 9.5); xóa thật code legacy `alns/ALNS.py`, `accept/`, `select/`, `stop/`, `vrp/runner.py` (v1.12 ghi đã xóa nhưng file còn); `environment.yml` thêm pandas |
| 08/12/2026 | v1.14: **D28 gộp lần ghé theo `point_id`** (`data.site_key`): `routing.site_groups` / `sites_contiguous`; `service_eff`, `fastinsert` (chỉ chèn sát khối cùng site, không cắt khối), Clarke–Wright, `validate_complete`, `verify.py`, `outputs.py` dùng site; khóa cache giai đoạn 1 và `contract_id` có `site_key`. Sửa luôn lỗi một xe ghé lại cùng khách không liền kề (trước đây chỉ chặn chèn vào giữa hai phần liền kề). Bảng 3.7/3.8 là bản TRƯỚC D28: chạy lại; GAT/DSAC không đổi code nhưng phải thu dữ liệu và train lại |
| 07/12/2026 | v1.9: **D23 hard cap thời lượng tuyến 720 phút** (thay D5), `data.max_route_duration: 720`; mục 3.8 so sánh số xe có / không có cap |
| 07/12/2026 | v1.13: **mục 9.8** + code nhóm 1–2: D27 DSAC đánh giá trong cùng vòng lặp `lns` (`sacd/selector.py`, `sacd/evaluate.py`), env train dùng cùng SA; đầu ra mỗi đợt một thư mục (config, environment, cột `valid`, F0, git); `alns/vrp/verify.py`; `plot_results.py` gộp nhiều đợt; tạo `docs/Todolistreport.md` (nhóm 3–4) |
| 07/12/2026 | v1.12: dọn code legacy (`alns/ALNS.py`, `accept/`, `select/`, `stop/`, `alns4ppo.py`, `vrp/runner.py`, shim trong `GAT/`, `shared_sacd.py`, phần cũ trong `solution.py` và `initial.py`); thêm **mục 9.4b** lưu công thức roulette cũ (A, B) và bản đang dùng (C) để viết lại khi cần |
| 07/12/2026 | v1.11: **code xong mục 9.5–9.6**: đầu ra 4 loại file + `plot_results.py`; D24 làm nguội tự chỉnh; D25 dừng sớm (giai đoạn 1 `min_bank: 0`, giai đoạn 2 `no_improve: 5000`); D26 giai đoạn 1 chạy một lần mỗi ngày (seed 0) và dùng chung |
| 07/12/2026 | v1.10: thêm **mục 9 ghi chú thiết kế hệ thống**: luồng tổng thể, lý do các lựa chọn thiết kế, bẫy đã biết, đối chiếu code ALNS cũ (lỗi `autofit`), **đặc tả đầu ra** (tổng hợp, JSON từng lần chạy, bảng tuyến theo ngày, bảng lần ghé, cache giai đoạn 1) và thứ tự việc trước khi chạy chính thức |

---

## 8. Đối chiếu với `claude/data-scope-decisions.md` — ĐÃ GIẢI QUYẾT (06/12/2026)

| Chủ đề | `alns.md` cũ (05/12) | `data-scope-decisions.md` | Chốt v1.5 |
|---|---|---|---|
| Sức chứa xe | 15 m³ | 16 m³ | **16 m³** (D9) |
| Số xe tối đa | 90 | Không giới hạn | **Không giới hạn**; giai đoạn 2 khóa ở N\* (D8) |
| Thời lượng tuyến | Hard cap 720 phút | Không giới hạn | v1.5: không giới hạn (D5). **v1.9: hard cap 720 phút (D23)**; overtime sau 480 phút vẫn là chi phí mềm (D6) |
| Giờ xuất phát | 06:00 cho mọi xe | Theo time window (bán lẻ đêm, NPP ngày) | **Mỗi xe tới khách đầu đúng giờ mở** (D4) |
| Thời gian phục vụ | 20 phút | 15 phút + 2 phút/m³ | **15 + 2/m³ mỗi lần ghé** (D15) |
| Tách đơn | Trong ALNS theo thùng | Tiền xử lý First-Fit Decreasing | **Cả hai**: bắt buộc ở bước dữ liệu, tùy chọn theo thùng trong ALNS (D10) |
| Đơn vị node | Đơn | (ngày, customer_key) | **(ngày, customer_key)** (D14) |
| Khung | Đã xem như tuyến/cut-off | Bỏ qua | **Bỏ qua** |
| Hàm mục tiêu | D12 | Chưa chốt | **D12** (mục 3) |
| Thời gian chạy | 30/50 km/h | 30/50 km/h theo loại khách | **Khớp** (D13) |

---

## 9. Ghi chú thiết kế hệ thống (07/12/2026) — cho báo cáo và cho người code tiếp

Mục này gom mọi lưu ý về thiết kế toàn hệ thống ALNS – GAT – DSAC, kèm lý do. Mục 9.1–9.4 mô tả cái **đã có**. Mục 9.5–9.7 là **đề xuất chưa code**: phải làm trước khi chạy bộ kết quả chính thức.

### 9.1. Luồng tổng thể

```
Dữ liệu thật HCM (Library + 8 ngày)            alns/vrp/real_instances.py
   │  prepare(): chia phần D20, gắn cap D23    alns/vrp/instances.py
   ▼
Instance (node = phần của khách, đơn vị km / phút / m³)
   │
   ▼
Giai đoạn 1: giảm xe (roulette, request bank, γ)   alns/vrp/twostage.reduce_vehicles
   │  nghiệm N* xe  ──► cache stage1 (dùng chung)   twostage.build_stage1_cache / stage1_start
   ▼
Giai đoạn 2: tối ưu F, số xe khóa ở N*
   ├─ baseline: roulette + SA            twostage.optimize
   ├─ DSAC standalone: chọn 1/72 action  sacd/env.py + sacd/agent
   └─ DSAC + Frozen GAT                  GAT/ (pretrain từ GAT/collect.py)
   ▼
Đầu ra: CSV tổng hợp (đã có) + JSON từng lần chạy + bảng tuyến (mục 9.5, chưa code)
```

Mọi phương pháp dùng chung một **routing contract** (`config/alns_contract.yaml`): cùng dữ liệu, cùng 72 action (D30), cùng hàm mục tiêu, cùng giai đoạn 1. Đổi contract thì dữ liệu GAT và checkpoint DSAC cũ bị loader từ chối (kiểm tra `registry_id`, `objective.id`; checkpoint GAT so cả `contract_id` từ v1.19).

### 9.2. Các lựa chọn thiết kế chính và lý do

| Lựa chọn | Lý do | Hệ quả cần nhớ |
|---|---|---|
| **Hai giai đoạn Ropke** (D12) thay cho phạt cố định mỗi xe | Thứ tự ưu tiên ít xe → ít tách → km/OT là thứ tự từ điển (D11); một trọng số c_v không bảo đảm được thứ tự này | DSAC chỉ học ở giai đoạn 2 (số xe đã khóa); phần "giảm xe" không phải đóng góp của DSAC |
| **Giai đoạn 1 dùng chung, lưu cache** | So sánh công bằng: baseline và DSAC bắt đầu giai đoạn 2 từ cùng nghiệm, cùng N* | Phải dùng **cùng file cache** cho mọi phương pháp trên 8 ngày test (mục 9.5c) |
| **c_s không có trong F1** (D16) | Nếu phạt tách ở giai đoạn 1, thuật toán chịu thêm xe để khỏi tách (mục 3.6) | Repair vẫn dùng c_s để chọn vị trí (D21): chỉ tách khi không còn cách |
| **Chia sẵn phần lũy thừa 2** (D20) | Cho ALNS tách hàng mà không phải đổi cấu trúc route sang (node, số thùng); k + 1 phần đủ biểu diễn mọi lượng (sai số ≤ 0,5 m³) | Số node tăng nhiều (25/09: 64 → 228); GAT và DSAC làm việc trên "phần" chứ không trên khách |
| **15 phút cố định ở đầu mỗi lần ghé** (`service_eff`) | Các phần liền kề của một khách trên một xe là một lần ghé thật | `fastinsert` bỏ qua trường hợp phần sau bớt 15 phút → bi quan (an toàn): có thể bỏ lỡ vài vị trí chèn hợp lệ, nhưng không bao giờ nhận vị trí sai |
| **Chi phí chèn = Δkm + c_ot·ΔOT + c_s·ΔSPLIT** (D21) | Chỉ dùng Δkm thì repair trộn khách ngày và đêm, overtime tăng gấp đôi (đo 07/12) | ΔOT tính theo thời gian chờ hấp thụ trễ, xấp xỉ bi quan |
| **Hard cap 720 phút** (D23) | Không có cap thì T2/T4 có tuyến ~23 giờ (xe chờ 12 giờ giữa ca ngày và ca đêm) | Cận dưới theo m³ không còn chặt ở T2/T4 (21/09: lb 15, thực tế 26) |
| **count = min(⌈ρn⌉, 100)** (D19) | Không có trần thì một vòng ở ngày ~600 node mất tới hàng chục giây | Ngày > 200 node có ít hơn 5 mức degree khác nhau (mục 2.2) |
| **Seed cố định cho mọi ngẫu nhiên** | Chạy lại ra đúng kết quả cũ; bỏ `random` toàn cục (GĐ2) | `--seeds N` chạy seed 0 … N − 1; giai đoạn 1 trong cache dùng seed 0 |

### 9.3. Lưu ý và bẫy đã biết

1. **SA nóng khi chạy ngắn** (đã xử lý bằng D24 từ v1.11; ghi lại để giải thích kết quả các lần chạy trước). T0 theo Ropke (5% tệ hơn, xác suất 0,5), hệ số làm nguội cố định 0,99975 chỉ hợp với 25.000 vòng. Chạy `--iters 2000` thì cuối lần chạy nhiệt độ còn ~60% T0 → gần như đi ngẫu nhiên. **Không so sánh kết quả chạy ngắn với chạy dài**; muốn chạy ngắn thì cần làm nguội tự chỉnh (mục 9.6).
2. **Giai đoạn 1 đốt hết Φ khi kẹt** (đã xử lý bằng D25 từ v1.11). Quy tắc dừng sớm của Ropke chỉ kích hoạt khi bank ≥ 5. Khi kẹt với 1–4 khách, giai đoạn 1 chạy đủ 25.000 vòng (17/09 trên máy người dùng: 1.369 giây, kẹt ở 17 xe).
3. **Thời gian chạy trên máy người dùng**: một lần chạy đầy đủ ngày 17/09 mất ~48 phút (máy cloud: ~10–20 phút). 8 ngày × 5 seed có thể > 30 giờ. Dùng `--days` chia nhóm, chạy song song nhiều Terminal, file `--out` riêng.
4. **Kết quả chạy ngắn trong mục 3.7–3.8** dùng 300–10.000 vòng giai đoạn 2 và một số ô Φ = 3.000: chỉ để định hướng, **không đưa vào bảng kết quả chính**.
5. **Destroy có thể làm route vượt time window** khi xóa đúng phần đầu của một lần ghé (phần sau phải tính lại 15 phút). Repair không chèn được vào route đó và nghiệm bị loại ở `validate_complete`; tốn vòng nhưng không sai.
6. **SPLIT gồm cả tách bắt buộc** (khách > 16 m³). Khi báo cáo nên tách: SPLIT tối thiểu (bảng mục 3.7) và SPLIT tùy chọn = SPLIT − tối thiểu.
7. **Rò rỉ nhẹ dữ liệu test**: bộ sinh pool lấy phân phối nhu cầu từ chính 8 ngày test (`SAC-ALNS/report.md` mục 4). Ghi trong phần giới hạn.
8. **Code legacy không dùng cho contract**: `CvrptwState.objective()` / `is_feasible()`, `CvrpState`, `nearest_neighbor(_tw)`, `alns/vrp/runner.py`, `alns/alns4ppo.py`. Khung `alns/ALNS.py`, `accept/`, `select/`, `stop/` được nạp (vì `alns/__init__.py` import) nhưng không được gọi.
9. **Dữ liệu GAT và checkpoint DSAC phải làm lại** sau mỗi lần đổi contract (D20–D23 đã đổi node, objective, ràng buộc).

### 9.4. Đối chiếu với code ALNS cũ (thư viện `alns` gốc, đọc 07/12/2026)

| Phần cũ | Đánh giá | Dùng lại? |
|---|---|---|
| `Statistics.py`, `Result.py` | Ghi F của **mọi vòng**, thời gian từng vòng, và số lần dùng mỗi operator chia theo 4 kết quả (best mới / tốt hơn current / được nhận / bị loại); có sẵn `plot_objectives`, `plot_operator_counts` | **Lấy ý tưởng** cho đặc tả đầu ra mục 9.5 |
| `accept/SimulatedAnnealing.autofit` | Cùng công thức T0 của Ropke, và tính hệ số làm nguội từ số vòng để nhiệt độ nguội hết đúng lúc kết thúc | **Lấy ý tưởng**, nhưng **có lỗi**: `step = min(0.99, step)` ép hệ số ≤ 0,99 → với 25.000 vòng nhiệt độ về ~0 sau ~600 vòng, phần còn lại thành tìm kiếm tham lam. Nếu PPO-ALNS cũ dùng hàm này thì kết quả PPO mang lỗi đó — lưu ý khi so sánh |
| `stop/NoImprovement`, `stop/MaxRuntime` | Dừng khi k vòng không cải thiện; dừng theo giây | **Lấy ý tưởng**: giải quyết mục 9.3.2–9.3.3, và cho phép so sánh baseline / DSAC **cùng thời gian chạy** |
| `select/RouletteWheel`, `SegmentedRouletteWheel` | Hai biến thể roulette; khác cách của Ropke ở công thức cập nhật (mục 9.4b) | Không: `twostage.Roulette` làm đúng Ropke; `op_coupling` không cần vì DSAC có mask. Đã xóa khi dọn code 07/12/2026; công thức lưu ở mục 9.4b để viết lại khi cần |
| `accept/RecordToRecordTravel` | Tiêu chí nhận nghiệm khác SA; Santini và cộng sự (2018) thấy có thể tốt hơn SA | Chỉ để làm thí nghiệm phụ (ablation) |
| `alns4ppo.py`, `ALNS.iterate_with_ppo`, `vrp/runner.py` | Giao diện RL từng bước và runner cũ dùng objective cũ | Không: đã thay bằng `sacd/env.py` + `OperatorBridge.try_action` và `twostage.py` |

### 9.4b. Roulette wheel: bản cũ và bản đang dùng (lưu để viết lại khi cần)

Ngày 07/12/2026 thư mục `alns/select/` (cùng `accept/`, `stop/`, `ALNS.py`, …) bị xóa vì không còn dùng. Mục này ghi đủ công thức và tham số để viết lại bất kỳ biến thể nào, ví dụ khi cần làm thí nghiệm phụ hoặc giải thích trong báo cáo vì sao chọn cách của Ropke. Bản gốc có trong lịch sử git (`git log -- SAC-ALNS/alns/select`).

**Ký hiệu.** w_i: trọng số operator i (destroy và repair có bộ trọng số riêng, khởi tạo bằng 1). Mỗi vòng chọn destroy d với xác suất w_d / Σw, repair r với xác suất w_r / Σw. Sau mỗi vòng, kết quả của nghiệm ứng viên được xếp vào một trong các mức: (1) best mới, (2) tốt hơn current, (3) được SA nhận, (4) bị loại.

| | (A) `RouletteWheel` cũ | (B) `SegmentedRouletteWheel` cũ | (C) `twostage.Roulette` — **đang dùng** (Ropke & Pisinger 2006, mục 3.4) |
|---|---|---|---|
| Điểm theo mức | 4 số s_1..s_4 (tham số `roulette_wheel_scores` của bản PPO) | như (A) | σ1 = 33 (best mới), σ2 = 9 (tốt hơn current), σ3 = 13 (SA nhận nghiệm **tệ hơn**); bị loại hoặc nhận nghiệm bằng = 0 |
| Khi nào cập nhật | **Sau mỗi vòng**, chỉ operator vừa dùng | Sau mỗi **đoạn** `seg_length` vòng | Sau mỗi **đoạn 100 vòng** |
| Công thức | w_d ← θ·w_d + (1 − θ)·s_j (θ = `decay`) | w ← θ·w + (1 − θ)·(**tổng** điểm trong đoạn) | w_i ← (1 − r)·w_i + r·(π_i / u_i), π_i = tổng điểm, u_i = số lần dùng trong đoạn, r = 0,1; operator không được dùng giữ nguyên w |
| Chặn dưới | không | không | w ≥ 0,001 (để operator không bao giờ bị loại hẳn) |
| Ghép cặp | `op_coupling[d, r]`: ma trận cho phép cặp destroy–repair | như (A) | không (18 cặp đều hợp lệ) |
| Degree | không có | không có | chọn **đều ngẫu nhiên** trong 5 mức (không học) |

**Vì sao dùng (C).** (A) phản ứng theo từng vòng nên trọng số dao động mạnh. (B) cộng **tổng** điểm, nên operator được chọn nhiều càng được cộng nhiều: chọn nhiều → điểm cao → chọn nhiều hơn, dù hiệu quả trung bình không cao. (C) chia cho số lần dùng, nên đo **hiệu quả trung bình mỗi lần dùng**, đúng bài gốc mà luận văn trích dẫn.

**Viết lại (A) hoặc (B)** trong `twostage.py`: giữ giao diện `pick(rng) -> (d, r, k)` và `update(d, r, outcome)` của lớp `Roulette`; `outcome` hiện là 0 / 1 / 2 / None, nên cần thêm mức "bị loại" (hiện `lns` chỉ truyền None). Thống kê đầy đủ 6 mức (dùng / best / better / accepted / rejected / failed) đã có trong `OpStats`, không phụ thuộc lớp roulette.

**Tham số trong contract** (`config/alns_contract.yaml`):
```yaml
search:
  roulette:
    scores: [33, 9, 13]   # σ1, σ2, σ3
    reaction: 0.1         # r
    segment: 100          # số vòng mỗi đoạn
```

### 9.5. Đặc tả đầu ra (outcome) — **ĐÃ CODE 07/12/2026** (`alns/vrp/outputs.py`, `plot_results.py`)

> Tên file thực tế (từ v1.13): **mỗi đợt chạy một thư mục** `results/<ngày-giờ>_<tên>/` (không ghi đè) gồm `summary.csv` (a), `routes.csv` và `stops.csv` (c), `runs/<instance>_<method>_seed<k>.json` (b), `config.yaml` (bản sao đầy đủ contract), `environment.json` (git commit, có file chưa commit không, Python / numpy, máy, lệnh chạy); cache giai đoạn 1 ở `data/stage1_cache.pkl` (d). `summary.csv` có thêm `F_stage1`, `overtime_stage1`, `improvement_pct`, `valid`, `valid_msg` (kiểm tra độc lập `alns/vrp/verify.py` sau mỗi lần chạy), `git_commit`, `git_dirty`. Các cột đúng như bảng dưới; trong JSON, `stage1` / `stage2` đều có `operators` (giai đoạn 1 chỉ có khi giai đoạn 1 chạy trong lần đó, không lấy từ cache), `stage2.roulette_weights` là trọng số roulette cuối. `python plot_results.py --run_dir <thư mục 1> [<thư mục 2> ...]` vẽ 6 loại chart (gộp nhiều phương pháp để so sánh, chỉ lấy dòng `valid`).

Mục tiêu: một lần chạy cho đủ dữ liệu để (i) vẽ mọi chart báo cáo, (ii) DSAC/GAT dùng lại đúng giai đoạn 1, (iii) không phải chạy lại khi cần thêm chart. Ba loại file, cùng khóa `(instance, method, seed)`. `method` ∈ {`roulette`, `dsac_standalone`, `dsac_gat`} để baseline và DSAC chung một định dạng.

**(a) Bảng tổng hợp — `results/summary_<tên>.csv`** (đã có, giữ nguyên, thêm vài cột). Mỗi dòng một lần chạy:

| Cột | Ý nghĩa |
|---|---|
| `instance`, `method`, `seed`, `n` | khóa; số node sau D20 |
| `N0`, `N_star`, `lb` | số xe ban đầu (Clarke–Wright), sau giai đoạn 1, cận dưới m³ |
| `iters_stage1`, `sec_stage1`, `stop_reason_stage1` | ngân sách đã dùng và lý do dừng (`lb`, `tau`, `phi`, `no_improve`, `time`) |
| `splits_min`, `splits`, `splits_opt` | tách bắt buộc, tổng, tùy chọn = tổng − bắt buộc |
| `km`, `overtime`, `F` | kết quả cuối |
| `n_routes_over_480`, `max_duration` | số tuyến có overtime, tuyến dài nhất (phút) |
| `stage1_cached`, `sec`, `contract_id` | giai đoạn 1 lấy từ cache (D26) hay chạy trong lần này; `sec` = thời gian của CHÍNH lần chạy này (giai đoạn 1 từ cache thì không cộng `sec_stage1`, từ 08/12/2026); `registry_id` + `objective.id` + cap + chia phần + `site_key` để biết chạy với contract nào |

**(b) Chi tiết một lần chạy — `results/runs/<instance>_<method>_seed<k>.json`**

| Trường | Nội dung | Dùng cho chart |
|---|---|---|
| `meta` | instance, method, seed, contract_id, ngày giờ chạy, máy | truy vết |
| `stage1.trace` | mỗi lần thử bỏ xe: số xe đang thử, số vòng, bank nhỏ nhất, thành công / thất bại, thời gian | số xe giảm dần theo vòng / theo giây |
| `stage2.trace` | cứ 100 vòng: vòng, F_current, F_best, nhiệt độ, thời gian, tỷ lệ thất bại của action | **đường hội tụ** (baseline vs DSAC trên cùng trục) |
| `stage2.final_parts` | splits, km, overtime, F | kiểm tra lại bảng (a) |
| `operators.destroy[name]`, `operators.repair[name]`, `operators.degree[ρ]` | số lần dùng, chia 4 kết quả (best / better / accepted / rejected) + số lần thất bại; trọng số roulette cuối (baseline) | **tần suất operator**, so sánh roulette vs chính sách DSAC |
| `routes` | danh sách tuyến cuối, mỗi tuyến là danh sách node | tái tạo nghiệm, bản đồ |

**(c) Bảng tuyến theo ngày — `results/routes_<tên>.csv`** (người dùng yêu cầu 07/12/2026). Mỗi dòng **một tuyến** của nghiệm cuối, gộp mọi ngày / seed / phương pháp vào một file để vẽ theo ngày bằng một lệnh lọc:

| Cột | Ý nghĩa |
|---|---|
| `instance`, `day`, `weekday`, `method`, `seed`, `route_id` | khóa |
| `type` | `npp` (chỉ khách ngày), `retail` (chỉ khách đêm), `mixed` |
| `n_stops`, `n_visits`, `n_customers` | số node (phần), số lần ghé thực (gộp phần liền kề), số khách |
| `load_m3`, `load_pct` | tải và % của 16 m³ |
| `km` | quãng đường tuyến |
| `departure`, `return`, `first_service`, `last_service` | giờ (phút từ 00:00 ngày giao; > 1440 là hôm sau) |
| `duration`, `overtime`, `wait`, `drive`, `service` | thời lượng = chờ + chạy + phục vụ (phút) |
| `split_customers` | số khách trên tuyến này có hàng ở xe khác |

Mỗi dòng **một lần ghé** (tùy chọn, file `results/stops_<tên>.csv`): `instance, method, seed, route_id, seq, node, customer_key, point_id, is_retail, qty_m3, arrival, start, waiting, tw_open, tw_close, lat, lng` — dùng cho **bản đồ tuyến** và **Gantt giờ giao**.

**(d) Cache giai đoạn 1 — `data/stage1_cache.pkl`**: nghiệm giai đoạn 1 của 8 ngày test (và của pool train/val khi train DSAC / thu GAT). DSAC và GAT trên 8 ngày test phải đọc **đúng file này**.

**Chart báo cáo ↔ nguồn dữ liệu**

| Chart | Nguồn |
|---|---|
| Bảng / cột: số xe, km, overtime, tách theo ngày (trung bình ± độ lệch seed) | (a) |
| Đường hội tụ F theo vòng và theo giây, baseline vs DSAC | (b) `stage2.trace` |
| Số xe giảm dần ở giai đoạn 1 | (b) `stage1.trace` |
| Tần suất và hiệu quả từng destroy / repair / degree | (b) `operators` |
| Phân bố tải (%), thời lượng tuyến, overtime theo ngày; so sánh T2/T4 với ngày thường | (c) |
| Bản đồ tuyến, Gantt giờ giao theo xe | (c) + `stops` |

**`plot_results.py` (cập nhật 08/12/2026)** gộp nhiều thư mục đợt chạy, tách mọi chart theo `method`: `1_tong_hop` (số xe, tách thêm, km, overtime, F, % cải thiện), `2_hoi_tu_<ngày>` (F_best trung bình ± độ lệch theo vòng và theo giây), `3_operator` (mỗi phương pháp một hàng, % kết quả và % số lần chọn), `4_tuyen` (tải, thời lượng, mốc 480/720), `5_ban_do_<ngày>_<method>` (có nhà máy, cùng tỉ lệ km hai trục; `routes.csv` có `depot_lat`, `depot_lng`), `6_gantt_<ngày>_<method>` (NPP / bán lẻ / lẫn, mốc 480 phút), `7_giai_doan_1`, và bảng `tables/tong_hop.csv` (trung bình ± độ lệch) + `tables/wilcoxon.csv` (Wilcoxon có cặp theo (ngày, seed) giữa từng cặp phương pháp, cho F, N, tách, km, overtime). `verify.py` kiểm thêm số xe ≤ N\* và tính site độc lập với `routing.py`.
| Có / không có cap 720 phút | (a) + (c), hai contract_id khác nhau |

### 9.6. Thay đổi cho ALNS trước khi chạy chính thức — **ĐÃ CODE 07/12/2026** (D24, D25, D26)

| # | Thay đổi | Đổi kết quả? | Ghi chú báo cáo |
|---|---|---|---|
| 1 | Ghi đầu ra theo mục 9.5 | Không | — |
| 2 | Làm nguội tự chỉnh: hệ số = (T_end / T0)^(1 / số vòng), T_end là một tỷ lệ nhỏ của T0 (không dùng ngưỡng tuyệt đối và không ép ≤ 0,99 như code cũ) | Có | Ghi là khác bài gốc; với 25.000 vòng gần như trùng 0,99975 |
| 3 | Dừng sớm: giai đoạn 1 dừng khi k vòng liền bank không giảm (kể cả bank < 5); giai đoạn 2 dừng khi k vòng không cải thiện best; tùy chọn giới hạn giây | Có | Ghi rõ k; nếu so sánh theo thời gian thì baseline và DSAC cùng giới hạn giây |
| 4 | Sinh và lưu cache giai đoạn 1 cho 8 ngày test trước, rồi mọi phương pháp đọc lại | Không (chỉ tách bước) | Bảo đảm cùng N* |

### 9.8. Điều kiện để kết quả ALNS dùng làm mốc đối chiếu (07/12/2026)

| Nhóm | Nội dung | Trạng thái |
|---|---|---|
| 1. So sánh công bằng | DSAC chạy trong cùng `lns` của baseline, chỉ thay bộ chọn (D27): `python -m sacd.evaluate --mode standalone --checkpoint logs/.../model/best --seeds 5`; cùng cache giai đoạn 1 (D26); báo theo cùng số vòng **và** cùng thời gian (`stage2.time_limit_sec`) | **Đã code** |
| 2. Kết quả tự chứng minh | git commit + cờ file chưa commit, bản sao contract, thông tin máy, cột `valid` (kiểm tra độc lập), F0 / `improvement_pct`, thư mục riêng mỗi đợt | **Đã code** |
| 3. Thước đo so sánh | seed, Wilcoxon có cặp, gap % tới mốc tham chiếu, anytime, thứ tự ưu tiên, thống kê action DSAC | `docs/Todolistreport.md` mục A |
| 4. Mốc so sánh bên ngoài | CW / CW + local search, kế hoạch thực tế công ty, tập test sinh thêm, độ nhạy tham số | `docs/Todolistreport.md` mục B |

**Lưu ý khi đọc kết quả DSAC.** Khi train, mỗi episode dài `env.horizon` (100) vòng; khi đánh giá, số vòng theo `stage2.iterations` (tới 25.000). Các đặc trưng phi đã chuẩn hóa theo tiến độ (t / M, T / T0, không cải thiện / M) nên dùng được ở mọi độ dài, nhưng vẫn là giả định cần kiểm tra (Todolistreport mục B, dòng cuối).

### 9.7. Thứ tự đề xuất trước khi chạy bộ kết quả chính thức

1. Chốt c_d / c_ot (đang tạm 1 / 0,5) hoặc ghi là giả định.
2. ~~Code mục 9.6~~ — đã làm (D24–D26).
3. Chạy thử một ngày nhỏ (19/09), mở các file đầu ra và vẽ thử từng chart ở bảng 9.5 để xác nhận đủ dữ liệu.
4. Chạy baseline 8 ngày × 5 seed với ngân sách đầy đủ, chia nhóm ngày chạy song song.
5. GĐ7: thu dữ liệu GAT, pretrain, train DSAC; đánh giá trên 8 ngày test từ cùng cache giai đoạn 1, ghi cùng định dạng (method = `dsac_*`).
