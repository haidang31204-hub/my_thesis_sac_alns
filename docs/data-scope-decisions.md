# Quyết định phạm vi dữ liệu cho ALNS

> **Nguồn:** phần đầu chép nguyên văn từ Project (`claude/data-scope-decisions.md`, cập nhật lần cuối 06/12/2026) vào repo ngày 08/12/2026. Các quyết định dữ liệu thêm **sau** bản đó nằm ở mục "Bổ sung từ 08/12/2026" cuối file. Phần bản gốc giữ nguyên chữ, nên có chỗ đã cũ: ý "Vấn đề mới (chờ quyết định)" về tuyến ~20 giờ và dòng cuối mục "Còn mở" (giới hạn thời lượng tuyến) đã được giải quyết bằng D23 (hard cap 720 phút, `docs/alns.md` mục 3.8); các quyết định thuật toán mới nhất xem `docs/alns.md`.

> **Phân vai (chốt 06/12/2026):** tài liệu này là chuẩn cho **dữ liệu** (xe, sức chứa, time window, thời gian phục vụ, tốc độ, node, chia khách quá tải). `docs/alns.md` (v1.8) là chuẩn cho **thuật toán** (action, hàm mục tiêu, giảm số xe, chia theo thùng trong ALNS). Sửa một bên thì sửa bên kia.

## 06/12/2026
- Bỏ qua bài toán khung (KHUNG). Mục tiêu ALNS: giao hết đơn trong ngày, số xe không giới hạn, chỉ cần thứ tự giao.
- Phạm vi: chỉ TP.HCM cũ (22 quận/huyện trước sáp nhập). Bỏ Bình Dương và Bà Rịa–Vũng Tàu.
- Nhà phân phối và công ty vẫn là điểm giao.
- DO không có khung vẫn giữ nếu có đủ thông tin đơn hàng và điểm đến (toạ độ).
- Khung chỉ dùng làm bằng chứng vị trí: DO đi khung tỉnh mà toạ độ rơi vào HCM → coi là toạ độ sai, loại.
- Đơn vị dữ liệu: số DO (Delivery).
- DO xuất hiện ở nhiều ngày: giữ ngày có khung (ngày xuất xe), nếu không có khung thì giữ ngày cuối.

## Tra cứu theo Customer ID
- Node = (ngày, customer_key). Cùng ID thì lấy toạ độ của ID đó, không quan tâm toạ độ trùng với khách khác (2 ID chung toạ độ → 2 node, khoảng cách 0).
- customer_key = Customer ID nếu ID chỉ có 1 địa chỉ; = "<ID>-P<point_id>" nếu ID gom nhiều địa chỉ (vd 7124618 có 287 địa chỉ).
- Library/khach_hang_HCM.csv: 1.435 customer_key (1.422 từ Customer_Coordinates + 13 cặp ship-to/toạ độ ghép theo tên cửa hàng trong DO, cột nguon).

## Time window theo tuần (CHỐT làm giả định của mô hình 06/12/2026 23:51 — D18 trong docs/alns.md; sửa trong Library/time_window_config.json → "tuan")
- Library/time_window_tuan.csv: mỗi customer_key × 7 ngày (Thứ 2–CN), kể cả khách trùng toạ độ.
- NPP/Công ty: T2–T6 08:00–17:00 [480,1020]; T7 08:00–12:00 [480,720]; CN không nhận hàng.
- Bán lẻ (WinMart/WIN/VM+, BHX, Co.op, GO!/BigC, AEON, Lotte, Emart, MM Mega, Tops…): T2–CN 21:00–06:00 [1260,1800].
- Phút tính từ 00:00 của ngày giao; >1440 là sang hôm sau.
- Instance lấy tw theo thứ của ngày (17=T5, 18=T6, 19=T7, 21=T2, 22=T3, 23=T4, 24=T5, 25=T6).
- Thời gian phục vụ: 15 phút + 2 phút/m³.
- Báo cáo: ghi là giả định theo loại khách, chưa xác nhận với doanh nghiệp (phần giới hạn mô hình).

## Thời gian chạy & đội xe (chốt 06/12 22:14)
- Thời gian chạy = km / tốc độ × 60. Ban đêm 50 km/h, ban ngày 30 km/h. Tốc độ chọn theo khách được đến (bán lẻ đêm, NPP ngày); chặng về nhà máy theo khách vừa giao.
- Quãng đường: dist_osrm_km.npy nếu có; nếu dùng haversine thì nhân hệ số đường vòng 1,35. Không dùng time_osrm_min.
- Mỗi xe 1 chuyến; không đặt giới hạn thời gian tuyến (bỏ qua giả định xe chạy nhiều lần / ca làm việc).
- load_instance.travel_time_matrix(D, tw) tạo ma trận thời gian cho instance.
- Kiểm tra 06/12: 8/8 instance cắt ma trận OK, không NaN, tw khớp bảng tuần, 100% khách khả thi khi đi riêng 1 xe.

## Tham số instance
- Depot (nhà máy): 10.930086745120674, 106.72886032794369, point_id 0.
- Một loại xe 16 m³, số xe không giới hạn.
- Khách >16 m³ chia theo DO (giữ nguyên DO nếu ≤16 m³), DO >16 m³ chia theo dòng hàng; First-Fit Decreasing. phan_bo_hang_<ngày>.csv ghi phần → DO, Material, số lượng, m³.
- CSV dùng "; " ngăn cách danh sách và "P1/3" cho cột phan để Excel không phá dữ liệu.

## Pipeline (Transcational Data/Pipeline/, 06/12 22:35)
- build_instances.py: đọc mọi Daily Outbound Report (SAP + DATA, có cache) → bảng DO → ghép toạ độ (ship-to + tên cửa hàng; ghép toàn cục chỉ với tên đặc trưng, không ghép tên công ty chung chung, số nhà phải khớp) → lọc TP.HCM cũ (hcm_cu.geojson) → thư viện chỉ thêm → OSRM bổ sung → instance.
- Kiểm tra: chạy trên 8 ngày cho ra instance giống hệt bản hiện có (khách, demand, tw, point_id).
- Toạ độ mới: Master Data/can_toa_do_moi.csv (điền lat/lng ngay trong file, lần chạy sau tự chép sang toa_do_bo_sung.csv).
- Library/build_osrm_library.py viết lại: lưu dist_osrm_km.npy (NaN = chưa tính), chỉ gọi OSRM cho ô thiếu, tự nạp osrm_cache/ cũ.
- don_dep_file_cu.py: chuyển file cũ vào Data/_luu_tru_cu/ (nodes_*, dist_haversine_km_* theo ngày, build_osrm_matrix.py, ShipTo_*, Cua_hang_HCM_can_toa_do.csv, Kiem_tra_toa_do.csv, manual_review_ngoai_HCM…, Customer_Coordinates_backup.csv, osrm_cache/ khi đã có npy).
- Không còn sinh dist_haversine_km_<ngày>.csv; dùng load_instance.load() cắt từ thư viện.

## Thư viện (Transcational Data/Library/)
- diem_giao_HCM.csv (916 điểm), dist_haversine_km.npy, build_osrm_library.py (→ dist_osrm_km.npy), khach_hang_HCM.csv, time_window_tuan.csv, time_window_config.json.
- load_instance.py: load, lookup, get_tw, tw_matrix, travel_time, travel_time_matrix, sample.

## Quy mô (thứ / khách theo ID / sau chia / bán lẻ / NPP / m³ / xe tối thiểu)
17 T5: 27/34/5/29/241/16 · 18 T6: 30/33/6/27/210/14 · 19 T7: 22/22/6/16/116/8 · 21 T2: 443/445/423/22/229/15 · 22 T3: 25/28/6/22/212/14 · 23 T4: 482/493/457/36/377/24 · 24 T5: 36/40/12/28/247/16 · 25 T6: 53/64/29/35/414/26.

## Nạp dữ liệu thật vào SAC-ALNS (06/12 22:50)
- Trước đó SAC-ALNS không đọc Library: chỉ đọc *.pkl kiểu PPO-ALNS hoặc sinh instance R-type ngẫu nhiên [0,1] 20 khách.
- Thêm `SAC-ALNS/alns/vrp/real_instances.py`: Library → data dict đúng routing contract, đơn vị thật (km OSRM, phút, m³, capacity 16). Khớp load_instance.travel_time_matrix (sai số 5e-6). Ô OSRM NaN → haversine×1,35.
- Sinh instance theo 3 kịch bản lấy từ 8 ngày thật: song_ban_le (T2/T4, 380–480 bán lẻ + 20–40 NPP), ngay_thuong (5–35 bán lẻ + 15–40 NPP), vua (40–120 bán lẻ + 10–30 NPP, cho curriculum/pretrain). Nhu cầu lấy từ lịch sử của chính khách (nếu có) hoặc theo loại; khách chọn theo tần suất xuất hiện; >16 m³ chia đều ceil(d/16) phần (xấp xỉ FFD).
- pool.json chỉ lưu spec (point_id, demand, tw, service) → 8,8 MB cho 348 instance, nạp 0,6 s. 8 ngày thật luôn ở test (split theo tiền tố train_/val_/test_).
- Bật trong config/alns_contract.yaml: data.pool, data.library_root, data.split_mode: prefix (alns/vrp/instances.py đã hỗ trợ, mặc định không đổi).
- Đặc điểm dữ liệu: bán lẻ trung vị 0,036 m³/node → sức chứa gần như không ràng buộc, time window + phục vụ 15 phút mới ràng buộc; NPP trung vị 7,6 m³/node → gần bin-packing, 1–2 điểm/xe.
- Giới hạn: phân phối nhu cầu và trọng số chọn khách ước lượng từ chính 8 ngày test (rò rỉ nhẹ) — chưa tách.

## Nút thắt hiệu năng (đo 06/12) → đã gỡ (06/12 23:30). Chi tiết cho vấn đáp: `SAC-ALNS/report.md`
- Trước: 1 vòng ALNS ~0,3 ms (n≈30), 14 ms (n≈110), 2,4–7 s (n≈450–490). Nguyên nhân: regret_repair (copy route + kiểm tra TW O(L) ở mọi vị trí, tính lại toàn bộ sau mỗi lần chèn), string/sequence removal gỡ tới ~200/445 khách, related_removal 290 ms (tính np.max(D) cho từng cặp).
- Sau khi sửa (trần 100): 1 vòng TB ~1 ms (n=34), ~2 ms (n≈110), 13–23 ms (n=445–493). Một bước AlnsEnv ~18 ms ở n=493 → 100k bước ≈ 30 phút.
- Đã làm:
  - `alns/vrp/fastinsert.py`: kiểm tra chèn O(1) bằng forward time + backward latest-start (+ cờ tiền tố/hậu tố khả thi), vector hóa numpy. Kiểm chứng 0 sai lệch so với is_time_feasible trên ~70.000 phép chèn (`tests/check_fastinsert.py`). Giả định xuất phát tại time_windows[0][0] như code hiện tại; quy ước "xe rời nhà máy vừa kịp khách đầu" (v1.5) không đổi tính khả thi, chỉ đổi thời lượng/overtime.
  - greedy/criticality repair dùng fastinsert; greedy cho nghiệm giống hệt bản cũ (54/54). criticality: epsilon dùng rng của operator thay cho random toàn cục (tái lập được).
  - regret_repair viết lại theo định nghĩa Ropke & Pisinger (2006): regret-k = Σ (chi phí chèn ở route tốt thứ j − route tốt nhất); khách có < k route khả thi được ưu tiên, chỉ mở route mới khi không khách nào chèn được; ma trận best[khách, route] chỉ cập nhật cột route vừa đổi. Bản cũ tính regret theo vị trí và mở route thừa. Trên 45 phép thử: bằng/tốt hơn bản cũ cả km lẫn số xe (45/45).
  - `actions.max_remove: 100` trong config/alns_contract.yaml (null = như cũ) = trần của Ropke & Pisinger (2006): 4 ≤ q ≤ min(100, 0,4n). Đã đo cả trần 60 (nhanh hơn chút, ~12 ms/vòng ở n=493) nhưng chọn 100 để bám tài liệu gốc. Truyền qua OperatorBridge (GAT/collect.py, sacd/env.py).
  - related_removal vector hóa (cùng công thức).
  - `tests/bench_alns.py`: đo thời gian vòng ALNS và bước AlnsEnv.
- Hệ quả: dữ liệu GAT / checkpoint DSAC tạo bằng operator cũ phải thu/huấn luyện lại.
- Còn lại (chưa sửa): thang chuẩn hóa khi dùng đơn vị thật (GAT L_ref=1.0 → ~30 km, H_ref → 1440; sacd n_ref=20 → ~500 hoặc log); GraphBuilder cache theo id(data) không xóa → rò bộ nhớ nếu sinh instance liên tục; OperatorBridge.removal_count (degree ρ, GĐ3) chưa áp trần — **đã chốt D19: count = min(⌈ρn⌉, 100) cho mọi degree**, chờ code GĐ3.

## Đã chốt cùng `docs/alns.md` v1.5–v1.7 (06/12/2026)
- **Hàm mục tiêu:** không dùng chi phí cố định/xe. Giảm số xe bằng **hai giai đoạn theo Ropke & Pisinger (2006)**: bỏ route ít m³ nhất → request bank → khóa số xe N*; sau đó cực tiểu F = c_s·số lần tách + km + 0.5·phút overtime. DSAC chọn operator ở giai đoạn 2. **c_s = 20, γ = 2000** (D17, v1.6); c_s chỉ tính ở giai đoạn 2 (D16). Xem `claude/alns-calibration-cs-gamma.md`. (Đã code 07/12/2026: objective `v17_s20_d1_ot0.5_g2000`, không còn `vehicle`.)
- **Giờ xuất phát:** không có giờ chung; mỗi xe rời nhà máy vừa kịp tới khách đầu đúng giờ mở nhận hàng. Overtime = phần thời lượng tuyến vượt 480 phút kể từ lúc xuất phát (chi phí mềm, không có giới hạn cứng).
- **Chia hàng:** (a) bắt buộc ở bước dựng dữ liệu như mục "Tham số instance"; (b) tùy chọn trong ALNS: khách ≤ 16 m³ được chia theo thùng chỉ khi giúp bớt được xe. Mỗi lần ghé đúng time window và tốn 15 + 2 phút/m³.
  - **Time window (D18, v1.7):** bảng theo loại khách ở trên là giả định chính thức của mô hình.
- **Trần degree (D19, v1.7):** count = min(⌈ρn⌉, 100); ngày > 200 node còn ít hơn 5 mức degree khác nhau (445–493 node: 0.3/0.4/0.5 trùng nhau).
- **Mâu thuẫn trước đó đã giải quyết theo tài liệu này** (16 m³, không giới hạn xe, không hard cap, không giờ xuất phát 06:00, phục vụ 15 + 2/m³, node = (ngày, customer_key)); `max_vehicles: null` đã áp trong `config/alns_contract.yaml`. Chi tiết: `docs/alns.md` mục 8.

## Đợt sửa gộp code GĐ2–GĐ5 + GĐ3b (07/12/2026, `docs/alns.md` v1.8 mục 6)
- Dữ liệu thật là mặc định của contract: `data.pool: data/pool.json` (tự sinh 300 train + 40 val, 8 ngày thật ở test), `library_root: ../Data/Transcational Data`.
- **Thời gian phục vụ lưu tách đôi:** `service_times` = 2 phút/m³ (phần thay đổi), `service_fixed` = 15 phút cộng ở đầu mỗi lần ghé (`routing.service_eff`). Pool cũ (service gồm 15 phút) vẫn đọc đúng nhờ cờ `meta.service_mode`.
- **D20 – chia phần cho D10b:** khi nạp, mỗi khách NPP/Công ty được chia thành phần d/2, d/4, …, d/2^k, d/2^k (phần nhỏ nhất ≤ 0,5 m³, `data.split_min_part_m3`), cùng customer_key / vị trí / time window. **Node của ALNS, GAT, DSAC từ nay là phần**, không còn đúng một node mỗi (ngày, customer_key). Số node: 17/09 34→152, 19/09 22→83, 21/09 445→538, 23/09 493→637, 25/09 64→228. Các phần liền kề trên một xe = một lần ghé (15 phút tính một lần). SPLIT đếm theo customer_key.
- Kết quả baseline roulette (1 seed, giai đoạn 2 10.000 vòng): số xe = cận dưới ở cả 8 ngày (16/14/8/15/14/24/16/26). File `SAC-ALNS/results/baseline_real.csv`.
- **Vấn đề mới (chờ quyết định):** ngày T2/T4 tuyến ~20 giờ (NPP ban ngày + bán lẻ ban đêm cùng một xe) vì không giới hạn thời lượng tuyến; overtime 21/09 ~10.700 phút, 23/09 ~10.900 phút.

## Còn mở
- ~140 cửa hàng (≈314 DO) chưa có toạ độ (Master Data/can_toa_do_moi.csv sau lần chạy pipeline đầu tiên).
- FRESH/DRY đang gộp chung.
- Có giới hạn thời lượng tuyến / cấm trộn khách ngày và đêm trên một xe hay không (xem mục trên).

---

# Bổ sung từ 08/12/2026 (trước đây là phụ lục riêng trong repo)

## D28 — Gộp lần ghé theo địa chỉ giao (`site_id`), 08/12/2026

- **Quy tắc:** các mã khách **cùng `point_id`** (cùng địa chỉ giao, kể cả khác `customer_key` / `customer_id`) là một
  **site**. Trên một xe, các stop cùng site **phải liền nhau** và là **một lần ghé**: 15 phút cố định tính một lần,
  cộng 2 phút/m³ cho từng mã. Hai xe khác nhau cùng ghé một site thì vẫn là hai lần ghé.
- **SPLIT** (số lần tách) vẫn đếm theo `customer_key`: gộp lần ghé không làm thay đổi cách đếm tách khách.
- **Cách áp:** chỉ trong code, lúc nạp instance (`alns/vrp/instances.prepare`, khóa contract `data.site_key: point_id`;
  `null` = site theo `customer_key` như trước). **Không sửa dữ liệu gốc** trong `Data/` và không đổi pipeline.
- **Lý do:** thư viện HCM có 1.435 mã khách trên 916 điểm; 363 điểm có từ 2 mã trở lên (883 mã), nhiều nhất 13 mã/điểm.
  Trong đơn hàng, các mã trùng địa chỉ không loại bỏ được (khác mã ship-to, cùng kho nhận). Trước D28, ALNS xếp xen kẽ
  các mã cùng điểm (0 km) thành nhiều lần ghé; ví dụ 25/09 có 14 lần một xe ghé lại cùng khách không liền kề, cả 14
  đều ở điểm 513 (1D Phổ Quang).
- **Giới hạn đã biết (chưa xử lý):**
  - Gộp theo `point_id` tin vào bước geocode của pipeline. Một địa chỉ ghi hai kiểu ("1D Phổ Quang" / "1D Pho Quang
    Street") có thể thành hai điểm cách nhau ~300 m (điểm 513 và 523): D28 không gộp hai điểm này.
  - Một số mã có tên mâu thuẫn với địa chỉ (ví dụ "VINMART DONG KHOI" ở 1D Phổ Quang): nhiều khả năng địa chỉ là kho
    hoặc trụ sở, không phải cửa hàng. D28 vẫn coi là cùng site vì cùng tọa độ trong mô hình.
  - Cơ chế kiểm tra trùng theo tên / địa chỉ chuẩn hóa (đề xuất 08/12/2026) chưa làm.

## D31 — Tách ngày cho bộ sinh pool (chống rò rỉ sang tập test), 08/12/2026

- **Vấn đề:** bộ sinh pool train/val (`alns/vrp/real_instances.Library`) ước lượng nhu cầu từng khách, tần suất chọn
  khách và quy mô kịch bản từ **chính 8 ngày thật dùng làm test**. Đo trên pool cũ: 61,9% khách trong train/val mang
  đúng một giá trị m³ của chính khách đó ở một ngày thật; 30,7% lấy từ các ngày nay được giữ ngoài.
- **Quyết định:** chỉ ước lượng bộ sinh từ 5 **ngày fit**: 17/09 (T5), 18/09 (T6), 21/09 (T2, ngày lớn), 22/09 (T3),
  24/09 (T5). Ba **ngày giữ ngoài (held-out)**: 19/09 (T7), 23/09 (T4, ngày lớn), 25/09 (T6, ngày thường đông bán lẻ
  nhất). Contract: `data.pool_fit_days`.
- **Phần được ước lượng từ ngày fit:**
  - nhu cầu theo khách (khách đã xuất hiện ở ngày fit) và theo loại khách (khách chưa xuất hiện);
  - tần suất chọn khách (`weight = tan_suat`);
  - khoảng số khách bán lẻ / NPP của kịch bản `song_ban_le` (T2/T4) và `ngay_thuong`: [0,75·min, 1,25·max] của các
    ngày fit cùng nhóm thứ. Kết quả: T2/T4 317–529 bán lẻ, 15–25 NPP; ngày thường 3–15 bán lẻ, 14–30 NPP.
    `vua` (40–120 bán lẻ) là cỡ trung gian cho curriculum, giữ nguyên.
- **Phần vẫn dùng chung (chấp nhận được):** thư viện khách hàng (tọa độ, loại khách, time window) là danh mục khách
  của doanh nghiệp, không phải kết quả của ngày test. Khách chỉ xuất hiện ở ngày held-out vẫn có thể được chọn (trọng
  số 1, nhu cầu theo loại): 5,3% khách trong pool mới.
- **Kết quả đo trên pool mới:** 0,2% khách train/val có m³ trùng một giá trị ở ngày held-out của chính khách đó (trùng
  ngẫu nhiên vì rút theo loại khách, ví dụ 0,05 m³), so với 30,7% ở pool cũ.
- **Báo cáo:** tập test vẫn gồm 8 ngày; `summary.csv` có cột `held_out`. Kết quả DSAC/GAT phải báo **tách hai nhóm**:
  3 ngày held-out (đánh giá sạch) và 5 ngày fit (đã thấy phân phối khi sinh dữ liệu train). Baseline ALNS không học
  nên không bị ảnh hưởng, nhưng vẫn báo cùng cách để so sánh.
- **Hệ quả:** pool cũ không dùng được (loader báo lỗi khi `fit_days` khác contract); phải dựng lại cache giai đoạn 1
  cho pool, thu lại dữ liệu GAT và train lại DSAC. Pool cũ để lại ở `SAC-ALNS/data/pool_all_days_old.json` để đối chiếu.
