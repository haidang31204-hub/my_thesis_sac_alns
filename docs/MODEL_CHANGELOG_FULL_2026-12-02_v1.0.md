# Tổng hợp đầy đủ thay đổi mô hình FMCG-VRPTW / GAT–DSAC–ALNS

**Ngày chốt rà soát:** 02/12/2026, múi giờ Asia/Saigon.  
**Phiên bản tài liệu:** 1.0.  
**Phạm vi:** lịch sử thiết kế, mô hình bài toán, kiến trúc thuật toán, trạng thái mã nguồn, các lần chạy đã được ghi nhận, điểm chưa thống nhất và công việc còn thiếu.  
**Đích lưu:** `Thesis code/docs/`; đây là bản tổng hợp mới, không thay thế hoặc sửa nội dung các chương luận văn gốc.  
**Cách thực hiện lần này:** đọc tài liệu và mã hiện có, đối chiếu Git, kiểm tra sự hiện diện của artifact, thực hiện ba kiểm tra nhỏ trên validator legacy; không huấn luyện DSAC/GAT, không chạy lại benchmark cũ, không thay đổi thuật toán.

> **Kết luận hiện trạng:** hướng thiết kế mới nhất có thể xác định từ đặc tả v0.3 và handoff ngày 05/11 là **Frozen GAT + single-phase categorical DSAC + ALNS**, với một hành động `(destroy, repair, degree)` cho mỗi vòng lặp hoàn chỉnh. Tuy nhiên, cây mã `SAC-ALNS/` được đọc ngày 02/12 vẫn chứa SAC cho Atari và ALNS legacy, chưa phải bản tích hợp của kiến trúc này. Changelog có ghi nhận một mốc ALNS v0.3 đã chạy; lịch sử chat có ghi nhận prototype minh họa ba phương pháp đã chạy. Những artifact tương ứng hiện không tìm thấy tại các vị trí dự kiến, nên không được coi là bằng chứng tái kiểm chứng từ workspace hiện tại.

## 1. Quy ước về bằng chứng và cách đọc tài liệu

### 1.1. Năm loại trạng thái

| Nhãn | Ý nghĩa | Có thể kết luận gì? |
|---|---|---|
| **HIỆN CÓ / ĐÃ ĐỌC** | File hoặc đoạn mã tồn tại và đã được đọc trong đợt rà soát này | Mô tả chính xác nội dung, giao diện và logic đang có |
| **KIỂM TRA HIỆN TẠI** | Kiểm tra cụ thể được thực thi ngày 02/12/2026 | Chỉ kết luận cho tình huống và mã đã kiểm tra |
| **LỊCH SỬ TÀI LIỆU** | Changelog ghi đã triển khai/chạy, nhưng artifact cần thiết không còn ở vị trí dự kiến | Ghi nhận mốc lịch sử, không tuyên bố vừa chạy lại hoặc vẫn tái lập được |
| **LỊCH SỬ CHAT** | Thao tác và kết quả được ghi trong cuộc hội thoại này ở lượt trước | Có thể dẫn lại với nguồn lịch sử chat; phải phân biệt với artifact đang có |
| **THIẾT KẾ / CHƯA XÁC MINH** | Yêu cầu, phương trình, pseudocode, kế hoạch hoặc giả định chưa được chứng minh bằng mã và kết quả phù hợp | Mô tả kiến trúc dự kiến; không gọi là mô hình đã train |

Một file mang tên “source of trust” không tự chứng minh rằng mọi điều trong đó đã được triển khai. Tương tự, tên thư mục `SAC-ALNS` không chứng minh SAC đã được nối với môi trường routing.

### 1.2. Giới hạn của từ “hiện tại”

“Hiện tại” trong bản này nghĩa là những gì kiểm tra được từ workspace, các ghi chú thesis liên quan, handoff trong Downloads và lịch sử chat đến ngày 02/12/2026. Không suy đoán rằng không có bản khác trên máy khác, dịch vụ đám mây khác hoặc thư mục chưa khảo sát.

Đợt tìm kiếm tập trung vào cây thesis và Downloads, bao gồm tên chương, notation, cấu hình, prototype, CSV kết quả, manifest và checkpoint `.pt/.pth/.ckpt`. Không tìm thấy các artifact được nêu là thiếu ở phần sau. Thời gian sửa file chỉ là metadata, không được dùng như ngày ra quyết định khoa học hoặc bằng chứng chạy thí nghiệm.

### 1.3. Tách ba câu hỏi

1. **Mô hình dự kiến là gì?** Dựa trên đặc tả thiết kế và handoff có phiên bản.
2. **Mã hiện đang làm gì?** Dựa trên Python thực tế và các phép kiểm tra nhỏ.
3. **Đã từng có kết quả nào?** Dựa trên artifact đang có hoặc ghi nhận lịch sử, luôn ghi mức bằng chứng.

Không lấy kết quả của một nhánh để khẳng định tính đúng đắn hoặc hiệu năng của nhánh khác.

## 2. Bản đồ nguồn và phạm vi ưu tiên

Các liên kết tương đối dưới đây được tính từ thư mục `docs/` của file này. Chúng trỏ tới nguồn hiện có, trừ các mục được ghi rõ là thiếu.

| ID | Nguồn | Tình trạng và công dụng |
|---|---|---|
| S01 | [Single source of Trust.md](../../../note/Single%20source%20of%20Trust.md) | Ghi chú lập luận nghiên cứu, CBM/order integrity/LIFO, lexicographic objective, phân công GAT–DSAC–ALNS và sửa logic candidate/reward |
| S02 | [Định nghĩa gốc của source of trust](../../../note/Source%20of%20Trust/Định%20nghĩa%20gốc%20của%20source%20of%20trust..md) | Nêu rõ ưu tiên lexicographic; nhiều công thức chỉ là liên kết ảnh Obsidian |
| S03 | [CLaude/CHANGELOG.md](../../../note/CLaude/CHANGELOG.md) | Bản tài liệu 0.1.0, đề ngày 06/10/2026; ghi các quyết định còn mở |
| S04 | [Workflow draft](../../../note/CLaude/00%20workflow%20specs.md) | Luồng cũ, đề xuất GAT end-to-end, reward/outcome và fallback; có điểm đã được v0.3 sửa |
| S05 | [Phase 1 ALNS](../../../note/CLaude/01_PHASE1_ALNS.md) | Checklist domain, validator, operators, môi trường và baseline |
| S06 | [Phase 2 GAT](../../../note/CLaude/02_PHASE2_GAT.md) | Graph schema, kiến trúc ứng viên, pooling, chuẩn hóa và kiểm thử biểu diễn |
| S07 | [Phase 3 SACd](../../../note/CLaude/03_PHASE3_SACD.md) | Công thức SAC, replay, reward cũ và giao thức đánh giá đề xuất |
| S08 | [Decision log cũ](../../../note/CLaude/05_DECISIONS.md) | D-01…D-10; nhiều mục OPEN/PROPOSED, không phải cấu hình đã chốt |
| S09 | [Chapter IV Prototype Spec v0.3](../../../note/Source%20of%20Trust/Chapter_IV_GAT_DSAC_ALNS_Prototype_Spec_v0.3.md) | Đặc tả ngày 04/11/2026: frozen GAT, single-phase DSAC, validator, reward, SA, replay và T01–T17 |
| S10 | [Implementation change plan v0.3](IMPLEMENTATION_CHANGE_PLAN_v0.3.md) | Kế hoạch chuyển mã legacy sang routing; tự ghi là design review, không phải bằng chứng đã hoàn tất |
| S11 | [ALNS baseline changelog v0.3](ALNS_BASELINE_CHANGELOG_v0.3.md) | Lịch sử baseline standalone rồi tích hợp; tuyên bố 14 test và 12 lượt chạy tại thời điểm đó |
| S12 | [Archive runner](archive/withdrawn_baseline_code/SAC-ALNS/run_baseline_v03.py), [config](archive/withdrawn_baseline_code/SAC-ALNS/config/baseline_v03.json), [tests](archive/withdrawn_baseline_code/SAC-ALNS/tests/test_baseline_v03.py) | Ba phần còn lưu của bản baseline đã rút; không đủ để khẳng định có một hệ thống thực thi độc lập |
| S13 | [Handoff 4.2.3 v0.1](<C:/Users/oncem/Downloads/CODEX_HANDOFF_Section_4_2_3_Three_Model_Comparison_v0.1.md>) | Ngày 05/11/2026; yêu cầu ba pipeline, 45 action, synthetic nhỏ và phân biệt illustrative/empirical |
| S14 | Lịch sử cuộc chat hiện tại, lượt thực hiện handoff ngày 05/11 | Ghi nhận đã tạo `prototype_423`, chạy 90 lượt, kiểm tra 9.000 bước và đóng gói; artifact hiện không tìm thấy |
| S15 | [Future Direction](../../../note/Future%20Direction..md) | MORL, policy điều chỉnh SA, dynamic VRPTW; chỉ là hướng mở rộng |
| C01 | [SAC training entry point](../SAC-ALNS/train.py), [README](../SAC-ALNS/README.md), [config](../SAC-ALNS/config/sacd.yaml) | Đường huấn luyện hiện tại vẫn dùng Atari/MsPacman |
| C02 | [Model](../SAC-ALNS/sacd/model.py), [agent](../SAC-ALNS/sacd/agent/sacd.py), [base agent](../SAC-ALNS/sacd/agent/base.py), [replay](../SAC-ALNS/sacd/memory/base.py) | CNN, categorical actor, twin critics, replay ảnh và vòng huấn luyện legacy |
| C03 | [ALNS](../SAC-ALNS/alns/ALNS.py), [solution](../SAC-ALNS/alns/vrp/solution.py), [runner](../SAC-ALNS/alns/vrp/runner.py), [initialization](../SAC-ALNS/alns/vrp/initial.py) | Logic routing thực tế đang tồn tại |
| C04 | [Destroy](../SAC-ALNS/alns/vrp/destroyopt.py), [repair](../SAC-ALNS/alns/vrp/repairopt.py), [SA](../SAC-ALNS/alns/accept/SimulatedAnnealing.py), [ALNS4PPO](../SAC-ALNS/alns/alns4ppo.py) | Portfolio và acceptance legacy |
| C05 | [PPO environment](../PPO-ALNS%28baseline%29/PPO-ALNS/ppo/vrptwenv.py), [PPO config](../PPO-ALNS%28baseline%29/PPO-ALNS/config.py) | Bằng chứng về action chứa accept/stop của nhánh PPO cũ |

### 2.1. Tài liệu được handoff dẫn chiếu nhưng chưa tìm thấy

- `Chapter_IV_GAT_DSAC_ALNS_Full_Draft_v0.4.md`.
- `SAGE_ALNS_Notation_and_Code_Conventions_v0.3.md`.
- `Chapter_IV_4.1.2_Data_Collection_Simple_v0.6.md`.
- `synthetic_test_config_v0.5.json` bản gốc.

Handoff gọi v0.4 là mô tả phương pháp có thẩm quyền. Vì chưa có nội dung file đó, bản tổng hợp này **không** xác nhận đã đối chiếu Equation (4.1), (4.10)–(4.25), không tự tái tạo số phương trình và không khẳng định đã đọc v0.4.

Các ảnh công thức được nhúng bằng `![[...]]` trong S02 không tìm thấy qua tìm kiếm tên ảnh ở cây thesis. Chỉ phần văn bản có thể đọc được của S02 được sử dụng; không suy diễn nội dung các ảnh còn thiếu.

### 2.2. Cách xử lý xung đột nguồn

- Với **đợt minh họa 4.2.3**, dùng các ràng buộc và hệ số handoff S13 đã nêu rõ cho đợt chạy đó.
- Với **kiến trúc single-phase/frozen GAT**, S09 và S13 thống nhất; các đề xuất trái ngược trong S04–S08 được ghi là thiết kế cũ hoặc lựa chọn thay thế.
- Với **mô hình nghiệp vụ cuối cùng**, những khác biệt như lexicographic so với weighted sum, LIFO, service theo order/stop và depot 24/7 so với same-day vẫn phải được giải quyết có phiên bản. Cấu hình demo không tự thay thế mô hình nghiệp vụ.
- Với **trạng thái triển khai**, mã hiện có và kiểm tra thực tế quyết định điều gì có thể gọi là đang hoạt động; changelog mô tả quá khứ không đủ để chứng minh bản đó còn tồn tại.

## 3. Lịch sử phát triển và các mốc thay đổi

| Mốc | Nội dung quan trọng | Mức bằng chứng / lưu ý |
|---|---|---|
| 25/09/2026 | Git có commit `5fd7054`, tiêu đề `upload 1`; cây chứa PPO-ALNS và SAC-Discrete | Lịch sử Git quan sát được; không suy ra ngày khởi đầu nghiên cứu |
| Nhóm ghi chú tháng 10 | Chuẩn hóa CBM, order integrity, LIFO và vai trò GAT/DSAC/ALNS; có mô tả objective lexicographic | Nguồn S01–S02; không phải chứng cứ code đã thực thi đầy đủ |
| 06/10/2026, tài liệu 0.1.0 | Workflow/checklist ba giai đoạn; nhiều ADR còn mở; đề xuất GAT end-to-end và joint/factorized tùy kích thước | S03–S08; chưa coi các hyperparameter gợi ý là đã chốt |
| 04/11/2026, spec v0.3 | Ghi rõ thay hai phase actor bằng một joint categorical action; GAT pretrain riêng rồi freeze; một replay entry/vòng | S09; bản đặc tả tự công bố không có training/result mới |
| 04/11/2026, migration plan | Liệt kê việc phải sửa SAC Atari, vector state, validator, step, replay, masks và GAT | S10; kế hoạch, không phải tất cả việc đã xong |
| 04/11/2026, baseline milestone | Changelog ghi baseline standalone, sau đó điều chỉnh trực tiếp package `alns`; 14 test, 12×300 bước | S11; artifact chạy không tìm thấy trong workspace hiện tại |
| 05/11/2026, handoff v0.1 | Chuẩn hóa so sánh Classical ALNS / DSAC–ALNS / GAT–DSAC–ALNS; cho phép illustrative với mock minh bạch | S13 |
| 05/11/2026, thực hiện trong chat | Tạo `prototype_423`; 45 action; 90 lượt ×100 bước; báo cáo/CSV/PNG/SVG/ZIP | S14; mã và artifact của mốc này hiện không tìm thấy ở vị trí cũ |
| 02/12/2026, rà soát này | Xác nhận code active còn legacy; kiểm tra validator bỏ lọt thiếu/trùng đơn; tổng hợp mâu thuẫn và mức bằng chứng | Đã đọc mã và thực thi ba kiểm tra nhỏ; không chạy training mới |

Không có đủ lịch sử commit để xác định chính xác ai, khi nào, hoặc bằng thao tác nào đã đưa mã từ trạng thái được mô tả trong changelog về trạng thái hiện nay. Không gán nguyên nhân “xóa”, “revert”, “lỗi đồng bộ” khi chưa có bằng chứng.

## 4. Từ PPO–ALNS cũ sang GAT–DSAC–ALNS

### 4.1. Vai trò và tên gọi

- **PPO–ALNS:** nhánh lịch sử dùng PPO điều khiển search. Mã `vrptwenv.py` hiện có action `MultiDiscrete([num_destroy, num_repair, 2, 2])`, được giải mã thành `d_idx, r_idx, accept, stop`.
- **Classical ALNS:** baseline không neural, chọn operators bằng cơ chế adaptive roulette và dùng acceptance theo môi trường.
- **DSAC–ALNS:** ablation dự kiến, dùng một categorical actor trên các đặc trưng route/search thủ công, không GAT.
- **GAT–DSAC–ALNS / Frozen-GAT–DSAC–ALNS:** kiến trúc đề xuất, thêm embedding từ GAT đã pretrain và đóng băng trước DSAC.
- **SAGE-ALNS:** tên dự án được ghi trong handoff. Chưa có tài liệu đủ để xác nhận đây là tên một thuật toán khác hoặc xác định chính thức phần mở rộng của tên viết tắt.
- Trong các tài liệu đang xét, **DSAC/SACd** là **Discrete Soft Actor-Critic**, không dùng tên này để tự suy ra “Distributional SAC” hoặc “Dual Actor-Critic”.

### 4.2. Các thay đổi về quyền quyết định

| Khía cạnh | Nhánh cũ / đề xuất cũ | Đích v0.3 và handoff |
|---|---|---|
| Thuật toán RL | PPO trong baseline; SAC code riêng cho Atari | Single-phase categorical SAC cho operator selection |
| Action | PPO có destroy, repair, accept, stop | Chỉ `(destroy, repair, destruction degree)` |
| Actor | Có nhánh môi trường destroy-only/repair-only; spec nói thay thiết kế two-phase | Một actor chọn toàn bộ tuple trước destroy |
| Critic | Không dùng tên “hai critic” để suy ra hai policy | Hai Q-critic của SAC và target networks; vẫn chỉ một actor |
| Acceptance | PPO legacy có quyền accept/revert | SA do môi trường quản lý, chỉ xét candidate hoàn chỉnh hợp lệ |
| Dừng | PPO legacy có biến stop | Budget/horizon cố định do môi trường quản lý trong profile handoff |
| Đồ thị | Đề xuất cũ có thể end-to-end | GAT pretrain riêng, frozen khi train DSAC |
| Kết quả trung gian | Có nguy cơ coi destroy/repair là hai RL phase | Partial solution chỉ là trạng thái nội bộ ALNS |
| Dữ liệu học | Chưa có routing replay tương ứng | Một macro-transition cho một vòng ALNS hoàn chỉnh |

Việc tồn tại file `vrptwenv_destroy_only.py` và `vrptwenv_repair_only.py` không đủ để khẳng định hai actor đã được train chung. Khẳng định chắc chắn hơn là: các nhánh cũ này tồn tại, và spec mới yêu cầu không đưa cách chia policy phase đó vào kiến trúc đích.

### 4.3. Phân công thành phần đã được làm rõ

| Thành phần | Trách nhiệm | Không được mặc nhiên giao cho thành phần đó |
|---|---|---|
| GAT | Mã hóa quan hệ trong routing state | Bảo đảm feasibility, quyết định vi phạm hard constraint |
| DSAC actor | Chọn joint search action từ state | Tự nhận/reject candidate, bỏ đơn, tự dừng episode |
| ALNS operators | Biến đổi nghiệm qua destroy/repair | Thay đổi instance hoặc objective giữa các phương pháp |
| Validator | Kiểm tra các ràng buộc được mô hình hóa | Chứng nhận điều kiện vật lý/nghiệp vụ chưa có trong mô hình |
| SA | Quyết định chuyển từ incumbent sang feasible candidate | Làm nghiệm không hợp lệ trở thành hợp lệ |
| Experiment runner | Đảm bảo pairing, budget, seed, provenance và báo cáo | Gắn nhãn trained cho mock hoặc sử dụng kết quả nhánh cũ như kết quả mới |

## 5. Thay đổi trong mô hình bài toán

### 5.1. Đơn vị tối ưu: order, không mặc định là địa điểm khách hàng

Mỗi đơn có `order_id` duy nhất. Nhiều đơn có thể cùng `customer_location_id` hoặc tọa độ. Điều kiện order integrity yêu cầu mỗi đơn xuất hiện đúng một lần trong nghiệm hoàn chỉnh và không bị chia tải giữa nhiều xe.

Hệ quả:

- Không gộp đơn chỉ vì trùng địa chỉ nếu chưa có quy tắc aggregation được phê duyệt cho mô hình.
- Khi destroy, các đơn biến mất khỏi routes phải có mặt đúng một lần trong removal pool.
- Tổng routed orders và removal pool phải bảo toàn chính xác tập đơn.
- “Không rớt đơn” là hard invariant của nghiệm hoàn chỉnh; không chỉ là một thành phần reward có thể đánh đổi.
- Node index trong tensor cần có ánh xạ về `order_id`, nhất là khi reorder hoặc batch đồ thị.

### 5.2. CBM là dung tích, chưa phải 3D packing

Ràng buộc đang được mô tả là:

\[
\sum_{i\in r} q_i \le Q_{v(r)},
\]

trong đó `q_i` và `Q_v` đo bằng CBM. Đây là giới hạn tổng thể tích. Chưa có đủ dữ liệu/biến quyết định để tuyên bố xử lý kích thước thùng, xoay hàng, xếp chồng, trọng lượng, đa khoang hoặc 3D packing.

Spec cho phép capacity theo vehicle; demo đơn giản hóa sang fleet đồng nhất 12 CBM. “m=n xe có sẵn” trong handoff chỉ là availability, không phải bắt buộc dùng n xe.

### 5.3. LIFO: yêu cầu nghiệp vụ được nêu, implementation chưa được chứng minh

S01 mô tả LIFO ở mức loading order tương ứng route: `loading_sequence = reverse(delivery_sequence)`. S08 còn yêu cầu làm rõ LIFO là pickup–delivery, giao hàng từ depot hay một cấu trúc khoang/stack cụ thể.

Cần phân biệt:

1. Nếu hàng được phép xếp lại từ đầu theo tuyến mới trước xuất phát, reverse delivery order có thể là một kế hoạch xếp hàng được suy ra.
2. Nếu loading order đã cố định, hoặc xe đang chạy, thay đổi route phải kiểm tra với trạng thái xếp hàng thực tế; không thể tự coi mọi thứ tự giao đều khả thi.
3. Một cờ cạnh pairwise đơn lẻ không đủ chứng minh toàn bộ route tuân LIFO.

Không tìm thấy validator LIFO hoặc loading-state contract trong code routing đang đọc. Prototype 4.2.3 được ghi trong chat cũng không báo cáo đã triển khai LIFO. Vì vậy, không ghi “đã thỏa đầy đủ ràng buộc FMCG gồm LIFO” cho các kết quả đó. Cần chốt scope LIFO riêng trước empirical evaluation.

### 5.4. Time windows được hiểu là cửa sổ bắt đầu phục vụ

Với arc từ điểm trước `j` đến đơn `i`:

\[
A_i = B_j + s_j + \tau_{ji},\qquad B_i=\max(A_i,e_i),\qquad B_i\le l_i.
\]

- `A_i`: giờ đến; `B_i`: giờ bắt đầu phục vụ.
- Đến sớm được chờ; thời gian chờ phải cộng vào duration.
- Hard TW kiểm tra service start, không tự chuyển thành điều kiện service finish.
- Giờ về depot phải bao gồm service ở đơn cuối và arc quay về.
- 20 phút service là giả định tạm. Chưa xác định đầy đủ đó là unloading tại khách, loading tại depot, theo order hay theo physical stop trong dữ liệu thực.

Handoff minh họa dùng **20 phút/order**. Không tự áp dụng điều đó cho nhiều order chung một stop trong mô hình nghiệp vụ cuối cùng.

### 5.5. Tách distance và travel time

Thiết kế mới giữ riêng `distance_km` và `travel_time_min` hoặc các tên tương đương có đơn vị rõ. Euclidean distance không phải thời gian đi và không phải road-network travel time đã xác minh.

Trong demo handoff:

\[
\tau_{ij}=\frac{dist_{ij}}{30}\times60\ \text{phút}.
\]

Trong fixture manual v0.3: distance Manhattan theo đơn vị trừu tượng và thời gian `15 phút × distance`. Hai cách này không dùng chung đơn vị và không thể thay thế dữ liệu cho nhau.

### 5.6. Duration, overtime, same-day và một chuyến/xe

\[
H_r=return_r-departure_r,\qquad O_r=\max(0,H_r-480).
\]

480 phút là duration kể từ departure, không phải mốc 08:00 trên đồng hồ. Overtime là chi phí mềm; hard cap 720 phút vẫn phải được tôn trọng trong profile có bật giới hạn đó.

| Vấn đề | Spec/baseline v0.3 | Handoff minh họa 4.2.3 |
|---|---|---|
| Departure | Fixture và mẫu baseline: 08:00 | 06:00 |
| Same-day | Spec nói không tự đặt calendar-day bound nếu depot 24/7 | Có yêu cầu hoàn thành cùng ngày |
| Hard cap | Scenario 720 phút, có cấu hình bật/tắt | 720 phút trong cấu hình mặc định |
| Soft threshold | 480 phút | 480 phút |
| Fleet | Có vehicle identity, một trip/xe trong baseline được mô tả | Homogeneous fleet; tối đa n route tương ứng n xe có sẵn |

Đây là khác biệt profile thực sự. Không dùng câu “mọi phiên bản có cùng ràng buộc thời gian”. Multi-trip/day vẫn là mở rộng khác, cần vehicle scheduling bổ sung.

## 6. Hàm mục tiêu: lịch sử thay đổi và điều còn phải chốt

### 6.1. Legacy hiện tại

`CvrptwState.objective()` cộng `route_cost(edge_weight, route)`. `route_cost` chỉ cộng arc cost trên `[0] + route + [0]`. Mặc dù docstring nói đến time-window penalties, thân hàm được đọc không cộng penalty đó, vehicle cost hoặc overtime cost.

Trong `initial.py`, cả `nearest_neighbor_tw` và `clarke_wright_tw` trả `CvrptwState(..., travel_times)`. Vì vậy, đường khởi tạo này đưa ma trận thời gian vào trường dùng tính objective. Không được tự gọi objective của đường này là tổng km nếu chưa xác minh dữ liệu đầu vào.

### 6.2. Ghi chú lexicographic

S01–S02 nêu thứ tự:

1. Minimize số xe.
2. Trong các nghiệm đạt mục tiêu thứ nhất, minimize quãng đường.

Đây là ưu tiên từ điển `(N_veh, L_dist)`, không tự tương đương weighted sum với hệ số xe 100. Để dùng scalarization thay cho lexicographic phải có quy tắc/chặn phù hợp được chứng minh cho miền bài toán; không thể chỉ gọi 100 là “đủ lớn” mà không có cơ sở.

### 6.3. Spec v0.3 và objective scalar cho ALNS/SA/RL

S09 đưa dạng:

\[
F(S)=c_vN_{veh}(S)+c_dL_{dist}(S)+c_{ot}\sum_r O_r.
\]

Các hệ số phải có cấu hình và đơn vị; ALNS, SA, reward và reporting phải dùng cùng một định nghĩa. Nếu muốn đổi lại lexicographic, cần cập nhật nhất quán cả acceptance/reward và giao thức so sánh.

### 6.4. Các profile số đã xuất hiện

| Profile | Vehicle cost | Distance coefficient | Overtime coefficient | Trạng thái |
|---|---:|---:|---:|---|
| Baseline v0.3 archived config | 100 | 1 | 0,1/phút | Config còn lưu tại S12; kết quả lịch sử được S11 ghi |
| Handoff 4.2.3 | 100 | 1 | 0,5/phút | Khóa cho đợt illustrative trong S13 |
| Mô hình nghiệp vụ thực | Chưa xác minh | Chưa xác minh | Chưa xác minh | Không được gọi các hệ số demo là giá vận hành thực |

Đối với demo 4.2.3:

```text
vehicle_component  = 100 * n_vehicles
distance_component = 1 * total_distance_km
overtime_component = 0.5 * total_overtime_min
objective_cost     = vehicle_component + distance_component + overtime_component
```

Mọi row phải báo riêng số xe, distance, overtime và objective. Partial solution không có objective của một kế hoạch giao hàng hoàn chỉnh. Không xem việc xóa bớt đơn là cải thiện objective.

### 6.5. Kết luận về thay đổi objective

Đích cụ thể cho **demo đã yêu cầu** là weighted sum 100/1/0,5. Không có đủ bằng chứng để nói ưu tiên lexicographic trong mọi chương nghiệp vụ đã được chính thức thay bằng profile demo. Đây là một quyết định cần đồng bộ trong tài liệu gốc khi những bản thiếu được cung cấp lại.

## 7. MDP single-phase và quy ước ký hiệu mới

### 7.1. Chuẩn ký hiệu dùng khi tổng hợp

| Ký hiệu | Ý nghĩa |
|---|---|
| `I` | Instance và dữ liệu đầu vào bất biến |
| `S_t` | Incumbent hoàn chỉnh, hợp lệ trước destroy |
| `P_t` | Partial solution sau destroy |
| `C_t` | Removed-order pool |
| `S'_t` | Candidate hoàn chỉnh sau repair hợp lệ; chỉ tồn tại khi repair thành công |
| `S_{t+1}` | Incumbent sau feasibility/SA |
| `S_best,before` | Best trước vòng hiện tại, dùng khi xét bonus |
| `G_t` | Đồ thị của incumbent hoàn chỉnh `S_t` |
| `z_t` | Embedding Frozen GAT |
| `phi_t` | Route/search summary features |
| `s_t` | Observation của actor |
| `a_t=(d_t,r_t,k_t)` | Destroy, repair và mức phá hủy |
| `R_t` | RL reward; dùng chữ hoa để không lẫn với `r_t` repair |
| `T_t` | Nhiệt độ SA |
| `alpha` | Hệ số entropy SAC; khác nhiệt độ SA |
| `M` | Horizon tính theo vòng ALNS hoàn chỉnh |

Ghi chú tháng 10 từng dùng `(i_t,j_t,k_t)` để tránh trùng reward. Spec v0.3 quay về `(d_t,r_t,k_t)` và phân biệt reward bằng `R_t`. Bản notation v0.3 riêng được handoff dẫn chưa tìm thấy, nên không tuyên bố đã đối chiếu hết tên biến Python với tài liệu đó.

### 7.2. Một vòng lặp đích

```text
Validated I + complete feasible S_t + S_best,before + T_t + context
    -> build graph/state from S_t
    -> one actor chooses a_t=(d_t,r_t,k_t)
    -> destroy -> P_t, C_t
    -> validate partial coverage/accounting
    -> repair with the SAME preselected r_t, at most R_max attempts
    -> validate complete candidate
         failure: S_next=S_t, skip SA
         success: SA(candidate, incumbent, T_t) -> accept/reject
    -> compute realized improvement and best bonus against OLD best
    -> update best, search context and temperature exactly once
    -> build next observation
    -> store ONE transition
```

Repair retry là công việc nội bộ trong một vòng; không làm tăng số RL decision hoặc replay entry. Retry phải có giới hạn. Nếu retries có mục đích khám phá phương án khác, cần tie-breaking/thứ tự có biến thiên có seed; lặp một repair hoàn toàn deterministic trên cùng partial state không tạo thêm cơ hội.

### 7.3. Chuyển trạng thái và SA

\[
S_{t+1}=\begin{cases}
S'_t,&\text{repair hợp lệ và SA nhận};\\
S_t,&\text{repair thất bại hoặc SA từ chối}.
\end{cases}
\]

Với candidate hợp lệ, `delta = F(S'_t)-F(S_t)`:

\[
p_{accept}=\exp\!\left(-\frac{\max(0,\Delta)}{\max(T_t,\epsilon)}\right).
\]

Candidate tốt hơn hoặc bằng incumbent có xác suất nhận bằng 1. Candidate tệ hơn có thể được nhận để tiếp tục search. Best-so-far được giữ riêng nên đường `F(S_best)` phải không tăng, còn incumbent cost có thể tăng.

Khi repair thất bại:

- Không đặt một partial candidate vào SA.
- Không đánh giá `F(P_t)` như objective hoàn chỉnh.
- Không biến failure thành một successful candidate có chi phí bằng incumbent để che mất trạng thái lỗi.
- Giữ incumbent, ghi failure và vẫn cập nhật cooling một lần theo thiết kế.

### 7.4. Reward đã thay đổi như thế nào

S07 đề xuất reward theo outcome `sigma_best`, `sigma_improved`, tùy chọn thưởng accepted-worse, thêm normalized improvement và có thể thêm runtime penalty. Đây là thiết kế cũ, chưa phải công thức cố định của v0.3.

S09 đề xuất công thức rõ hơn:

\[
R_t=F(S_t)-F(S_{t+1})
+\beta_{best}\,\mathbf{1}\{F(S_{t+1})<F(S_{best,before})-\epsilon\}
-\lambda_{fail}\,\mathbf{1}\{failed_t\}.
\]

Điểm thay đổi quan trọng:

- Dùng kết quả **sau SA**, không tự thưởng theo candidate bị từ chối.
- So sánh best với **old best** trước khi ghi đè.
- Accepted-worse có thành phần cost difference âm theo công thức này; không tự cộng thưởng accepted-worse từ profile cũ.
- Rejected candidate có cost-difference reward bằng 0.
- Repair failure có cost-difference bằng 0 và nhận failure penalty nếu profile bật hệ số đó.
- Overtime đã nằm trong `F`, không cộng thêm lần nữa nếu chưa có chủ đích khác được ghi rõ.
- Không tự áp clipping reward `[-1,1]` của Atari vào routing reward.

Prototype illustrative lịch sử chỉ cần điều khiển search bằng scripts. Điểm roulette `[8,4,2,1]` của prototype là **score cập nhật roulette**, không phải bằng chứng implementation đã tính hoặc train theo RL reward trên.

### 7.5. Horizon, terminal và truncation

Ghi chú cũ đề xuất budget exhaustion là truncation; pseudocode v0.3 mô tả finite horizon `M` và `terminated = next_t >= M`. Đây là khác biệt cần chốt theo task definition, không được trộn cờ tùy tiện.

- Nếu episode thực sự là finite-horizon task, việc đạt horizon có thể là terminal của task; progress nên nằm trong state.
- Nếu chỉ cắt quá trình liên tục vì time limit ngoài task, cần ghi truncation và quy tắc bootstrap tương ứng.
- Không chỉ lưu một `done` nếu cần phân biệt hai trường hợp.
- Handoff chốt budget 100 complete iterations cho demo; mock demo không chạy critic update nên không chứng minh semantics bootstrap đã được thực hiện.

### 7.6. Tính Markov

Trạng thái đầy đủ gồm routing solution, best-so-far, nhiệt độ, tiến độ và history cần thiết. Embedding nhỏ cộng summary features là observation nén. Spec v0.3 không bảo đảm vô điều kiện rằng observation đó là sufficient Markov state. Không ghi “GAT bảo đảm Markov property” khi chưa có kiểm chứng.

## 8. Không gian hành động và portfolio

### 8.1. Joint categorical

\[
|\mathcal A|=|D|\,|R|\,|K|,
\qquad action\_id=(d\_idx\cdot |R|+r\_idx)\cdot |K|+k\_idx.
\]

Actor logits, hai critic outputs, masks, replay IDs và registry phải dùng cùng thứ tự. Đổi thứ tự operator có thể làm checkpoint diễn giải action sai dù số chiều vẫn khớp; vì vậy phải version/hash registry.

Joint categorical là lựa chọn của v0.3/handoff. Factorized heads từng là một phương án trong S07, nhưng không được mặc nhiên dùng để thay thế công thức SAC joint action mà vẫn gọi là cùng implementation.

### 8.2. Bốn portfolio khác nhau cần phân biệt

| Nơi | Destroy | Repair | Degree | Điều có thể nói |
|---|---|---|---|---|
| Legacy runner hiện tại | Có danh sách 6 factories | Có 3 factories | Mức removal do operator nội bộ quyết định | Số operators active còn phụ thuộc params; không có giao diện joint 45-action đúng handoff |
| Baseline v0.3 theo changelog | Random, worst, related | Greedy, regret-2 | Count `[1,2,4]` | 3×2×3 = 18 tổ hợp theo profile được mô tả |
| Spec v0.3 | Configurable | Configurable | Configurable | 5×3×3 chỉ là ví dụ portfolio |
| Handoff/prototype illustrative | 5 tên cụ thể dưới đây | 3 tên cụ thể dưới đây | Fraction `[0.10,0.20,0.30]` | Đợt minh họa yêu cầu và lịch sử chat ghi nhận đủ 45 actions |

Legacy destroy factories: random customer removal, random route removal, string removal, worst removal, sequence removal, related removal. Legacy repair factories: greedy, criticality, regret. Không đổi nhãn chúng thành danh sách mới nếu chưa sửa implementation.

Portfolio handoff và prototype được ghi trong chat:

| Nhóm | Tên | Quy tắc prototype đã ghi nhận |
|---|---|---|
| Destroy | `random_removal` | Chọn đều một tập order với số lượng quy định |
| Destroy | `worst_cost_removal` | Xếp theo marginal distance saving, cộng vehicle-cost saving nếu xóa singleton route |
| Destroy | `related_removal` | Chọn anchor ngẫu nhiên rồi lấy các order gần theo distance |
| Destroy | `high_cbm_removal` | Ưu tiên order có volume lớn |
| Destroy | `tight_time_window_removal` | Ưu tiên cửa sổ hẹp |
| Repair | `random_feasible_insertion` | Chọn order và insertion khả thi bằng RNG |
| Repair | `cheapest_feasible_insertion` | Chọn insertion có delta route cost nhỏ nhất trong các lựa chọn đang xét |
| Repair | `regret_2_insertion` | Ưu tiên order có chênh lệch giữa hai insertion tốt nhất lớn |

Worst removal của prototype là heuristic xếp hạng đã ghi nhận, không phải tuyên bố tối ưu đầy đủ mọi thành phần objective. Related removal của prototype chỉ dựa vào khoảng cách, không gọi là Shaw đa yếu tố nếu chưa có TW/demand trong score.

### 8.3. Fraction sang số order

```python
count = min(n, max(1, ceil(rho * n)))
```

| n | 10% | 20% | 30% |
|---:|---:|---:|---:|
| 4 | 1 | 1 | 2 |
| 10 | 1 | 2 | 3 |
| 20 | 2 | 4 | 6 |

Hai degree IDs có thể tạo cùng count ở n nhỏ; phải log, không gọi chúng là hai mức removal hiệu dụng khác nhau. Prototype lịch sử giữ nguyên 45 IDs để trình bày pipeline, không tuyên bố nghiên cứu độ dư thừa action đã hoàn tất.

### 8.4. Action mask

Mask trong thiết kế neural chỉ loại các action không thực thi được về mặt cấu trúc. Không được thử repair trước để biết candidate tốt/xấu rồi dùng kết quả tương lai làm mask cho actor.

Mask phải thống nhất ở random warm-up, actor sampling, greedy evaluation, entropy và Bellman target. Empty support cần xử lý rõ bằng lỗi cấu hình/episode hoặc một action được định nghĩa chính thức; không âm thầm thêm action ẩn.

Không có bằng chứng action masks neural đã được nối vào routing trong code active hiện tại hoặc trong mock prototype.

## 9. GAT: từ ý tưởng end-to-end sang pretrain riêng và frozen

### 9.1. Thay đổi chiến lược học

| Thiết kế cũ S06/S08 | Thiết kế v0.3 S09 và handoff S13 |
|---|---|
| Khuyến nghị GAT học end-to-end qua SAC; pretrain là tùy chọn | GAT pretrain độc lập trước, sau đó freeze toàn bộ khi train DSAC |
| Replay ưu tiên lưu snapshot để dựng graph và truyền gradient | Có thể lưu embedding vì encoder cố định, nhưng phải gắn checkpoint/schema/normalizer nhất quán |
| Test gradient flow trong GAT từ loss tích hợp | Test gradient flow thuộc giai đoạn pretrain; giai đoạn DSAC phải kiểm tra weights GAT không đổi |
| Chưa cố định cách chia sẻ encoder | Không để optimizer SAC sở hữu/update tham số GAT |

Không tìm thấy module GAT hoặc checkpoint hợp lệ trong cây target được khảo sát. Các nội dung sau là contract thiết kế, không phải mô tả mạng đã được train.

### 9.2. Đồ thị từ incumbent hoàn chỉnh

Node gồm depot và từng order. Graph decision được dựng từ `I,S_t`, không dùng partial `P_t` làm observation cho một Repair Actor thứ hai.

Đặc trưng ứng viên từ các tài liệu:

- Node tĩnh: tọa độ, demand/capacity, earliest/latest, service time, is_depot.
- Node động: route assignment, vị trí trong route, arrival, waiting, slack, cumulative load, chi phí cạnh vào/ra.
- Edge: distance, travel time, cờ thuộc route hiện tại, hướng arc; có thể thêm dấu hiệu tương thích TW/operational theo định nghĩa rõ.
- Topology: spatial/kNN edges kết hợp directed successor arcs của incumbent; quy tắc nối depot và reverse edges phải được cố định trong schema.

Route ID không nên được đưa vào như một đại lượng có thứ tự tùy ý. Đổi numbering routes hoặc nodes mà giữ nguyên nghiệm không nên làm representation mang nghĩa khác. Pairwise TW compatibility chỉ là feature/điều kiện cục bộ, không thay thế kiểm tra timetable toàn tuyến.

### 9.3. Kiến trúc GAT chưa được khóa bằng checkpoint

S06 nêu ứng viên GATv2 2–3 lớp, 4–8 attention heads, hidden projection ví dụ 128, residual, LayerNorm, dropout và readout mean/max có thể nối depot embedding. S09 nêu 3-layer/32d chỉ là ứng viên khác.

Không ghép các con số đó thành một cấu hình “đã dùng”. Những trường còn phải xác định gồm số lớp/head, dimension, edge-feature integration, dropout, pooling, backend PyG/dense, batching và feature normalization.

### 9.4. Search features và state

\[
z_t=FrozenGAT(G(I,S_t)),\qquad s_t=[z_t\Vert\phi_t].
\]

`phi_t` có thể gồm progress `t/M`, normalized SA temperature, current/best cost tương đối S0, gap current-best, stagnation count, route count, acceptance/failure rates gần đây, previous action/reward và usage history. Danh sách cuối cùng phải được version cùng model.

Trong ablation không GAT, actor nhận handcrafted route/search features. Không coi mock selector chỉ cycling hoặc random là một actor đã sử dụng các handcrafted features này.

### 9.5. Protocol pretraining được đề xuất

1. Chia train/validation/test theo instance hoặc ngày vận hành trước khi sinh trajectories.
2. Chạy baseline đúng trên train instances để thu nhiều incumbent hoàn chỉnh và joint actions đa dạng.
3. Với mỗi `(G_t,a_t)`, thực thi destroy/repair có giới hạn.
4. Nhãn feasibility cho biết có tạo được complete feasible candidate trong budget repair hay không.
5. Chỉ khi feasible mới có nhãn `delta = F(S_t)-F(S'_t)`.
6. Auxiliary heads nhận embedding **và action encoding**; outcome phụ thuộc cả state lẫn action.
7. Loss là BCE feasibility cộng Huber improvement trên những record feasible.
8. Chọn checkpoint bằng validation instances tách biệt; không dùng test để chọn.
9. Lưu weights, normalizer, graph schema, action registry và training provenance; bỏ auxiliary heads nếu downstream không cần.
10. Freeze encoder trước SAC training.

Không gán cost số 0 cho partial/infeasible candidate để tạo regression label. Không dùng loss pretraining giảm làm bằng chứng downstream GAT–DSAC tốt hơn DSAC không GAT.

### 9.6. Điều kiện để gọi là Frozen GAT thật

- Có checkpoint đến từ training được ghi nhận và có nguồn dữ liệu.
- Loader xác minh architecture, dimension, schema, normalizer và registry tương thích.
- `eval()` khi inference; `requires_grad=False`; dùng no-grad/inference context thích hợp.
- Encoder không nằm trong optimizer SAC.
- So sánh weights/checksum trước và sau nhiều SAC update, không chỉ kiểm tra cờ `requires_grad`.
- Đảm bảo không trộn replay embedding từ checkpoint hoặc normalizer khác.
- Kiểm thử permutation invariance, batch-vs-single và deterministic eval.

Handcrafted graph statistics, random embedding hoặc random operator selector không đáp ứng các điều kiện trên.

## 10. DSAC: thuật toán đích và khoảng cách với code đang có

### 10.1. Cấu trúc toán học đích

Một actor categorical xuất `|A|` logits; hai critic xuất `|A|` giá trị Q và có target critics. Với tập joint actions hợp lệ:

\[
V_{target}(s')=\sum_{a'\in\mathcal A(s')}\pi(a'|s')
\left[\min(Q_{1,target},Q_{2,target})(s',a')-\alpha\log\pi(a'|s')\right],
\]

\[
y_t=R_t+\gamma b_t V_{target}(s_{t+1}),
\qquad L_{Q_i}=\mathbb E[(Q_i(s_t,a_t)-y_t)^2],
\]

\[
L_\pi=\mathbb E_s\sum_{a\in\mathcal A(s)}\pi(a|s)
\left[\alpha\log\pi(a|s)-\min(Q_1,Q_2)(s,a)\right].
\]

`b_t` được quyết định bởi terminal/bootstrap contract; không dùng tùy tiện `(1-done)` nếu `done` gộp hai ý nghĩa. Target expectation và entropy phải tôn trọng cùng mask, tránh NaN từ `0 * -inf`.

Các tài liệu đề xuất entropy tuning với `log_alpha`, target entropy có xét số action hợp lệ, optimizer riêng và target soft update. Đây không phải bằng chứng mọi cấu hình này đã có trong routing trainer.

### 10.2. Phần SAC đang hiện hữu

Code `sacd/agent/sacd.py` có thể tái sử dụng về cấu trúc:

- Một `CateoricalPolicy` — tên class trong mã hiện tại có cách viết này.
- `TwinnedQNetwork` chứa `Q1`, `Q2`.
- Target critics được clone và tắt gradient.
- Categorical expectation cho Bellman target.
- Actor loss dựa trên Q và entropy.
- Học `log_alpha` bằng optimizer riêng.
- Tùy chọn PER, n-step, dueling ở thư viện legacy.

Nhưng đường input và environment là image/Atari. Có các mạng này không đồng nghĩa chúng đã học chọn destroy/repair cho VRPTW.

### 10.3. Những phần chưa tương thích routing

| Vị trí | Mã hiện tại | Đích cần có |
|---|---|---|
| `train.py` | `make_pytorch_env`, mặc định `MsPacmanNoFrameskip-v4` | Routing environment và instance split |
| `sacd/env.py` | Image/Atari wrappers | `reset/step` theo một vòng ALNS |
| `model.py` | Conv2d và fully connected từ `7*7*64` | Vector actor/twin Q trên `phi` hoặc `[z||phi]` |
| `explore/exploit` | `ByteTensor(...).float()/255` | Float routing features với normalization đúng schema |
| `memory/base.py` | Trạng thái `uint8`, image scale và một `done` | Float32 hoặc snapshot contract, hai masks và terminal/truncation metadata |
| `agent/base.py` | Clip reward `[-1,1]` | Reward routing được định nghĩa và log có chủ đích |
| `agent/base.py` | `episode_steps <= max_episode_steps` | Chính xác M complete steps, kiểm tra tránh off-by-one |
| Target update | `load_state_dict` định kỳ, hard copy | Đối chiếu thiết kế Polyak/soft-update trước khi đổi |
| Save models | Lưu policy/online critic/target critic | Đủ alpha, optimizers, RNG, config, action schema, encoder ID để resume |
| Action masks | Chưa thấy routing mask được tích hợp | Structural mask xuyên suốt actor, target, entropy, replay |

Không áp migration bằng cách thay tên `env_id` đơn thuần. Đầu vào, replay, action contract, reward và bootstrapping đều cần điều chỉnh.

### 10.4. Hyperparameter hiện có không phải hyperparameter GAT–DSAC–ALNS

`SAC-ALNS/config/sacd.yaml` đang chứa cấu hình upstream:

| Tham số | Giá trị |
|---|---:|
| `num_steps` | 300000 |
| `batch_size` | 64 |
| `lr` | 0.0003 |
| `memory_size` | 300000 |
| `gamma` | 0.99 |
| `multi_step` | 1 |
| `target_entropy_ratio` | 0.98 |
| `start_steps` | 20000 |
| `update_interval` | 4 |
| `target_update_interval` | 8000 |
| `num_eval_steps` | 10000 |
| `max_episode_steps` | 27000 |
| `use_per`, `dueling_net` | False, False |

Không dùng `num_steps=300000` để báo rằng DSAC routing đã train 300.000 bước. `requirements.txt` hiện pin NumPy 1.17.3 và Torch 1.7.0; chưa thực hiện kiểm tra môi trường sạch cho kiến trúc routing mới trong lượt này. Không có cài đặt dependency hoặc training nào được tiến hành khi lập tài liệu.

## 11. Audit mã ALNS đang tồn tại ngày 02/12/2026

### 11.1. Hiện trạng so với tuyên bố tích hợp v0.3

| File | Changelog mô tả đã có | Quan sát hiện tại |
|---|---|---|
| `alns/ALNS.py` | Instance/config engine, step preselected joint action, failure/reward/cooling | Generic `iterate(initial_solution, op_select, accept, stop)`; chọn `d_idx,r_idx`; không thấy step contract v0.3 |
| `alns/vrp/solution.py` | Immutable records, validator complete/partial, shared weighted objective | `CvrpState`, `CvrptwState`; route-level checks và arc-cost objective |
| `alns/vrp/runner.py` | Self-contained revised runner | Vẫn `from core import LightLogger, format_vrptw_routes`; không có local `SAC-ALNS/core` |
| `alns/vrp/initial.py` | Bounded construction | Vòng `while unvisited` chưa có no-progress failure rõ |
| `alns/vrp/destroyopt.py` | Degree/count từ action | Degree được operator xác định nội bộ theo legacy params |
| `alns/vrp/repairopt.py` | Fleet-safe repair, explicit failure | Các nhánh có thể mở singleton route khi chèn thất bại; chưa thấy contract fleet/independent complete check như v0.3 |
| `SimulatedAnnealing.py` | Acceptance riêng, cooling riêng | Cooling còn nằm trong `__call__` |
| `alns/alns4ppo.py` | Retired policy-controlled acceptance | Class `ALNS4PPO` với tham số `accept` vẫn có implementation |
| `run_baseline_v03.py` | Runner active | Không ở vị trí active; có bản archive |
| `tests/test_baseline_v03.py` | Bộ test active | Không thấy `.py` ở vị trí active; archive còn test source, thư mục active còn cache |

Đây là **không khớp giữa hồ sơ lịch sử và snapshot hiện tại**. Không sửa lại lịch sử để phủ nhận những gì đã ghi; cũng không dùng lịch sử để bỏ qua nội dung code đang có.

### 11.2. Validator hiện tại không kiểm tra complete coverage

`CvrptwState.is_feasible(data)` chỉ lặp qua từng route và gọi `_check_route_feasibility`. Không kiểm tra mọi order xuất hiện đúng một lần trong toàn bộ nghiệm. Vì vậy nghiệm thiếu hoặc trùng đơn có thể trả `True` nếu route-level capacity/time vẫn hợp lệ.

Đã thực hiện kiểm tra nhỏ trực tiếp trên file `solution.py`, bằng standard-library import, với hai đơn hàng 1 và 2:

```python
data = {
    'capacity': 10,
    'demand': [0, 1, 1],
    'travel_times': [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
    'time_windows': [[0, 100], [0, 100], [0, 100]],
    'service_times': [0, 0, 0],
}
```

| Case | Routes | `is_feasible` thực tế | Objective thực tế | Đúng theo complete-solution contract? |
|---|---|---|---:|---|
| Không giao đơn nào | `[]` | True | 0 | Không |
| Thiếu order 2 | `[[1]]` | True | 2 | Không |
| Trùng order 1, thiếu order 2 | `[[1,1]]` | True | 2 | Không |

Đây là **ba kiểm tra thực thi hiện tại**, không phải 14 test của baseline v0.3 và không phải 6 test của prototype lịch sử. Các con số 0 và 2 là arc-cost của fixture audit nhỏ, không phải kết quả benchmark.

### 11.3. Các thiếu sót khác quan sát được bằng đọc mã

- Không có full validation gate độc lập trong generic `ALNS.iterate` trước `_eval_cand` như contract đích yêu cầu. Operators có thể kiểm tra cục bộ, nhưng điều đó không thay thế complete validator.
- `CvrptwState` chưa chứa vehicle identity và departure policy tường minh theo spec.
- Feasibility dùng `current_time=0` và depot latest window; chưa phải profile departure 06:00/08:00 và duration/overtime rõ ràng.
- `CvrptwState.objective` không từ chối incomplete routes/unassigned trước tính cost.
- `nearest_neighbor_tw` có thể không giảm `unvisited` trong một outer-loop iteration nếu không có đơn khả thi từ depot; chưa có bounded failure để ngăn no-progress loop.
- Repair còn dùng Python global `random` trong một số nhánh; chỉ seed NumPy RNG chưa đủ bảo đảm mọi nhánh tái lập.
- `SA.__call__` luôn giảm nhiệt khi được gọi. Nếu thêm repair-failure skip SA mà giữ cooling ở đây, failure có thể không cool; cần tách acceptance và cooling ở engine mới.
- `ALNS4PPO.reset_opt` tạo RNG mới bằng `default_rng()` không seed được truyền vào trong lời gọi đó.

Các điểm trên là phát hiện static, ngoại trừ ba case coverage đã chạy. Chưa chạy mô phỏng lỗi vô hạn, chưa thực hiện benchmark hiệu năng và chưa kết luận toàn bộ thư viện legacy không chạy được trong mọi môi trường.

### 11.4. Archive không tương đương một bản chạy độc lập

Archive runner/test import `Policy`, `Route`, `Solution`, `load_instance`, `Config`, `step`, `run` từ package `alns`. Các symbol này không khớp với API legacy hiện tại đã đọc. Dataset `Data/synthetic_v03` được các test/runner nhắc đến cũng không tìm thấy.

Vì vậy không thể bảo đảm việc copy riêng `run_baseline_v03.py` trở lại sẽ khôi phục mốc v0.3. Cần cả source snapshot đúng phiên bản, config, dataset và kết quả/provenance phù hợp. Cache `.pyc` không được xem là source hoặc bằng chứng một bộ test vừa pass.

## 12. Các mốc implementation và kết quả lịch sử

### 12.1. Baseline v0.3 theo changelog ngày 04/11

**Nguồn:** S11; đây là kết quả được ghi trong tài liệu lịch sử, không vừa được tái tính ngày 02/12.

Changelog ghi hai bước:

1. Baseline độc lập dưới `baseline_v03/` để làm rõ domain/engine.
2. Theo điều chỉnh phạm vi, chuyển implementation vào các file `SAC-ALNS/alns/` đang có; lưu bản trước tích hợp ở `docs/archive/alns_before_v03_integration/`.

Các hành vi được changelog ghi nhận: immutable records, exact complete/partial coverage, vehicle identity, one trip/vehicle, CBM/TW/waiting/service, hard-cap/overtime policy, bounded repair, SA chỉ cho feasible candidate, old-best reward, cooling đúng một lần và deterministic RNG.

Profile archived:

| Tham số | Giá trị lịch sử |
|---|---|
| Objective | 100×vehicles + 1×distance + 0,1×overtime |
| Departure mẫu | 08:00 |
| Degree counts | `[1,2,4]` |
| Destroy × repair | 3 × 2 |
| Repair attempts | 3 |
| Initial construction attempts | 20 |
| SA temperature/cooling/minimum | 20 / 0,99 / 0,001 |
| Roulette decay | 0,8 |
| Outcome scores | `[8,4,2,0.5,0.1]`, gồm outcome failure |
| Best bonus / failure penalty | 1 / 1 |
| Budget | 300 iterations/run |
| Algorithm seeds | 0, 1, 2 |

Changelog ghi **14 test pass**, **12 lượt ×300 =3.600 vòng**, gồm fixture 4 đơn và ba instance 18 đơn. Fixture manual có hai xe, load 9/9 CBM, distance 8 đơn vị Manhattan, return minute 580 (09:40), overtime 0 và objective 208 theo profile đó.

| Instance | Seed | Initial objective | Best objective | Xe best | Distance best |
|---|---:|---:|---:|---:|---:|
| sample18_101 | 0 | 516 | 506 | 4 | 106 |
| sample18_101 | 1 | 518 | 502 | 4 | 102 |
| sample18_101 | 2 | 514 | 502 | 4 | 102 |
| sample18_202 | 0 | 526 | 508 | 4 | 108 |
| sample18_202 | 1 | 526 | 502 | 4 | 102 |
| sample18_202 | 2 | 526 | 508 | 4 | 108 |
| sample18_303 | 0 | 504 | 486 | 4 | 86 |
| sample18_303 | 1 | 498 | 482 | 4 | 82 |
| sample18_303 | 2 | 506 | 490 | 4 | 90 |

Nguồn ghi mọi best solution valid, overtime và repair failures quan sát bằng 0 trên các mẫu lỏng; nhánh failure/overtime được test có kiểm soát. Runtime khoảng 0,65–0,77 giây được ghi là smoke timing gồm initialization/search, không gồm JSON writing hoặc GAT inference. Không dùng các timing lịch sử này làm benchmark neural.

**Tình trạng ngày 02/12:** không tìm thấy dataset synthetic_v03, trace JSON, summary CSV, audit file hoặc source active tương ứng. Do đó bảng trên chỉ bảo tồn nội dung S11, không nâng thành kết quả hiện hành đã xác nhận lại.

### 12.2. Prototype so sánh ba pipeline theo handoff ngày 05/11

**Nguồn:** S13 và các thao tác/kết quả trong S14. Handoff cho phép hoàn tất chỉ chế độ illustrative; không bắt buộc giả tạo training.

Trong lịch sử chat đã ghi nhận tạo thư mục riêng `prototype_423/` với:

```text
prototype_423/
  config/synthetic_test_config_v0.5.json  # reconstructed defaults, không phải JSON gốc
  src/instance_generator.py
  src/routing_core.py
  src/alns_engine.py
  src/controllers.py
  src/experiment.py
  src/plotting.py
  tests/test_prototype.py
  run_report.py
  validate_outputs.py
  README.md
  requirements.txt
  KET_QUA_CHAY_THU.md
  outputs/
    figures/
    results/
    report/section_4_2_3_draft.md
    instances/
    runs/
    manifest.json
    acceptance_checks.json
  prototype_423_delivery.zip
```

**Cây trên mô tả artifact lịch sử; không phải danh sách file đang tồn tại.**

Profile được triển khai trong lượt đó theo lịch sử code/tool output:

| Mục | Giá trị |
|---|---|
| Mode | `illustrative` |
| n | 4, 10, 20 |
| Data seeds | 42–51, 10 seed |
| Algorithm seed | `100000 + data_seed` |
| Methods | `alns`, `dsac_alns`, `gat_dsac_alns` |
| Fleet | m=n, homogeneous 12 CBM |
| Order volume | Uniform(1,3) CBM |
| Depot | (0,0) synthetic km |
| Coordinates | x,y độc lập Uniform(0,30) km; giả định do thiếu JSON gốc |
| Distance/time | Euclidean, speed 30 km/h, lưu riêng hai ma trận |
| Service | 20 phút/order |
| Windows | Width Uniform(60,180), tạo quanh reference singleton arrival |
| Window placement | Reference arrival ở vị trí 15%–55% chiều rộng; earliest được chặn không trước departure |
| S0 | Một singleton route khả thi cho mỗi order, dùng giống nhau giữa methods |
| Departure | 360 phút =06:00 |
| Soft/hard duration | 480/720 phút; cùng ngày trước minute 1440 |
| Objective | 100/1/0,5 |
| Budget | 100 complete ALNS iterations/run |
| SA | Initial T=25, cooling=0,97; giả định shared |
| Portfolio | 5×3×3=45 action IDs |
| Representative | Seed đầu tiên 42, chọn trước khi xem ranking |
| RNG | Bốn child streams tách selector/destroy/repair/SA |
| Runtime column | Để trống; không benchmark neural inference |

### 12.3. Ba selector thực sự dùng trong prototype lịch sử

| Reporting label | Implementation được ghi nhận | Training status |
|---|---|---|
| Classical ALNS | Adaptive roulette trên 45 **joint-action weights**; reaction 0,2; scores 8 new best /4 current improvement /2 accepted /1 other | Heuristic baseline |
| DSAC–ALNS | `MockDSACSelector`: cycle `action_id=(t-1)%45` với log vòng 1…M | `UNTRAINED_SCRIPTED_SELECTOR` |
| GAT–DSAC–ALNS | `MockGATDSACSelector`: chọn đều action ID 0…44 | `UNTRAINED_SCRIPTED_SELECTOR;NO_PRETRAINED_GAT_CHECKPOINT` |

Hai scripts không có actor network, không tính handcrafted neural state, không encode graph, không replay learning và không gradient update. GAT mock là tên cột/pipeline cần trình bày, không phải một GAT giả được gọi là pretrained.

Các selector được đặt quy tắc trước khi đánh giá; không điều chỉnh để ép thứ tự GAT > DSAC > ALNS. Engine chung thực thi destroy/repair/feasibility/SA, vì vậy metric lịch sử được tính từ routes thực sự hợp lệ chứ không phải placeholder arrays.

Khác biệt với spec đầy đủ: prototype không có RL transition buffer thực sự, không học reward, không structural neural action mask, không bounded retry `R_max` đầy đủ như baseline spec; mỗi vòng dùng một repair routine có thể trả failure. Log state transition không đồng nghĩa replay buffer đã được dùng để học.

### 12.4. Kết quả n=10 được ghi trong lịch sử chat

**Bảng minh họa synthetic — mock chưa train, không phải trained-model benchmark; chưa tái đọc được raw artifacts trong đợt 02/12.**

| Metric | Classical ALNS | DSAC–ALNS mock | GAT–DSAC–ALNS mock |
|---|---:|---:|---:|
| Mean F(S_best) ± sample SD | 484,72 ±57,41 | 493,31 ±71,69 | 484,47 ±56,00 |
| Mean vehicles | 2,90 | 3,00 | 2,90 |
| Mean total distance (km) | 194,72 | 193,31 | 194,47 |
| Mean overtime (min) | 0,00 | 0,00 | 0,00 |
| Feasibility rate (%) | 100,00 | 100,00 | 100,00 |
| Descriptive improvement vs ALNS (%) | Baseline | −1,77 | +0,05 |
| Runs | 10 | 10 | 10 |

SD là sample SD, `ddof=1`. Công thức improvement:

\[
100\times\frac{mean(F_{ALNS})-mean(F_{method})}{mean(F_{ALNS})}.
\]

Các tỷ lệ trên lấy từ bản tổng hợp trong lịch sử, tính từ giá trị chưa làm tròn khi đó; không tái tính phần trăm từ ba mean đã làm tròn rồi coi là khớp chính xác tuyệt đối. Mean cost spread bao gồm độ khó instance và search randomness, không phải độ biến động policy trên một instance cố định.

Representative seed 42, n=10 được ghi: ALNS 3 xe, distance 209,74 km, F=509,74; cả hai mock 3 xe, distance 195,32 km, F=495,32. Không chọn lại representative để tạo hình đẹp hơn về ranking.

Không tự phục dựng summary n=4/n=20 bằng số suy đoán. Chat ghi các size này đã chạy, nhưng hiện không có bảng gốc để tổng hợp lại đầy đủ ở độ chính xác cần thiết.

### 12.5. Kiểm tra và artifact đã được ghi nhận ở mốc prototype

Theo S14:

- 90 lượt =3 methods ×10 seeds ×3 sizes, mỗi lượt 100 vòng; 9.000 vòng được audit.
- Sáu nhóm unit tests pass: generator/reproducibility; coverage/structure/capacity/TW; waiting/service/overtime/hard caps; 45 actions/repair; iteration invariants; failed-repair skip-SA và cooling.
- Audit đọc lại saved instances/runs/CSV, kiểm tra objective components, candidate/current/best, SA probability, pairing, summary và tái chạy representative n10 cho cả ba methods.
- Observed đủ 45 action IDs; final best solutions hợp lệ trong tập chạy.
- `--mode empirical` cố ý dừng bằng lỗi rõ; không fallback mock dưới nhãn empirical.
- Xuất 9 loại chart theo 3 sizes, mỗi chart có PNG 300 dpi và SVG: routes, boxplot, best-so-far.
- Xuất raw CSV, summary CSV/Markdown, paired differences, full route schedules/transitions, manifest và section 4.2.3 academic English.
- Có lỗi encoding khi in đường dẫn tiếng Việt sau khi tính xong; đã sửa stdout/stderr UTF-8 và chạy lại. Lần cuối run và audit được ghi exit code 0.
- ZIP được ghi có 170 file, khoảng 3,81 MB và kiểm tra archive thành công tại thời điểm tạo.

**Trạng thái artifact ngày 02/12:** không thấy `prototype_423/` trong workspace; tìm kiếm filename ở thesis/Downloads không tìm thấy `run_report.py`, `KET_QUA_CHAY_THU.md` hoặc ZIP 423 tương ứng. Không kết luận file đã bị xóa vĩnh viễn. Chưa thể cung cấp đường dẫn đang hoạt động tới các artifact lịch sử hoặc khẳng định mọi kiểm thử vẫn pass với filesystem hiện nay.

## 13. Dữ liệu: đã có gì và chưa làm gì

### 13.1. File dữ liệu thực nhìn thấy trong workspace

`Data/Master Data/` có các workbook:

- `Customer Location.xlsx`.
- `Customer Location - Bo sung dia chi.xlsx`.
- `Customer Location - Backup.xlsx`.
- `Schedule master.xlsx`.

`Data/Transcational Data/` có tám Daily Outbound Report cho các ngày 17, 18, 19, 21, 22, 23, 24, 25/09/2026. Tên thư mục thực tế là `Transcational Data`; không đổi tên trong lượt tổng hợp.

Lượt này chỉ kiểm tra sự hiện diện, **không đọc sheet/column, không làm sạch, không chuyển đổi và không xác nhận các workbook đã đáp ứng schema routing**. Không báo số order, tỷ lệ thiếu địa chỉ, phân phối CBM hoặc road distances khi chưa phân tích file.

### 13.2. Schema đích

`order_id`, `customer_location_id`, tọa độ/địa chỉ đã xác minh, `demand_cbm`, earliest/latest service start, `service_minutes`, ngày vận hành; thêm depot, vehicle IDs/capacities và compatibility nếu có trong scope.

Cần ghi rõ:

- Đơn vị, timezone và mốc phút.
- Khoảng cách và thời gian đi có nguồn riêng, có hướng khi cần.
- Ý nghĩa volume, service và vehicle availability.
- Loading/LIFO data nếu tuyên bố kiểm tra LIFO.
- Source provenance và nguyên tắc không overwrite workbook gốc.

### 13.3. Phân tách dữ liệu và leakage

Train/validation/test phải chia theo instance hoặc operating day **trước** khi sinh trajectories và fit normalizer. Các snapshot từ cùng một instance không được rải sang nhiều split rồi gọi là held-out instance evaluation.

Changelog v0.3 đã ghi nominal test split của sample bị xem trong smoke run. Vì vậy cần holdout mới chưa dùng để điều chỉnh implementation khi muốn kết luận generalization.

Demo 42–51 không có training; pairing là để so sánh các scripts trên cùng instance. Không gọi 10 seed minh họa đó là test set chứng minh pretrained-GAT generalization.

## 14. Giao thức so sánh và mức bằng chứng mới

### 14.1. Ba nhóm so sánh bắt buộc trong handoff

| Method | Ý nghĩa nghiên cứu khi có model thật | Điều phải giữ chung |
|---|---|---|
| Classical ALNS | Baseline adaptive roulette | Instance, S0, operators, degree set, constraints, F, SA, budget |
| DSAC–ALNS | Ablation không GAT | Cùng ALNS engine; actor học từ handcrafted state |
| GAT–DSAC–ALNS | Đánh giá đóng góp graph representation | Cùng DSAC interface; GAT pretrained/frozen có nguồn rõ |

Random selection có thể là baseline bổ sung để debug hoặc đánh giá, nhưng không thay thế một DSAC actor thật trong bảng empirical.

### 14.2. Illustrative và empirical

**Illustrative:** được phép mock selectors, phải dán nhãn ở figures, CSV metadata, tables và prose. Có thể dùng routes thật và recompute metrics. Nếu dùng metric placeholder arrays thì phải đánh dấu riêng `MOCK_NUMBERS`; prototype trong lịch sử đã chọn route-derived metrics.

**Empirical:** phải có valid learned actor cho cả hai phương pháp neural, pretrained frozen GAT và normalizer cho nhánh GAT, cùng đầy đủ evaluation traces. Thiếu hoặc incompatible checkpoint phải báo lỗi, không âm thầm dùng random policy.

Việc không có checkpoint không khiến illustrative bị vô giá trị: nó có thể kiểm tra reporting/search infrastructure. Nhưng nó không chứng minh SAC hội tụ hoặc GAT hữu ích.

### 14.3. Chỉ số cần báo

- Số xe dùng, tổng distance, overtime, từng cost component và F(S_best).
- Feasibility rate, failed-repair count, iterations completed, iteration-to-best.
- Best-so-far theo iterations; incumbent trace riêng nếu cần.
- Số independent instances và số algorithm seeds/instance.
- Paired differences, mean và sample SD; thống kê suy luận chỉ khi protocol hỗ trợ.
- Runtime có định nghĩa rõ; model inference phải gồm graph construction/encoding nếu so sánh end-to-end.
- Training compute và inference/search compute phải tách riêng.
- Checkpoint IDs, split IDs, config/source hashes và schema versions.

Không lấy một observation nhân bản thành boxplot. Không gọi chênh lệch +0,05% của mock là có ý nghĩa thống kê. Không ép ranking hoặc bắt buộc GAT phải tốt hơn để coi prototype đúng.

### 14.4. Thay đổi cách diễn đạt trong luận văn

| Cách nói cần tránh | Cách diễn đạt phù hợp với bằng chứng hiện có |
|---|---|
| “DSAC tốt hơn PPO/DQN” | DSAC được chọn để nghiên cứu finite discrete actions, entropy và replay; hiệu quả cần đánh giá |
| “ALNS là static” | Classical ALNS thích nghi qua lịch sử operator scores; dự án nghiên cứu state-conditioned control |
| “GAT bảo đảm feasibility” | GAT cung cấp representation; deterministic validator kiểm tra constraints |
| “100% mọi candidate được sinh đều khả thi” | Chỉ complete candidates vượt validator mới đủ điều kiện acceptance |
| “Đã train Frozen GAT” | Mới đặc tả protocol; chưa tìm thấy checkpoint/log chứng minh training |
| “Đã tiết kiệm chi phí cho doanh nghiệp” | Demo dùng normalized synthetic units, chưa xác minh business savings |
| “Đường best-cost giảm nghĩa là SAC hội tụ” | Đó là tiến trình search của một run; không phải neural learning convergence |
| “Prototype 90 lượt hiện chạy được từ repo” | Lịch sử chat ghi đã chạy; artifact hiện chưa có để tái chạy |

Các nhận định literature trong ghi chú là nội dung nguồn dự án. Lượt này không mở/kiểm chứng lại bài báo bên ngoài và không dùng chúng làm bằng chứng độc lập rằng tổ hợp frozen GAT + joint SAC đã được xác nhận trong literature.

## 15. Ma trận hoàn thành hiện tại

| Hạng mục | Thiết kế | Bằng chứng lịch sử | Snapshot hiện tại / kết luận |
|---|---|---|---|
| FMCG order integrity | Đã mô tả rõ | v0.3/demo ghi có validator | Validator legacy bỏ lọt thiếu/trùng đơn trong audit nhỏ |
| CBM/TW route-level | Có | Có trong baseline/demo lịch sử | Có route-level code; chưa đại diện đầy đủ complete contract |
| Weighted objective + overtime | Có | Baseline 100/1/0,1; demo 100/1/0,5 | Active objective còn arc-cost |
| One-trip/fleet identity | Có trong baseline spec | Changelog ghi đã làm | Không thấy API active tương ứng |
| LIFO/loading state | Có yêu cầu trong ghi chú | Không có bằng chứng triển khai trong các run nêu ở đây | Chưa xác minh |
| Bounded repair/full pre-SA gate | Có | Changelog và mock prototype có mức triển khai khác nhau | Active engine chưa có contract đầy đủ |
| 45 joint actions | Handoff chốt cho demo | Chat ghi đủ 45 | Active runner legacy không phải joint-degree interface |
| Single-phase routing RL environment | Có | Mock engine mô phỏng search transitions | Chưa tìm thấy môi trường DSAC routing được nối hoàn chỉnh |
| DSAC networks | Có công thức | Upstream SAC có code | Có CNN Atari, chưa chứng minh routing actor |
| Handcrafted-state DSAC training | Có | Không có log trained model | Chưa xác minh / chưa tìm thấy |
| GraphBuilder/normalizer | Có schema dự kiến | Mock prototype không có GAT thật | Chưa tìm thấy target modules |
| GAT pretraining | Có protocol | Không có checkpoint/validation report | Chưa chứng minh |
| Frozen-GAT SAC integration | Có | Không có empirical evidence | Chưa chứng minh |
| Routing replay/masks/bootstrap | Có contract | Không phải chức năng của mock selectors | Chưa tích hợp đầy đủ trong active code |
| Ba phương pháp empirical | Có protocol | Chỉ có illustrative scripts | Chưa thực hiện theo bằng chứng hiện có |
| Report prototype 4.2.3 | Có handoff | Chat ghi đã xuất | Artifact hiện chưa tìm thấy |
| Dữ liệu thực | Workbook tồn tại | Không dùng trong demo kể trên | Chưa audit schema/calibration ở lượt này |

Không gán một tỷ lệ “% hoàn thành toàn mô hình” vì chưa có trọng số công việc và tiêu chí được thống nhất. Bảng trạng thái cụ thể đáng tin cậy hơn một con số tổng hợp tùy ý.

## 16. Các quyết định còn mở hoặc cần đồng bộ

| ID tổng hợp | Vấn đề | Điều đã biết | Việc cần xác nhận / hậu quả |
|---|---|---|---|
| U01 | Lexicographic hay weighted sum cho thesis cuối | Demo khóa weighted sum; ghi chú cũ lexicographic | Thống nhất các chương và F dùng trong search/reward |
| U02 | Hệ số objective nghiệp vụ | Các số hiện có là synthetic | Cần nguồn chi phí và đơn vị thực nếu báo savings |
| U03 | LIFO | Có yêu cầu và reverse-loading idea | Chốt loading flexibility, state, validator và test |
| U04 | 20 phút service | Handoff chọn per order | Chốt per stop/per order và depot loading cho real data |
| U05 | Depot 24/7 hay same-day | v0.3 và handoff khác profile | Không áp lẫn ràng buộc calendar-day |
| U06 | Một trip hay nhiều trip/xe | Prototype dùng one-trip | Multi-trip đòi scheduling riêng |
| U07 | Homogeneous/heterogeneous fleet | Demo 12 CBM đồng nhất | Chốt fleet schema, vehicle availability và compatibility |
| U08 | Hard cap/soft overtime | 480/720 là scenario | Cần justification nghiệp vụ, không phải quy định pháp lý đã xác minh |
| U09 | Authoritative full draft v0.4 | Chỉ được handoff dẫn chiếu | Cần bản gốc để đối chiếu equations/pseudocode |
| U10 | Config v0.5 gốc | Chưa tìm thấy | Đối chiếu region_max_km và các defaults đã tái dựng |
| U11 | Portfolio nghiên cứu | Có nhiều portfolio 18/45/legacy | Chốt registry và degree semantics trước checkpoint training |
| U12 | R_max và retry randomization | Spec có bounded retry; demo đơn giản hơn | Chốt đồng nhất giữa baseline và neural methods |
| U13 | Horizon/bootstrap | Tài liệu cũ và spec có cách phân loại khác | Ghi rõ finite-horizon hay continuing-task contract |
| U14 | GAT architecture/backend | Có nhiều ứng viên, chưa checkpoint | Chốt feature dimensions, heads/layers, pooling và edge handling |
| U15 | GAT pretraining targets | BCE + feasible-only Huber là đề xuất | Thu corpus đa dạng, có failures; validation report và ablation |
| U16 | Feature normalization | Phải tránh leakage | Freeze train-fitted normalizer, version và kiểm tra finite values |
| U17 | State sufficiency | Embedding + summary là observation nén | Không tự bảo đảm Markov; nghiên cứu ablation/context |
| U18 | Runtime/dependency stack | Active code legacy; demo từng chạy Python 3.13 | Chốt môi trường mới và kiểm tra import/clean install |
| U19 | Khôi phục source/artifacts | Docs/chat và active tree không khớp | Tìm đúng snapshot, không ghép tùy tiện archive với legacy |
| U20 | Held-out empirical protocol | Demo không phải empirical | Chia dataset mới, repeated algorithm seeds và budget phù hợp |

Các ID Uxx được tạo để quản lý trong bản tổng hợp này; không sửa hoặc giả định đã đóng các ADR D-01…D-10 của tài liệu cũ.

## 17. Kiểm thử cần có trước khi nâng mức tuyên bố

### 17.1. Đối chiếu T01–T17 của spec v0.3

| Test | Nội dung | Bằng chứng có thể nói hiện nay |
|---|---|---|
| T01 | Fixture timetable/load/distance | Changelog ghi đã pass; chưa rerun vì thiếu đúng artifacts |
| T02 | Missing/duplicate/invalid orders | Code active vừa bị chứng minh bỏ lọt ba case coverage; cần sửa/test lại |
| T03 | Partial pool accounting | Đã đặc tả; changelog ghi test; chưa có active validator tương ứng |
| T04 | Capacity rejection | Có route-level logic; cần suite chuẩn của engine đích |
| T05 | Waiting | Có logic legacy; historical suites ghi đã test |
| T06 | Late service rejection | Có logic route-level; cần đủ complete cases |
| T07 | Hard duration cap | Contract có; active code không tương ứng đầy đủ |
| T08 | Soft overtime | Historical tests ghi có; active objective chưa có component |
| T09 | Repair failure, rollback, skip SA | Historical suites ghi có; cần engine active đúng phiên bản |
| T10 | SA branches và realized reward | Spec rõ; neural reward integration chưa có bằng chứng |
| T11 | Cả destroy/repair chọn trước partial | Mock history làm joint action; chưa có trained routing actor |
| T12 | M vòng =M replay entries | Mock có M trace records, không thay thế replay integration test |
| T13 | GAT weights không đổi sau SAC updates | Chưa có integration/checkpoint để kiểm tra |
| T14 | Graph permutation invariance | Chưa có GraphBuilder/GAT active để kiểm tra |
| T15 | Bijective action ID và legal masks | Mock history ghi encode/decode 45; neural masks còn thiếu |
| T16 | Split isolation | Có protocol; chưa có corpus/model empirical phù hợp |
| T17 | Terminal/truncation/bootstrap | Còn quyết định scope cần chốt và test số học |

### 17.2. Những test bổ sung thực dụng

- Empty solution không hợp lệ nếu n>0; duplicate order giữa routes và trong route đều bị chặn.
- Invalid IDs, depot ở giữa customer sequence, duplicate vehicle assignment và vượt fleet được phát hiện.
- Objective từ route sequence khớp components, không đánh giá incomplete plan.
- No-progress initialization kết thúc bằng construction failure rõ; không diễn giải heuristic failure là chứng minh instance vô nghiệm.
- Accepted/rejected/failed iteration đều giữ incumbent hoàn chỉnh hợp lệ và cooling đúng một lần.
- Actor/critic/replay registry round-trip và mask consistency, kể cả legal support rất nhỏ.
- Replay wraparound giữ alignment của mọi trường; float features không bị ép uint8.
- Frozen encoder/normalizer identity thống nhất toàn replay.
- Không rò rỉ split khi fit normalizer hoặc chọn GAT checkpoint.
- Checkpoint resume khôi phục alpha/optimizer/RNG/config đủ để kiểm tra tái lập theo mức đã cam kết.
- CSV/figure/report được sinh từ cùng route-derived source, không sửa tay metric để cải thiện ranking.

## 18. Thứ tự công việc để đạt empirical model thật

Đây là **đề xuất tiếp nối**, không phải các việc đã được thực thi khi viết tài liệu này.

### Giai đoạn 1 — Khôi phục và chốt nguồn

Tìm lại full draft v0.4, notation, data subsection/config gốc và source snapshot của baseline/prototype. So sánh hashes khi có manifest. Chọn một implementation routing được quản lý phiên bản; không đưa lẫn file từ các API khác nhau vào cùng package mà không review.

**Điều kiện qua bước:** biết rõ source nào active, profile nào authoritative và dữ liệu nào có thể tái lập.

### Giai đoạn 2 — Routing engine đúng và baseline thống nhất

Hoàn thiện immutable instance/schema, complete/partial validator, objective, bounded initialization, fleet-safe repair, pre-SA gate, failure rollback và once-only cooling. Chốt LIFO có nằm trong scope empirical hay được loại ra công khai.

**Điều kiện qua bước:** toàn bộ domain/step tests pass; baseline chạy từ clean config, có routes/logs/manifest để audit độc lập.

### Giai đoạn 3 — DSAC không GAT

Thay Atari interface bằng routing environment; vector actor/twin critics; float replay; joint action registry; masks; reward và termination/bootstrap. Chạy numerical tests rồi mới training.

**Điều kiện qua bước:** có actor checkpoint học trên routing, logs và evaluation trên instances tách biệt; không chỉ có class SAC upstream.

### Giai đoạn 4 — Graph corpus và GAT pretraining

Tạo diverse complete-state/action records từ train split, bao gồm repair failures hợp lý. Fit normalizer trên train, train action-conditioned auxiliary heads, validate và lưu checkpoint đầy đủ provenance.

**Điều kiện qua bước:** graph tests pass, auxiliary validation có log, checkpoint/normalizer có thể load và được xác minh schema.

### Giai đoạn 5 — Frozen-GAT DSAC

Đưa `[z||phi]` vào cùng DSAC interface, freeze encoder; kiểm tra gradients/weights và replay identity. Không thay operators/objective/budget để ưu ái nhánh GAT.

**Điều kiện qua bước:** có learned actor của nhánh GAT và kiểm tra weights GAT không đổi trong SAC training.

### Giai đoạn 6 — Evaluation và cập nhật luận văn

Đánh giá ba methods trên held-out paired instances, nhiều search seeds, cùng starts/operators/objective/SA/budget. Báo cả chất lượng và overhead. Nếu kết quả âm/không rõ, vẫn báo trung thực.

**Điều kiện qua bước:** mọi số trong bảng/hình được truy về raw runs, checkpoint và config; phân biệt descriptive result với inference thống kê.

## 19. Các mở rộng chưa thuộc mô hình đích hiện tại

Theo S15 và các ghi chú cũ, đã có ý tưởng:

- Multi-objective RL với reward vector/Pareto thay vì một scalar objective.
- Thêm action điều chỉnh SA temperature/acceptance threshold.
- Dynamic/stochastic VRPTW, hủy/chèn đơn và rerouting khi xe đang chạy.
- Multi-trip scheduling, heterogeneous fleet hoặc ràng buộc tải/xếp hàng phong phú hơn.
- Joint/factorized action ablation, trainable encoder end-to-end, PER/n-step/dueling nâng cao.

Các hướng đó không tự được đưa vào architecture v0.3/handoff. Đặc biệt, mở rộng policy điều khiển SA sẽ thay đổi ranh giới trách nhiệm mà thiết kế hiện tại đã đặt ra; phải là một phiên bản/ablation mới. MORL cũng không biến order integrity hard constraint thành phần reward có thể bỏ qua.

## 20. Hướng dẫn diễn giải lại kết quả và lệnh lịch sử

Các lệnh dưới đây được ghi để bảo tồn cách tái lập từng mốc, **không tuyên bố chạy được ngay từ workspace hiện tại**.

Baseline v0.3 từng được changelog ghi chạy từ target project:

```powershell
python -m unittest discover -s tests -p test_baseline_v03.py -v
python run_baseline_v03.py --iterations 300 --seeds 0 1 2
```

Prototype 4.2.3 từng được chạy từ thư mục `prototype_423`:

```powershell
python -m unittest discover -s tests -v
python run_report.py --mode illustrative --sizes 4 10 20 --seeds 42 43 44 45 46 47 48 49 50 51 --iterations 100 --out outputs
python validate_outputs.py outputs
```

Chỉ dùng lại khi đúng source/config/data đã được khôi phục. Không chạy `SAC-ALNS/train.py` mặc định rồi gọi kết quả là DSAC routing: entry point hiện tại khởi tạo Atari.

## 21. Dấu vết kiểm chứng của lần tổng hợp ngày 02/12

### 21.1. Git snapshot

- Commit được quan sát: `5fd7054`, `upload 1`, ngày commit hiển thị 25/09/2026 +0700.
- Trước khi thêm file tổng hợp, `git status --short` hiển thị thay đổi ở `.vscode/settings.json`, `SAC-ALNS/alns/ALNS.py`; `Data/` và `docs/` là untracked.
- Diff `ALNS.py` so với commit chủ yếu là bỏ docstring/comment/blank lines và sửa chú thích `@property`; không cho thấy migration engine v0.3 như changelog mô tả.
- Các thay đổi sẵn có không bị ghi đè trong đợt lập tài liệu này.

### 21.2. SHA-256 các file trọng yếu đã đọc

Các hash dưới đây gắn phát hiện hiện trạng với đúng nội dung file, không phải hash của bản prototype lịch sử đã mất khỏi vị trí cũ.

| File | SHA-256 |
|---|---|
| `SAC-ALNS/alns/ALNS.py` | `44d9fba3716a6939fcee970fb4b67c6bfbd18566f5becb7072bf8c7a397959d2` |
| `SAC-ALNS/alns/vrp/solution.py` | `77aae9261dd8332422f5f563079786b5c4751c9597f29238a8312488f322921f` |
| `SAC-ALNS/train.py` | `51ce94edd3194f039ca5b7e71ced720f042d0654b2e33b4931aed370a2bd79c5` |
| `SAC-ALNS/sacd/model.py` | `ad5570fad97397f0897eaad717bf91f14deaca5896bf6f93e50d62c1cbef95ed` |
| `SAC-ALNS/sacd/agent/sacd.py` | `f35aab6968ca3542566c3acf2468b97330808949efa3a913383b12b5d816c86c` |
| `docs/ALNS_BASELINE_CHANGELOG_v0.3.md` | `52a6248818b5543846bec12f056c173b910dbc1a6afc2d372f6a69de80b1d169` |

### 21.3. Những việc thực sự đã làm trong lượt này

1. Đọc các nguồn S01–S13/S15 và code C01–C05 ở phần được dùng cho đối chiếu.
2. Đọc Git status/log/diff để phân biệt trạng thái đang có với changelog.
3. Tìm các file cấu hình, nguồn và artifact được dẫn chiếu; ghi rõ nơi thiếu và phạm vi tìm kiếm.
4. Thực thi ba case validator legacy đã trình bày ở mục 11.2.
5. Tạo đúng một tài liệu tổng hợp Markdown này; không train model, không thay đổi routing code, không tái tạo số kết quả còn thiếu.

## 22. Trạng thái có thể sử dụng để bàn giao

Thiết kế mục tiêu đã chuyển trọng tâm từ PPO điều khiển thêm acceptance/stop và các đề xuất controller nhiều phase sang **một categorical DSAC actor chọn `(d,r,k)` cho mỗi complete ALNS iteration**, với **GAT pretrain riêng và frozen**, còn feasibility, SA và horizon do môi trường quản lý. Thiết kế mới làm rõ order integrity, separation distance/time, complete-vs-partial semantics, realized reward sau SA, old-best bonus, bounded failure và một replay entry/vòng.

Đã có ghi nhận lịch sử cho baseline deterministic v0.3 và prototype illustrative ba pipeline. Tuy nhiên, không có bằng chứng hiện tại để gọi DSAC–ALNS hoặc Frozen-GAT–DSAC–ALNS là mô hình routing đã được huấn luyện và đánh giá empirical. Cây active đang cần được đối chiếu/khôi phục trước khi dùng lại các tuyên bố hoàn thành trong changelog. Các kết quả mock chỉ phục vụ kiểm tra search/reporting và không chứng minh ưu thế mô hình học.

**Tài liệu này bảo tồn cả thay đổi thiết kế lẫn khoảng cách với mã thực tế, để lần phát triển tiếp theo có thể bắt đầu từ đúng trạng thái và đúng mức bằng chứng.**
