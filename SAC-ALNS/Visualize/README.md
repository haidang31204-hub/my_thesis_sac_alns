# Visualize — bản đồ tuyến và chart báo cáo

Vẽ từ các thư mục kết quả trong `results/` (do `alns.vrp.twostage` và `sacd.evaluate` ghi).
Chạy mọi lệnh từ thư mục `SAC-ALNS`.

```
Visualize/
├── maps.py       # bản đồ tuyến tương tác (HTML, folium) + đường đi thật OSRM
├── charts.py     # chart PNG + bảng CSV (dùng lại hàm của plot_results.py), có bộ lọc
├── common.py     # đọc / lọc kết quả, dùng chung
├── osrm.py       # lấy hình dạng đường từ OSRM, có cache
├── maps/         # KẾT QUẢ bản đồ: maps/<ngày>/<phương pháp>_seed<k>.html, maps/index.html
├── charts/       # KẾT QUẢ chart: charts/<tên>/*.png, tables/*.csv, chon.txt
└── cache/        # cache hình dạng đường OSRM (osrm_routes.json)
```
`maps/`, `charts/`, `cache/` nằm trong `.gitignore` (kết quả vẽ, không phải code).

Cài thêm một lần: `pip install folium` (hoặc `conda env update -f environment.yml`).

## Chọn dữ liệu (dùng chung cho maps và charts)

| Tùy chọn | Ý nghĩa |
|---|---|
| `--list` | Liệt kê ngày / phương pháp / seed có sẵn (và thư mục chứa), rồi thoát |
| `--days 21.09.2026 23.09.2026` | Chỉ các ngày này (bỏ trống = mọi ngày) |
| `--seeds 0 1 2` | Chỉ các seed này (bỏ trống = mọi seed) |
| `--methods roulette random dsac_standalone dsac_gat` | Loại baseline / phương pháp (cột `method` trong `summary.csv`; bỏ trống = tất cả) |
| `--run_dir results/<đợt> ...` | Chỉ đọc các thư mục này (bỏ trống = quét mọi thư mục trong `results/`) |

Chỉ lấy lần chạy hợp lệ (`valid`). Nếu cùng (ngày, phương pháp, seed) có ở nhiều thư mục (chạy lại, chạy bù), lấy thư mục **mới nhất** và in cảnh báo.

## Bản đồ tương tác (`maps.py`)

```bash
python -m Visualize.maps --list
python -m Visualize.maps --days 21.09.2026 --seeds 0 --methods roulette
python -m Visualize.maps --days 19.09.2026 23.09.2026 --seeds 0 1 --methods roulette random
python -m Visualize.maps --days 23.09.2026 --seeds 0 --route_type retail      # chỉ tuyến bán lẻ
python -m Visualize.maps --days 23.09.2026 --seeds 0 --routes 0 3 7 --arrows  # vài xe, có mũi tên chiều đi
```
Mở `Visualize/maps/index.html` (hoặc từng file) bằng trình duyệt. Cần Internet để tải nền bản đồ và thư viện Leaflet.

**Nền bản đồ.** Mặc định dùng nền **Esri** (đường phố, hoặc xám nhạt). Máy chủ ảnh của OpenStreetMap chặn các trang mở trực tiếp từ file (`file://`, trình duyệt không gửi Referer) và trả về ô "403 Access blocked", nên lựa chọn OpenStreetMap chỉ dùng được khi mở bản đồ qua http:
```bash
python -m http.server 8000 --directory Visualize/maps
# rồi mở http://localhost:8000 trong trình duyệt (Ctrl+C để tắt)
```

Trong bản đồ:
- Ô góc trái: F, số xe (cận dưới), km, overtime, số lần tách, % cải thiện, số vòng, thư mục kết quả.
- Bảng lớp bên phải: chọn nền (đường phố Esri / xám nhạt Esri / OpenStreetMap khi mở qua http); bật / tắt cả nhóm **Tuyến NPP**, **Tuyến bán lẻ**, hoặc từng xe.
- Đường liền = đường đi thật theo OSRM; nét đứt = không lấy được OSRM (vẽ thẳng).
- Chấm lớn viền đen = NPP / công ty, chấm nhỏ = bán lẻ. Một chấm = một lần ghé (các phần của cùng khách / các mã cùng địa chỉ liền nhau gộp lại, D20 / D28). Bấm để xem khách, m³ (số phần), giờ đến, chờ, phục vụ, cửa sổ giờ.
- Bấm vào tuyến: km theo mô hình và km theo OSRM của hình vẽ, giờ rời / về nhà máy, thời lượng, overtime, chạy / chờ / phục vụ, tải.

Tùy chọn OSRM:

| Tùy chọn | Ý nghĩa |
|---|---|
| (mặc định) | Gọi `https://router.project-osrm.org` (máy chủ demo công khai, cùng máy chủ đã dựng ma trận km), 1 yêu cầu / tuyến, nghỉ 1 giây giữa hai lần gọi, thử lại 3 lần |
| `--offline` | Chỉ dùng cache, không gọi mạng; tuyến chưa có trong cache vẽ thẳng |
| `--no_osrm` | Không dùng OSRM, mọi tuyến vẽ thẳng |
| `--osrm_url http://localhost:5000` | Máy chủ OSRM khác (vd OSRM chạy trên máy mình) |

Cache `Visualize/cache/osrm_routes.json` lưu theo chuỗi toạ độ của tuyến, nên vẽ lại, hoặc seed / phương pháp khác có cùng tuyến, không gọi lại OSRM. Lần đầu vẽ ngày 23.09 (32 tuyến) mất khoảng 30–60 giây; các lần sau gần như tức thì. Nếu 3 tuyến liên tiếp không lấy được (mất mạng, bị chặn), chương trình tự chuyển sang chỉ dùng cache cho phần còn lại.

Lưu ý: km trên hình (OSRM vẽ lại) có thể lệch nhẹ so với km của mô hình (ma trận OSRM dựng trước đó; ô thiếu dùng haversine × 1,35), cả hai đều hiện trong popup tuyến.

## Chart báo cáo (`charts.py`)

```bash
python -m Visualize.charts --list
python -m Visualize.charts --name baseline
python -m Visualize.charts --name so_sanh --methods roulette random dsac_standalone
python -m Visualize.charts --name ngay_lon --days 21.09.2026 23.09.2026 --seeds 0 1 2
python -m Visualize.charts --name baseline --static_maps        # thêm bản đồ PNG đường thẳng
```
Kết quả trong `Visualize/charts/<tên>/`: tổng hợp, hội tụ, operator, tuyến, Gantt (seed nhỏ nhất), giai đoạn 1, `tables/tong_hop.csv`, `tables/wilcoxon.csv` (khi có ≥ 2 phương pháp), `chon.txt` (bộ lọc và thư mục đã dùng). Ý nghĩa từng chart: docstring của `plot_results.py` (vẫn dùng được như cũ).
