# Pipeline tạo instance ALNS (TP.HCM cũ)

## Cài đặt (một lần)
```
python -m pip install pandas numpy openpyxl requests
```

## Khi có file đơn hàng mới
1. Bỏ file `Daily Outbound Report Version dd.mm.yyyy.xlsx` vào `Transcational Data/` (tên phải có ngày dd.mm.yyyy).
2. Chạy:
   ```
   python "Transcational Data/Pipeline/build_instances.py"
   ```
   Thêm `--no-osrm` nếu chưa muốn gọi OSRM; `--days 26.09.2026` để chỉ xuất instance ngày đó.
3. Xem `Transcational Data/bao_cao_pipeline.txt` (cảnh báo: thiếu sheet DATA, dòng volume bất thường…).
4. Cửa hàng chưa có toạ độ nằm trong `Master Data/can_toa_do_moi.csv`.
   Điền cột `lat`, `lng` (copy từ Google Maps) ngay trong file đó rồi chạy lại bước 2.
   Toạ độ sẽ tự được chép sang `Master Data/toa_do_bo_sung.csv` và dùng cho các lần sau.

## Kết quả
| Nơi | File |
|---|---|
| `Transcational Data/` | `DO_matching_HCM.csv` (mọi DO: nhóm Giữ/Loại/Cần toạ độ, lý do, cách ghép), `bao_cao_pipeline.txt` |
| `Transcational Data/Instances/` | `instance_<ngày>.json`, `customers_<ngày>.csv`, `phan_bo_hang_<ngày>.csv`, `tong_hop_instances.csv` |
| `Transcational Data/Library/` | `diem_giao_HCM.csv`, `khach_hang_HCM.csv`, `time_window_tuan.csv`, `dist_haversine_km.npy`, `dist_osrm_km.npy` |

## Quy tắc quan trọng
- Thư viện **chỉ thêm**: `point_id` và `customer_key` cũ không bao giờ đổi, nên instance cũ và ma trận OSRM luôn dùng lại được.
- OSRM chỉ tính phần còn thiếu (điểm mới); bị ngắt thì chạy lại để tiếp tục.
- Khung giờ, thời gian phục vụ, tốc độ: `Library/time_window_config.json`. Sức chứa xe, nhà máy, ngưỡng khớp tên: `Pipeline/config.json`.
- `cache/` lưu dữ liệu đã đọc từ xlsx (file không đổi thì không đọc lại). Xoá thư mục này nếu muốn đọc lại từ đầu.

## Dọn file cũ
```
python "Transcational Data/Pipeline/don_dep_file_cu.py"         # xem danh sách
python "Transcational Data/Pipeline/don_dep_file_cu.py" --chay  # chuyển vào Data/_luu_tru_cu/
```
