# milp_ — MILP chính xác cho instance nhỏ

MILP khớp contract hiện tại (`docs/alns.md` D1–D31, `alns/vrp/routing.py`). Dùng để định nghĩa bài toán
và kiểm tra tính đúng; instance thật (80–640 lần ghé) quá lớn cho MILP, nên ALNS vẫn là bộ giải chính.
Công thức đầy đủ: doc "Cheatsheet mô hình và MILP của GAT-DSAC-ALNS", mục 7.

## Cài thêm (một lần)
```
conda activate gat-dsac-alns
pip install "pulp==2.9.0"          # có sẵn CBC; bản 4.x đổi API, chưa thử
```

## Chạy (luôn từ thư mục `SAC-ALNS/`)
```
python -m milp_.make_trial_data                                   # tạo milp_/trial_19.09.2026_n9.json (đã có sẵn)
python -m milp_.run_milp --data milp_/trial_19.09.2026_n9.json    # giải 2 giai đoạn, ghi milp_/results/<ngày-giờ>_<tên>/
python -m milp_.check_milp --data milp_/trial_19.09.2026_n9.json  # đối chiếu MILP với routing.py trên nghiệm ngẫu nhiên
```
Thêm `--time_limit 1800` (giây cho MỖI lần giải CBC) nếu instance lớn hơn.

## File
| File | Việc |
| --- | --- |
| `milp_model.py` | `build_model` (stage 1 hoặc 2), `decode`, `solve` |
| `make_trial_data.py` | chọn vài khách của ngày thật, áp contract (chia phần, site, cap 720), ghi JSON tự chứa ma trận |
| `trial_19.09.2026_n9.json` | dữ liệu thử: 4 khách của 19/09 (id 9, 10, 11, 12) → 9 phần, 15,2 m³ |
| `run_milp.py` | GĐ1 tìm N*, GĐ2 tối ưu F, kiểm tra bằng `validate_complete` / `objective_parts`, ghi kết quả |
| `check_milp.py` | kiểm tra hai chiều MILP ↔ code (khả thi và F) |

## Kết quả trong `results/<ngày-giờ>_<tên>/`
`summary.json` (số xe, số lần tách, km, phút OT, N*, trạng thái solver), `stage1.csv` (bank theo N),
`routes.csv` (từng stop: đến, bắt đầu, chờ), `log.txt`.

## Lưu ý
- Trọng số lấy từ `config/alns_contract.yaml` (khối `objective`); c_d và c_ot vẫn là TẠM.
- Trạng thái `feasible (hết giờ)` nghĩa là CBC dừng vì time limit, chưa chứng minh tối ưu.
- Chọn khách khác: `make_trial_data --day 19.09.2026 --customers <id...> --split_min_part 2.0`
  (id trong `Data/Transcational Data/Instances/instance_<ngày>.json`). Số phần càng nhiều, thời gian giải tăng rất nhanh.
- `--split_min_part 2.0` nới ngưỡng chia phần so với contract (0,5) để instance đủ nhỏ; không dùng kết quả này làm số liệu luận văn.
