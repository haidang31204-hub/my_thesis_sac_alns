"""
FILE CŨ – không dùng nữa.
Ma trận khoảng cách giờ được tính MỘT LẦN cho toàn bộ điểm giao trong thư viện:
    Transcational Data/Library/build_osrm_library.py
File này chỉ chuyển sang chạy script trong Library.
"""
import os
import runpy

here = os.path.dirname(os.path.abspath(__file__))
target = os.path.normpath(os.path.join(here, "..", "Library", "build_osrm_library.py"))
print("build_osrm_matrix.py đã lỗi thời → chạy", target)
runpy.run_path(target, run_name="__main__")
