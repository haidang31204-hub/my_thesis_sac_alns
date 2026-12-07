"""
Dọn các file cũ không còn dùng: CHUYỂN vào thư mục _luu_tru_cu/ (không xoá hẳn).
Muốn xoá hẳn thì xoá thư mục _luu_tru_cu/ sau khi đã kiểm tra.

    python don_dep_file_cu.py           # xem danh sách sẽ chuyển
    python don_dep_file_cu.py --chay    # chuyển thật
"""
import glob
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.normpath(os.path.join(HERE, ".."))                 # Transcational Data
MD = os.path.normpath(os.path.join(HERE, "..", "..", "Master Data"))
ARCHIVE = os.path.normpath(os.path.join(HERE, "..", "..", "_luu_tru_cu"))

FILES = {
    # Instances: bản cũ, nay dùng thư viện để cắt ma trận
    TD: ["Instances/nodes_*.csv", "Instances/dist_haversine_km_*.csv", "Instances/build_osrm_matrix.py"],
    # Master Data: kết quả các bước cũ đã được pipeline thay thế
    MD: ["ShipTo_phan_loai_HCM_BD_BRVT.csv", "ShipTo_loai_bo_ngoai_HCM_BD_BRVT.csv",
         "Cua_hang_HCM_can_toa_do.csv", "Kiem_tra_toa_do.csv",
         "manual_review_ngoai_HCM_khong_MT-BKD.csv", "Customer_Coordinates_backup.csv", "__pycache__"],
}
# osrm_cache/ cũ: chỉ chuyển khi đã gộp xong vào dist_osrm_km.npy
if os.path.exists(os.path.join(TD, "Library", "dist_osrm_km.npy")):
    FILES[TD].append("Library/osrm_cache")


def main():
    run = "--chay" in sys.argv
    found = []
    for base, pats in FILES.items():
        for p in pats:
            found += glob.glob(os.path.join(base, p))
    if not found:
        print("Không còn file cũ nào cần dọn.")
        return
    print(("Chuyển" if run else "Sẽ chuyển"), len(found), "mục vào", ARCHIVE)
    for f in found:
        rel = os.path.relpath(f, os.path.dirname(ARCHIVE))
        print("  ", rel)
        if run:
            dst = os.path.join(ARCHIVE, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(f, dst)
    if not run:
        print("\nChạy lại với --chay để chuyển thật.")


if __name__ == "__main__":
    main()
