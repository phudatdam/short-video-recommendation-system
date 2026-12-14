# -*- coding: utf-8 -*-
"""Sửa log cũ: tính lại `p_date` và `hour` từ `exposed_time` theo UTC+8 (cùng múi giờ với dữ liệu gốc).

Các bản prototype trước đây ghi hai cột này theo giờ của máy chạy nên có thể lệch so với dữ liệu gốc.
Chạy một lần (có thể chạy lại, kết quả không đổi). Tệp gốc được sao lưu thành events.csv.bak.

  python tools/fix_log_timezone.py --logs logs
"""
import argparse, os, shutil
import pandas as pd

TZ_HOURS = 8


def main(logs):
    path = os.path.join(logs, "events.csv")
    if not os.path.exists(path):
        print("Không có", path); return 0
    ev = pd.read_csv(path)
    ts = pd.to_datetime(ev.exposed_time, unit="s") + pd.Timedelta(hours=TZ_HOURS)
    new_date = ts.dt.strftime("%Y%m%d").astype(int); new_hour = ts.dt.hour
    changed = int(((ev.p_date != new_date) | (ev.hour != new_hour)).sum())
    if changed:
        shutil.copyfile(path, path + ".bak")
        ev["p_date"], ev["hour"] = new_date, new_hour
        ev.to_csv(path, index=False)
    print(f"Đã sửa {changed}/{len(ev)} dòng" + (" (bản sao lưu: events.csv.bak)" if changed else ""))
    return changed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--logs", default="logs")
    main(ap.parse_args().logs)
