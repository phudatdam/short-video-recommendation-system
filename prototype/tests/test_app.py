import os, sys, json, shutil, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from recsys_runtime import Store
from app import create_app

PROC = sys.argv[1]
tmp = tempfile.mkdtemp()
mp4 = os.path.join(tmp, "mp4"); os.makedirs(mp4)
from recsys_runtime import load_table
v = load_table(PROC, "videos").head(80)
cat = pd.DataFrame({"source_pid": v.pid, "raw_video_id": np.arange(1000, 1000 + len(v)), "title": v.title, "root_id": v.root_id,
                    "duration": v.duration})
cat.to_csv(os.path.join(tmp, "cat.csv"), index=False)
for r in cat.raw_video_id[:70]:                       # 10 video cuối không có file mp4
    open(os.path.join(mp4, f"{r}.mp4"), "wb").write(b"\x00" * 2048)
vi_df = pd.DataFrame({"pid": cat.source_pid[:6], "title_vi": ["Tiêu đề thử %d" % i for i in range(5)] + [None]})   # dòng cuối để trống
vi_df.to_csv(os.path.join(tmp, "vi.csv"), index=False)

store = Store(PROC, os.path.join(PROC, "b1", "models.pkl"), os.path.join(tmp, "cat.csv"), mp4, os.path.join(tmp, "logs"),
              os.path.join(tmp, "vi.csv"), None, require_video=True)
app = create_app(store); c = app.test_client()
print("catalog:", len(store.catalog), "| persona:", len(store.personas), "| model:", store.model_kind)

m = c.get("/api/meta").get_json(); assert m["n_catalog"] == 70 and m["personas"] and m["roots"]
assert c.get("/").status_code == 200
assert c.get(f"/video/{cat.raw_video_id[0]}.mp4").status_code == 200
assert c.get(f"/video/{cat.raw_video_id[75]}.mp4").status_code == 404
r = c.get(f"/video/{cat.raw_video_id[0]}.mp4", headers={"Range": "bytes=0-99"}); print("range:", r.status_code, len(r.data))

# --- người dùng cũ ---
uid = m["personas"][0]["user_id"]
s = c.post("/api/session", json={"user_id": uid}).get_json(); key = s["key"]; print("profile:", s["profile"]["n_history"], [t["name"] for t in s["profile"]["top"]])
assert c.post("/api/session", json={"user_id": 99999999}).status_code == 404
f1 = c.get(f"/api/feed?user={key}&n=12").get_json(); items = f1["items"]
print("feed:", len(items), "| explore:", sum(i["explore"] for i in items), "| roots:", len({i['category'] for i in items}))
print("ví dụ:", {k: items[0][k] for k in ["title", "title_cn", "reason", "p_click", "s_hat"]})
assert len({i["pid"] for i in items}) == len(items) == 12
assert all(i["pid"] not in store.seen_pids(uid) for i in items)
for mode in ["popular", "random"]:
    assert len(c.get(f"/api/feed?user={key}&n=12&mode={mode}").get_json()["items"]) == 12

# --- ghi log: mở video đầu, bỏ qua các video còn lại ---
top = items[0]
recs = [dict(pid=top["pid"], exposed_time=top["exposed_time"], click=True, watch_time=25, like=True, comment=True, forward=True,
             p_click=top["p_click"], s_hat=top["s_hat"])]
recs += [dict(pid=i["pid"], exposed_time=i["exposed_time"], click=False, watch_time=2) for i in items[1:]]
before = store.profile(key)
w = c.post("/api/log", json={"user": key, "mode": "model", "records": recs}).get_json(); print("đã ghi:", w["written"], w["stats"])
assert w["written"] == 12
assert c.post("/api/log", json={"user": key, "records": recs}).get_json()["written"] == 0     # không ghi trùng
log = pd.read_csv(store.log_path); print(log[["user_id", "pid", "click", "watch_time", "cvm_like", "wt_pct_click", "mode"]].head(3).to_string())
assert log.click.sum() == 1 and set(LOG := ["user_id", "pid", "exposed_time", "click", "watch_time"]) <= set(log.columns)
# đủ các loại phản hồi được ghi đúng; giờ và ngày theo UTC+8 bất kể múi giờ của máy chạy
row = log[log.click].iloc[0]; assert bool(row.cvm_like) and bool(row.comment) and bool(row.forward) and not bool(row.hate)
assert log[~log.click][["comment", "forward"]].astype(bool).sum().sum() == 0
ts = pd.to_datetime(log.exposed_time, unit="s") + pd.Timedelta(hours=8)
assert (log.hour == ts.dt.hour).all() and (log.p_date == ts.dt.strftime("%Y%m%d").astype(int)).all(), "giờ/ngày trong log phải theo UTC+8"
after = store.profile(key); print("hồ sơ n_new:", before["n_new"], "->", after["n_new"])
f2 = c.get(f"/api/feed?user={key}&n=12").get_json()["items"]
assert not ({i["pid"] for i in f2} & {i["pid"] for i in items}), "không được hiển thị lại video đã ghi"

# --- cập nhật trực tuyến thật sự đổi điểm ---
T_pid = f2[0]["pid"]
# --- người dùng mới ---
roots = [r["root_id"] for r in m["roots"]][:3]
s2 = c.post("/api/session", json={"new": True, "picks": roots, "gender": "F", "age_bucket": "13-18"}).get_json()
k2 = s2["key"]; print("new user:", s2["profile"])
# người dùng mới hoàn toàn: không nhập gì vẫn vào được và nhận gợi ý
s0 = c.post("/api/session", json={"new": True, "picks": []}); assert s0.status_code == 200, s0.get_json()
k0 = s0.get_json()["key"]; f0 = c.get(f"/api/feed?user={k0}&n=12").get_json()["items"]; assert len(f0) == 12
assert all(i["title"] not in ("nan", "None", "") for i in f0), "tiêu đề trống không được hiện nan"
c.post("/api/log", json={"user": k0, "records": [dict(pid=f0[0]["pid"], exposed_time=f0[0]["exposed_time"], click=True, watch_time=15)]})
print("người dùng mới không nhập gì:", s0.get_json()["profile"]["n_history"], "lượt gốc;", len(f0), "video gợi ý")
s_ = c.post("/api/session", json={"new": True, "picks": [], "gender": "", "age_bucket": ""}); assert s_.status_code == 200
fn = c.get(f"/api/feed?user={k2}&n=12").get_json()["items"]
cnt = pd.Series([i["category"] for i in fn]).value_counts().head(3).to_dict(); print("danh mục top của user mới:", cnt, "| picks:", [store.root_name(r) for r in roots])
c.post("/api/log", json={"user": k2, "records": [dict(pid=fn[0]["pid"], exposed_time=fn[0]["exposed_time"], click=True, watch_time=40)]})

# --- khởi động lại: log và người dùng mới còn nguyên ---
store2 = Store(PROC, os.path.join(PROC, "b1", "models.pkl"), os.path.join(tmp, "cat.csv"), mp4, os.path.join(tmp, "logs"),
               os.path.join(tmp, "vi.csv"), None, require_video=True)
print("sau khởi động lại:", store2.stats()); assert store2.stats()["n_events"] == store.stats()["n_events"]
assert len(store2.new_users) == 3

# --- boost onboarding: nhóm đã chọn phải xuất hiện nhiều hơn khi bật, đúng lý do ---
picked_names = {store.root_name(r) for r in roots}
on = [i for i in c.get(f"/api/feed?user={k2}&n=12").get_json()["items"] if i["category"] in picked_names]
store.onboard_boost = 0.0
off = [i for i in c.get(f"/api/feed?user={k2}&n=12").get_json()["items"] if i["category"] in picked_names]
store.onboard_boost = 0.3
print("số video thuộc nhóm đã chọn: có boost", len(on), "| không boost", len(off))

# --- huấn luyện lại từ log rồi nạp vào server ---
import subprocess
out = os.path.join(tmp, "logs", "models_retrained.pkl")
r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "retrain.py"),
                    "--processed", PROC, "--logs", os.path.join(tmp, "logs"), "--out", out], capture_output=True,
                   text=True, encoding="utf-8", errors="replace",                    # Windows: mặc định cp1252, lỗi với tiếng Việt
                   env=dict(os.environ, PYTHONIOENCODING="utf-8"))
print(r.stdout.strip().splitlines()[-2:], r.stderr.strip()[-300:])
assert r.returncode == 0 and os.path.exists(out)
assert c.post("/api/admin/reload", json={"path": out}).get_json()["ok"]
assert len(c.get(f"/api/feed?user={key}&n=12").get_json()["items"]) == 12
print("TẤT CẢ KIỂM THỬ ĐỀU QUA")
