# -*- coding: utf-8 -*-
"""Huấn luyện lại hai mô hình (P(mở), độ sâu) từ log lịch sử + log đã thu thập trên prototype.

Chạy:  python tools/retrain.py --processed ../tsinghua_dataset/processed --logs logs --out logs/models_retrained.pkl
Sau đó nạp vào server đang chạy:  POST /api/admin/reload  {"path": ".../models_retrained.pkl"}
Số cây giữ nguyên như mô hình B1 (chỉ dữ liệu thay đổi).
"""
import argparse, os, pickle, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import recsys_features as rf
import recsys_runtime as rt

try:
    import lightgbm as lgb
    HAVE_LGB = True
except Exception:
    HAVE_LGB = False
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def fit_model(task, X, y, cols, n_trees, seed=0):
    Xp = rt.make_X(X, cols)
    if HAVE_LGB:
        params = dict(objective="binary" if task == "clf" else "regression", learning_rate=0.05, num_leaves=63,
                      min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                      lambda_l2=5.0, verbose=-1, seed=seed)
        cats = [c for c in cols if c in rf.CAT_FEATURES]
        m = lgb.train(params, lgb.Dataset(Xp, np.asarray(y), categorical_feature=cats), n_trees)
        return rt.GB(m, cols, "lgb", task, n_trees)
    Est = HistGradientBoostingClassifier if task == "clf" else HistGradientBoostingRegressor
    est = Est(max_iter=n_trees, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0,
              categorical_features=[c in rf.CAT_FEATURES for c in cols], early_stopping=False, random_state=seed)
    est.fit(Xp.astype("float32"), np.asarray(y))
    return rt.GB(est, cols, "hgb", task, n_trees)


def logs_to_rows(ev, videos, fans, day_new):
    v = videos.set_index("pid")
    ev = ev[ev.pid.isin(v.index)].copy()
    out = pd.DataFrame({
        "user_id": ev.user_id.astype("int64"), "pid": ev.pid.astype("int64"), "exposed_time": ev.exposed_time.astype("int64"),
        "watch_time": ev.watch_time, "click": ev.click.astype(bool), "cvm_like": ev.cvm_like.astype(bool),
        "comment": ev.comment.fillna(False).astype(bool), "follow": ev.follow.astype(bool), "collect": ev.collect.astype(bool),
        "forward": ev.forward.fillna(False).astype(bool),
        "hate": ev.hate.astype(bool), "p_date": ev.p_date, "p_hour": ev.hour, "hour": ev.hour,
        # `hour` và `p_date` trong log đã quy theo UTC+8, cùng múi giờ với dữ liệu gốc (xem tools/fix_log_timezone.py cho log cũ)
        "weekday": pd.to_datetime(ev.p_date.astype(str), format="%Y%m%d").dt.weekday, "author_id": ev.author_id,
        "author_fans_count": ev.pid.map(fans).fillna(0), "root_id": ev.root_id, "duration": ev.duration,
        "wt_pct_click": ev.wt_pct_click, "day_idx": day_new, "fmt_lower": False})
    out["explicit_pos"] = out[["cvm_like", "comment", "follow", "collect", "forward"]].any(axis=1)
    return out


def main(processed, logs, out, models_in):
    t0 = time.time()
    inter = rt.load_table(processed, "interactions"); videos = rt.load_table(processed, "videos")
    users = rt.load_table(processed, "users"); vtags = rt.load_table(processed, "video_tags")
    main_ = inter[~inter["fmt_lower"]] if "fmt_lower" in inter.columns else inter
    pack = rt.load_models(models_in)
    fans = main_.groupby("pid").author_fans_count.last()
    ev_path = os.path.join(logs, "events.csv")
    n_new = 0
    if os.path.exists(ev_path):
        rows = logs_to_rows(pd.read_csv(ev_path), videos, fans, int(main_.day_idx.max()) + 1)
        n_new = len(rows)
        keep = [c for c in main_.columns if c in rows.columns]
        main_ = pd.concat([main_[keep], rows[keep]], ignore_index=True)
    df, ENC = rf.prepare_df(main_, videos, users)
    VT, _ = rf.make_vt(vtags, df.pid.unique())
    days = sorted(df.day_idx.unique())
    print(f"Dữ liệu: {len(df):,} dòng (log prototype: {n_new:,}); ngày: {days}")
    F = pd.concat([rf.build_features(df, VT, d) for d in days[1:]], ignore_index=True)
    nt = (pack["clf"].best, pack["reg"].best)
    clf = fit_model("clf", F, F.y_click, rf.FEATURES, nt[0])
    tc = F[F.y_click == 1]
    reg = fit_model("reg", tc, tc.sat, rf.FEATURES, nt[1])
    pack2 = dict(pack, clf=clf, reg=reg, kind="lgb" if HAVE_LGB else "hgb")
    with open(out, "wb") as f:
        pickle.dump(pack2, f)
    print(f"Đã lưu {out} sau {time.time() - t0:.0f}s (số cây: {nt})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True); ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--models", default=None)
    a = ap.parse_args()
    main(a.processed, a.logs, a.out, a.models or os.path.join(a.processed, "b1", "models.pkl"))
