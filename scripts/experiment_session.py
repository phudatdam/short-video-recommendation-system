#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Thí nghiệm A: đặc trưng ngắn hạn trong phiên có cải thiện mô hình hai pha không?

Phát hiện ở notebooks/domain_analysis.ipynb (mục 4.3): sau khi user mở một video, họ mở video cùng category cao hơn khác category
khoảng 4 điểm phần trăm, còn sau video không mở thì không có chênh lệch. Mô hình M1 hiện tại chưa dùng thông tin này.

Thí nghiệm: thêm các đặc trưng tính từ CÁC LƯỢT TRƯỚC trong cùng phiên (cách nhau ≤ 30 phút) của chính user, huấn luyện lại bằng đúng quy trình của train.py,
so với M1 gốc trên ngày test (AUC, NDCG@10, bootstrap theo user, so sánh cặp).

Chạy:  python scripts/experiment_session.py            (cần đã chạy prepare_data.py và train.py)
Đầu ra: processed/b1/exp_session_*.csv
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prototype")); sys.path.insert(0, str(ROOT / "scripts"))
import recsys_features as rf
import recsys_runtime as rt
import train as T

SS = ["ss_pos", "ss_open_n", "ss_open_rate", "ss_expo_same", "ss_open_same", "ss_same_ctr", "ss_last_open_same",
      "ss_since_open", "ss_open_same_leaf", "ss_last_open_same_leaf"]
KEY = ["user_id", "pid", "exposed_time"]


def session_features(df, gap=1800):
    """Đặc trưng phiên, chỉ dùng các lượt TRƯỚC (nghiêm ngặt) của cùng user trong cùng phiên."""
    d = df[KEY + ["root_id", "leaf_cat", "y_click"]].sort_values(["user_id", "exposed_time", "pid"]).reset_index(drop=True)
    d["sess"] = ((d.user_id != d.user_id.shift()) | (d.exposed_time.diff() > gap)).cumsum()
    c = d.y_click.astype(float)
    g = d.groupby("sess", sort=False)
    d["ss_pos"] = g.cumcount().astype(float)
    d["ss_open_n"] = g.y_click.cumsum() - d.y_click
    d["ss_open_rate"] = d.ss_open_n / d.ss_pos.where(d.ss_pos > 0)
    gr = d.groupby(["sess", "root_id"], sort=False)
    d["ss_expo_same"] = gr.cumcount().astype(float); d["ss_open_same"] = gr.y_click.cumsum() - d.y_click
    d["ss_same_ctr"] = d.ss_open_same / d.ss_expo_same.where(d.ss_expo_same > 0)
    d["ss_open_same_leaf"] = d.groupby(["sess", "leaf_cat"], sort=False).y_click.cumsum() - d.y_click
    opened = d.y_click == 1
    def last_open(col):                         # giá trị của lượt mở gần nhất TRƯỚC lượt hiện tại trong phiên
        return d[col].where(opened).groupby(d.sess).ffill().groupby(d.sess).shift()
    lr, ll, lt = last_open("root_id"), last_open("leaf_cat"), last_open("exposed_time")
    d["ss_last_open_same"] = np.where(lr.isna(), np.nan, (lr == d.root_id).astype(float))
    d["ss_last_open_same_leaf"] = np.where(ll.isna(), np.nan, (ll == d.leaf_cat).astype(float))
    d["ss_since_open"] = np.log1p(d.exposed_time - lt)
    return d[KEY + SS].astype({c: "float32" for c in SS})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("DATA_FOLDER", str(ROOT / "tsinghua_dataset")))
    ap.add_argument("--max-eval-users", type=int, default=4000)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    proc = Path(a.data) / "processed"; out = proc / "b1"; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    inter, videos, users, vtags = (T.load(proc, n) for n in ["interactions", "videos", "users", "video_tags"])
    main_ = (inter[~inter["fmt_lower"]] if "fmt_lower" in inter.columns else inter).copy()
    for c in ["root_id", "duration", "author_id"]:
        if c not in main_.columns:
            main_ = main_.merge(videos[["pid", c]], on="pid", how="left")
    df, _ = rf.prepare_df(main_, videos, users)
    VT, _ = rf.make_vt(vtags, df.pid.unique())
    rt.CAT_LEVELS.clear(); rt.CAT_LEVELS.update({c: sorted(df[c].dropna().unique().tolist()) for c in rf.CAT_FEATURES})
    DAYS = sorted(df.day_idx.unique().tolist()); TEST, VAL = DAYS[-1], DAYS[-2]; TRAIN = DAYS[1:-2]
    S = session_features(df)
    print(f"Đặc trưng phiên: {len(S):,} dòng, {S.ss_pos.eq(0).mean():.1%} lượt đầu phiên (không có thông tin phiên); "
          f"{S.ss_last_open_same.notna().mean():.1%} lượt có lượt mở trước trong phiên ({time.time() - t0:.0f}s)")
    FC = {}
    for d in DAYS[1:]:
        FC[d] = rf.build_features(df, VT, d).merge(S, on=KEY, how="left")
    Ftr = pd.concat([FC[d] for d in TRAIN], ignore_index=True); Fva, Fte = FC[VAL], FC[TEST].copy()
    cols0, cols1 = rf.FEATURES, rf.FEATURES + SS

    c0, r0 = T.train_two_phase(Ftr, cols0, Fva); c1, r1 = T.train_two_phase(Ftr, cols1, Fva)
    print(f"Huấn luyện xong ({time.time() - t0:.0f}s). Số cây: gốc {c0.best}/{r0.best}, có đặc trưng phiên {c1.best}/{r1.best}")
    s0, p0, _ = T.score_two_phase(c0, r0, Fte); s1, p1, _ = T.score_two_phase(c1, r1, Fte)
    Fte["s_base"], Fte["s_sess"], Fte["p_base"], Fte["p_sess"] = s0, s1, p0, p1

    EU = T.eligible_users(Fte, a.max_eval_users)
    PU = T.per_user_eval(Fte, ["s_base", "s_sess", "p_base", "p_sess"], EU)
    BI = np.random.default_rng(123).integers(0, len(EU), size=(a.n_boot, len(EU)))
    ci = lambda x: np.percentile(np.nanmean(x[BI], axis=1), [2.5, 97.5])
    rows = []
    for name, sc, pc in [("M1 gốc", "s_base", "p_base"), ("M1 + đặc trưng phiên", "s_sess", "p_sess")]:
        u, k = PU[sc], PU[pc]
        rows.append({"Mô hình": name, "AUC y_good": u.auc.mean(), "CI": f"[{ci(u.auc.values)[0]:.3f}, {ci(u.auc.values)[1]:.3f}]",
                     "NDCG@10 (u)": u.ndcg.mean(), "CI ": f"[{ci(u.ndcg.values)[0]:.3f}, {ci(u.ndcg.values)[1]:.3f}]",
                     "AUC mở video": k.auc_click.mean(), "CI  ": f"[{ci(k.auc_click.values)[0]:.3f}, {ci(k.auc_click.values)[1]:.3f}]"})
    R = pd.DataFrame(rows).set_index("Mô hình"); R.to_csv(out / "exp_session_results.csv", encoding="utf-8-sig")
    prow = []
    for lab, col, key in [("AUC y_good", "s", "auc"), ("NDCG@10 (u)", "s", "ndcg"), ("AUC mở video", "p", "auc_click")]:
        d = PU[f"{col}_sess"][key].values - PU[f"{col}_base"][key].values; lo, hi = ci(d)
        prow.append({"Chỉ số": lab, "Δ (có đặc trưng phiên − gốc)": np.nanmean(d), "95% CI": f"[{lo:+.4f}, {hi:+.4f}]", "khác 0?": "có" if (lo > 0 or hi < 0) else "chưa chắc"})
    P = pd.DataFrame(prow).set_index("Chỉ số"); P.to_csv(out / "exp_session_pairs.csv", encoding="utf-8-sig")

    # --- mức tăng tập trung ở đâu: theo vị trí trong phiên và theo việc đã có lượt mở trước ---
    def pooled(g, c):
        y = g.y_click.values
        return roc_auc_score(y, g[c].values) if 0 < y.sum() < len(y) else np.nan
    Fte["Vị trí trong phiên"] = pd.cut(Fte.ss_pos, [-1, 0, 4, 19, 10**6], labels=["lượt đầu phiên", "lượt 2–5", "lượt 6–20", "từ lượt 21"])
    Fte["Trạng thái phiên"] = np.select([Fte.ss_last_open_same.isna(), Fte.ss_last_open_same == 1], ["chưa có lượt mở trước", "lượt mở gần nhất CÙNG category"], "lượt mở gần nhất KHÁC category")
    seg = []
    for sname in ["Vị trí trong phiên", "Trạng thái phiên"]:
        for lv, g in Fte.groupby(sname, observed=True):
            seg.append({"phân tầng": sname, "nhóm": lv, "số lượt": len(g), "tỉ lệ mở": g.y_click.mean(), "AUC gốc": pooled(g, "p_base"), "AUC có phiên": pooled(g, "p_sess")})
    G = pd.DataFrame(seg); G["Δ"] = G["AUC có phiên"] - G["AUC gốc"]; G.to_csv(out / "exp_session_segments.csv", index=False, encoding="utf-8-sig")

    # --- độ quan trọng của nhóm đặc trưng phiên (hoán vị trên validation) ---
    rng = np.random.default_rng(0)
    V = Fva.iloc[rng.choice(len(Fva), min(20000, len(Fva)), replace=False)].reset_index(drop=True)
    base = roc_auc_score(V.y_click, c1.predict(V)); irows = []
    for nm, cs in [("Tất cả đặc trưng phiên", SS), ("Cùng category với lượt mở gần nhất", ["ss_last_open_same", "ss_last_open_same_leaf", "ss_since_open"]),
                   ("Số lượt mở cùng category trong phiên", ["ss_open_same", "ss_expo_same", "ss_same_ctr", "ss_open_same_leaf"]),
                   ("Mức tương tác chung của phiên", ["ss_pos", "ss_open_n", "ss_open_rate"])]:
        V2 = V.copy(); V2[cs] = V[cs].values[rng.permutation(len(V))]
        irows.append({"Nhóm": nm, "mất AUC mở video": base - roc_auc_score(V2.y_click, c1.predict(V2))})
    I = pd.DataFrame(irows).set_index("Nhóm"); I.to_csv(out / "exp_session_importance.csv", encoding="utf-8-sig")

    print("\n" + R.round(4).to_string() + "\n\n" + P.round(4).to_string() + "\n\n" + G.round(4).to_string(index=False) + "\n\n" + I.round(4).to_string())
    print(f"\nXong sau {time.time() - t0:.0f}s. Đã ghi {out}/exp_session_*.csv")


if __name__ == "__main__":
    main()
