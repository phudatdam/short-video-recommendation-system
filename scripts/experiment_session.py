#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Thí nghiệm A: đặc trưng ngắn hạn trong phiên có cải thiện mô hình hai pha không?

Phát hiện ở notebooks/domain_analysis.ipynb (mục 4.3): sau khi user mở một video, họ mở video cùng category cao hơn khác category
khoảng 4 điểm phần trăm, còn sau video không mở thì không có chênh lệch. Mô hình M1 hiện tại chưa dùng thông tin này.

Thí nghiệm: thêm các đặc trưng tính từ CÁC LƯỢT TRƯỚC trong cùng phiên (cách nhau ≤ 30 phút) của chính user, huấn luyện lại bằng đúng quy trình của train.py,
so với M1 gốc trên ngày test (AUC, NDCG@10, bootstrap theo user, so sánh cặp).

Kết quả lần chạy đầu (thêm cả 10 đặc trưng): AUC theo user GIẢM (mở video −0,029), trong khi AUC gộp tăng ở các lượt sau trong phiên. Nguyên nhân nghi ngờ: nhóm
"trạng thái phiên" (vị trí, mức mở chung) giống nhau cho mọi ứng viên tại cùng thời điểm, nên chỉ mô tả mức tích cực của user và làm mô hình dồn sức giải thích khác biệt GIỮA user/phiên.
Bản này tách thành bốn mô hình (gốc / + tất cả / + chỉ đặc trưng theo ứng viên / + chỉ trạng thái phiên) và thêm phép đo **trong cùng một phiên**.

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
# Hai nhóm có ý nghĩa khác nhau khi XẾP HẠNG ứng viên:
#  - theo ứng viên: phụ thuộc category của video ứng viên (cùng category với các lượt mở trước không) -> có thể đổi thứ tự các ứng viên tại cùng một thời điểm
#  - trạng thái phiên: giống nhau cho mọi ứng viên tại cùng một thời điểm (vị trí, mức mở chung của phiên) -> chỉ mô tả "user đang tích cực đến đâu"
SS_CAND = ["ss_expo_same", "ss_open_same", "ss_same_ctr", "ss_last_open_same", "ss_open_same_leaf", "ss_last_open_same_leaf"]
SS_STATE = ["ss_pos", "ss_open_n", "ss_open_rate", "ss_since_open"]
# Đặc trưng TƯƠNG ĐỐI: so category của ứng viên với mức trung bình của chính phiên, nên không thể dùng làm mã của vị trí/trạng thái phiên
SS_REL = ["ss_rel_same", "ss_last_open_same", "ss_last_open_same_leaf"]
KEY = ["user_id", "pid", "exposed_time"]


def session_features(df, gap=1800):
    """Đặc trưng phiên, chỉ dùng các lượt hiển thị ở THỜI ĐIỂM NGHIÊM NGẶT TRƯỚC (cùng giây = cùng một lượt hiển thị, không tính nhau)."""
    d = df[KEY + ["root_id", "leaf_cat", "y_click"]].sort_values(["user_id", "exposed_time", "pid"]).reset_index(drop=True)
    d["sess"] = ((d.user_id != d.user_id.shift()) | (d.exposed_time.diff() > gap)).cumsum()
    d["batch"] = d.groupby(["sess", "exposed_time"], sort=False).ngroup()
    d["prev_click"] = d.groupby("sess", sort=False).y_click.shift()                # chỉ để mô tả, không phải đặc trưng
    bt = d.groupby("batch", sort=True).agg(sess=("sess", "first"), t=("exposed_time", "first"), n=("y_click", "size"), o=("y_click", "sum"))
    g = bt.groupby("sess")
    bt["n_prev"], bt["o_prev"] = g.n.cumsum() - bt.n, g.o.cumsum() - bt.o
    bt["lob"] = bt.index.to_series().where(bt.o > 0).groupby(bt.sess).ffill().groupby(bt.sess).shift()   # lượt hiển thị gần nhất TRƯỚC có ít nhất một lượt mở
    bt["lob_t"] = bt.lob.map(bt.t)
    d = d.join(bt[["n_prev", "o_prev", "lob", "lob_t"]], on="batch")
    d["ss_pos"], d["ss_open_n"] = d.n_prev.astype(float), d.o_prev.astype(float)
    d["ss_open_rate"] = d.ss_open_n / d.ss_pos.where(d.ss_pos > 0)
    d["ss_since_open"] = np.log1p(d.exposed_time - d.lob_t)
    for col, nm_n, nm_o in [("root_id", "ss_expo_same", "ss_open_same"), ("leaf_cat", None, "ss_open_same_leaf")]:
        br = d.groupby(["batch", col]).agg(sess=("sess", "first"), n=("y_click", "size"), o=("y_click", "sum")).reset_index().sort_values(["sess", col, "batch"])
        gr = br.groupby(["sess", col]); br["n_prev"], br["o_prev"] = gr.n.cumsum() - br.n, gr.o.cumsum() - br.o
        ren = {"o_prev": nm_o}; ren.update({"n_prev": nm_n} if nm_n else {})
        d = d.merge(br[["batch", col] + list(ren)].rename(columns=ren), on=["batch", col], how="left")
        flag = br[br.o > 0][["batch", col]].assign(_f=1.0).rename(columns={"batch": "lob"})
        d = d.merge(flag, on=["lob", col], how="left")
        d["ss_last_open_same" if col == "root_id" else "ss_last_open_same_leaf"] = np.where(d.lob.isna(), np.nan, d.pop("_f").fillna(0.0))
    d["ss_same_ctr"] = d.ss_open_same / d.ss_expo_same.where(d.ss_expo_same > 0)
    d["ss_rel_same"] = (d.ss_open_same + 1) / (d.ss_expo_same + 2) - (d.ss_open_n + 1) / (d.ss_pos + 2)
    return d[KEY + ["sess", "prev_click"] + SS + ["ss_rel_same"]].astype({c: "float32" for c in SS + ["ss_rel_same"]})


def group_auc(F, label, cols, group, min_items=5):
    """AUC trong từng nhóm (phiên hoặc user) cho nhiều điểm số cùng lúc; trả về (bảng AUC theo nhóm, user của từng nhóm)."""
    y_all, S, uid = F[label].values, {c: F[c].values for c in cols}, F.user_id.values
    noise = np.random.default_rng(0).normal(0, 1e-9, len(F)); out = {c: [] for c in cols}; us = []
    for g, idx in F.groupby(group).indices.items():
        y = y_all[idx]
        if len(idx) < min_items or y.sum() == 0 or y.sum() == len(y):
            continue
        us.append(uid[idx[0]])
        for c in cols:
            out[c].append(roc_auc_score(y, S[c][idx] + noise[idx]))
    return pd.DataFrame(out), np.array(us)


def boot_weights(users, B, seed):
    codes, uniq = pd.factorize(users)
    return codes, np.random.default_rng(seed).multinomial(len(uniq), np.ones(len(uniq)) / len(uniq), size=B)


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
    print(f"Đặc trưng phiên: {len(S):,} dòng, {S.ss_pos.eq(0).mean():.1%} lượt đầu phiên; {S.ss_last_open_same.notna().mean():.1%} lượt có lượt mở trước trong phiên ({time.time() - t0:.0f}s)")
    FC = {d: rf.build_features(df, VT, d).merge(S, on=KEY, how="left") for d in DAYS[1:]}
    Ftr = pd.concat([FC[d] for d in TRAIN], ignore_index=True); Fva, Fte = FC[VAL], FC[TEST].copy()

    VARS = {"M1 gốc": [], "M1 + tất cả đặc trưng phiên": SS, "M1 + chỉ đặc trưng theo ứng viên": SS_CAND, "M1 + chỉ trạng thái phiên": SS_STATE, "M1 + chỉ đặc trưng tương đối": SS_REL}
    MOD, tags = {}, {}
    for i, (nm, extra) in enumerate(VARS.items()):
        c_, r_ = T.train_two_phase(Ftr, rf.FEATURES + extra, Fva); MOD[nm] = (c_, r_)
        s_, p_, _ = T.score_two_phase(c_, r_, Fte); tags[nm] = (f"s{i}", f"p{i}"); Fte[f"s{i}"], Fte[f"p{i}"] = s_, p_
        print(f"  {nm}: số cây {c_.best}/{r_.best} ({time.time() - t0:.0f}s)", flush=True)
    names = list(VARS); SC = [tags[n][0] for n in names]; PC = [tags[n][1] for n in names]

    # ---- (1) theo user (cả ngày test), như B1 ----
    EU = T.eligible_users(Fte, a.max_eval_users); PU = T.per_user_eval(Fte, SC + PC, EU)
    BI = np.random.default_rng(123).integers(0, len(EU), size=(a.n_boot, len(EU)))
    ci_u = lambda x: np.percentile(np.nanmean(x[BI], axis=1), [2.5, 97.5])
    # ---- (2) trong cùng một phiên: chỉ so các lượt cùng phiên, gần với việc xếp hạng ứng viên tại cùng một thời điểm hơn ----
    ses = Fte[Fte.user_id.isin(EU)]
    ses = ses.assign(bkey=ses.user_id.astype("int64") * 10**10 + ses.exposed_time.astype("int64"))
    nb_mult = ses.groupby("bkey").size(); share_multi = nb_mult[nb_mult >= 2].sum() / len(ses)
    GB_, us_b = group_auc(ses, "y_click", PC, "bkey", min_items=2); codes_b, W_b = boot_weights(us_b, a.n_boot, 11) if len(us_b) else (None, None)
    print(f"Lượt hiển thị (cùng user, cùng giây): {share_multi:.1%} lượt thuộc lượt hiển thị có ≥ 2 video; {len(us_b):,} lượt hiển thị đủ điều kiện đo (cả mở lẫn không mở)")
    GS, us_s = group_auc(ses, "y_click", PC, "sess"); codes_s, W_s = boot_weights(us_s, a.n_boot, 7)
    wmean = lambda x: np.array([(W_s[b][codes_s] * x).sum() / W_s[b][codes_s].sum() for b in range(a.n_boot)])
    bmean = lambda x: np.array([(W_b[b][codes_b] * x).sum() / W_b[b][codes_b].sum() for b in range(a.n_boot)])
    has_b = len(us_b) >= 50
    rows, prow = [], []
    for nm, sc, pc in zip(names, SC, PC):
        u, k = PU[sc], PU[pc]; g = GS[pc].values; bg = wmean(g)
        rows.append({"Mô hình": nm, "AUC y_good": u.auc.mean(), "CI": "[%.3f, %.3f]" % tuple(ci_u(u.auc.values)),
                     "NDCG@10 (u)": u.ndcg.mean(), "CI ": "[%.3f, %.3f]" % tuple(ci_u(u.ndcg.values)),
                     "AUC mở video (theo user)": k.auc_click.mean(), "CI  ": "[%.3f, %.3f]" % tuple(ci_u(k.auc_click.values)),
                     "AUC mở video (trong phiên)": g.mean(), "CI   ": "[%.3f, %.3f]" % tuple(np.percentile(bg, [2.5, 97.5])),
                     "AUC mở video (cùng lượt hiển thị)": GB_[pc].mean() if has_b else np.nan,
                     "CI    ": ("[%.3f, %.3f]" % tuple(np.percentile(bmean(GB_[pc].values), [2.5, 97.5]))) if has_b else ""})
    R = pd.DataFrame(rows).set_index("Mô hình"); R.to_csv(out / "exp_session_results.csv", encoding="utf-8-sig")
    for nm, sc, pc in list(zip(names, SC, PC))[1:]:
        for lab, d in [("AUC y_good (theo user)", PU[sc].auc.values - PU[SC[0]].auc.values), ("NDCG@10 (theo user)", PU[sc].ndcg.values - PU[SC[0]].ndcg.values),
                       ("AUC mở video (theo user)", PU[pc].auc_click.values - PU[PC[0]].auc_click.values)]:
            lo, hi = ci_u(d); prow.append({"Mô hình": nm, "Chỉ số": lab, "Δ vs gốc": np.nanmean(d), "95% CI": f"[{lo:+.4f}, {hi:+.4f}]", "khác 0?": "có" if (lo > 0 or hi < 0) else "chưa chắc"})
        d = GS[pc].values - GS[PC[0]].values; lo, hi = np.percentile(wmean(d), [2.5, 97.5])
        prow.append({"Mô hình": nm, "Chỉ số": "AUC mở video (trong phiên)", "Δ vs gốc": d.mean(), "95% CI": f"[{lo:+.4f}, {hi:+.4f}]", "khác 0?": "có" if (lo > 0 or hi < 0) else "chưa chắc"})
        if has_b:
            d = GB_[pc].values - GB_[PC[0]].values; lo, hi = np.percentile(bmean(d), [2.5, 97.5])
            prow.append({"Mô hình": nm, "Chỉ số": "AUC mở video (cùng lượt hiển thị)", "Δ vs gốc": d.mean(), "95% CI": f"[{lo:+.4f}, {hi:+.4f}]", "khác 0?": "có" if (lo > 0 or hi < 0) else "chưa chắc"})
    P = pd.DataFrame(prow).set_index(["Mô hình", "Chỉ số"]); P.to_csv(out / "exp_session_pairs.csv", encoding="utf-8-sig")

    # ---- (3) AUC gộp theo nhóm lượt (cho thấy mức tăng nằm ở đâu) ----
    def pooled(g, c):
        y = g.y_click.values
        return roc_auc_score(y, g[c].values) if 0 < y.sum() < len(y) else np.nan
    Fte["Vị trí trong phiên"] = pd.cut(Fte.ss_pos, [-1, 0, 4, 19, 10**6], labels=["lượt đầu phiên", "lượt 2–5", "lượt 6–20", "từ lượt 21"])
    Fte["Trạng thái phiên"] = np.select([Fte.ss_last_open_same.isna(), Fte.ss_last_open_same == 1], ["chưa có lượt mở trước", "lượt mở gần nhất CÙNG category"], "lượt mở gần nhất KHÁC category")
    seg = []
    for sname in ["Vị trí trong phiên", "Trạng thái phiên"]:
        for lv, g in Fte.groupby(sname, observed=True):
            row = {"phân tầng": sname, "nhóm": lv, "số lượt": len(g), "tỉ lệ mở": g.y_click.mean(), "AUC gốc": pooled(g, PC[0])}
            for nm, pc in list(zip(names, PC))[1:]:
                row[f"Δ {nm}"] = pooled(g, pc) - row["AUC gốc"]
            seg.append(row)
    G = pd.DataFrame(seg); G.to_csv(out / "exp_session_segments.csv", index=False, encoding="utf-8-sig")

    # ---- (4) độ quan trọng của từng nhóm đặc trưng phiên trong mô hình tương ứng (hoán vị trên validation) ----
    rng = np.random.default_rng(0)
    V = Fva.iloc[rng.choice(len(Fva), min(20000, len(Fva)), replace=False)].reset_index(drop=True); irows = []
    for nm, cs, lab in [("M1 + tất cả đặc trưng phiên", SS_CAND, "theo ứng viên"), ("M1 + tất cả đặc trưng phiên", SS_STATE, "trạng thái phiên"),
                        ("M1 + chỉ đặc trưng theo ứng viên", SS_CAND, "theo ứng viên"), ("M1 + chỉ trạng thái phiên", SS_STATE, "trạng thái phiên")]:
        c_ = MOD[nm][0]; base = roc_auc_score(V.y_click, c_.predict(V)); V2 = V.copy(); V2[cs] = V[cs].values[rng.permutation(len(V))]
        irows.append({"Mô hình": nm, "Nhóm hoán vị": lab, "mất AUC mở video (gộp)": base - roc_auc_score(V2.y_click, c_.predict(V2))})
    I = pd.DataFrame(irows).set_index(["Mô hình", "Nhóm hoán vị"]); I.to_csv(out / "exp_session_importance.csv", encoding="utf-8-sig")


    # ---- (5) chẩn đoán: cùng một mô hình, cùng phép đo, trên ba nhóm dữ liệu (trong mẫu huấn luyện / validation / test) ----
    rngd = np.random.default_rng(0); uu = Ftr.user_id.unique()
    Ftr_sub = Ftr[Ftr.user_id.isin(rngd.choice(uu, min(1500, len(uu)), replace=False))].copy()
    drows = []
    for split, F in [("huấn luyện (trong mẫu)", Ftr_sub), ("validation (ngày 21)", Fva.copy()), ("test (ngày 22)", Fte)]:
        qs = []
        for i, nm in enumerate(names):
            F[f"q{i}"] = MOD[nm][0].predict(F); qs.append(f"q{i}")
        Gq, _ = group_auc(F, "y_click", qs, "sess")
        for i, nm in enumerate(names):
            drows.append({"Mô hình": nm, "Dữ liệu": split, "AUC mở video (trong phiên)": Gq[f"q{i}"].mean(), "AUC mở video (gộp)": roc_auc_score(F.y_click, F[f"q{i}"]), "số phiên": len(Gq)})
    D = pd.DataFrame(drows); D.to_csv(out / "exp_session_diag.csv", index=False, encoding="utf-8-sig")
    # ---- (6) mô tả từng ngày: cấu trúc phiên và quan hệ "mở sau khi vừa mở" có ổn định giữa các ngày không ----
    date_of = df.groupby("day_idx").p_date.first().to_dict(); dd = []
    for d in DAYS[1:]:
        g = FC[d]
        dd.append({"ngày": date_of[d], "số lượt": len(g), "số phiên": g.sess.nunique(), "lượt mỗi phiên": len(g) / g.sess.nunique(), "tỉ lệ mở": g.y_click.mean(),
                   "tỉ lệ mở sau video vừa mở": g[g.prev_click == 1].y_click.mean(), "tỉ lệ mở sau video không mở": g[g.prev_click == 0].y_click.mean(),
                   "tỉ lệ mở ở lượt ≥ 6 trong phiên": g[g.ss_pos >= 5].y_click.mean(),
                   "tỉ lệ lượt thuộc lượt hiển thị ≥ 2 video": (lambda z: z[z >= 2].sum() / z.sum())(g.groupby(["user_id", "exposed_time"]).size())})
    DD = pd.DataFrame(dd); DD.to_csv(out / "exp_session_days.csv", index=False, encoding="utf-8-sig")
    print("\n" + D.round(4).to_string(index=False) + "\n\n" + DD.round(4).to_string(index=False))
    print("\n" + R.round(4).to_string() + "\n\n" + P.round(4).to_string() + "\n\n" + G.round(4).to_string(index=False) + "\n\n" + I.round(4).to_string())
    print(f"\nXong sau {time.time() - t0:.0f}s. Đã ghi {out}/exp_session_*.csv")


if __name__ == "__main__":
    main()
