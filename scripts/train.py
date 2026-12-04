#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bước 3: kiểm chứng video đã tải, huấn luyện mô hình hai pha và đánh giá.

  (a) So thời lượng mp4 đã tải với `duration` trong log (ngưỡng 0,3 giây)  ->  processed/prototype_catalog_verified.csv
  (b) Huấn luyện M1 (P(mở) × độ sâu) và các đối chứng M0, M0u, M1c, baseline; bootstrap theo user; độ quan trọng nhóm đặc trưng;
      phát lại theo ngày; cold-start  ->  processed/b1/ (models.pkl và các CSV mà notebooks/eda.ipynb đọc)

Chạy:  python scripts/train.py            [--skip-verify] [--skip-eval]
"""
import argparse, json, math, os, pickle, re, subprocess, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prototype"))
import recsys_features as rf
import recsys_runtime as rt

try:
    import lightgbm as lgb
    HAVE_LGB = True
except Exception:
    HAVE_LGB = False
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor


def log(*a):
    print(*a, flush=True)


def load(proc, name):
    p = proc / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.read_pickle(proc / f"{name}.pkl")


# ============================================================================= (a) kiểm chứng video
def mp4_duration(path):
    try:
        o = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, timeout=60)
        return float(o.stdout.strip())
    except Exception:
        pass
    try:
        import cv2
        cap = cv2.VideoCapture(str(path)); fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT); cap.release()
        return n / fps if fps else np.nan
    except Exception:
        return np.nan


def verify_videos(proc, mp4_dir, durations_csv, min_inter):
    link, imap = load(proc, "catalog_link"), load(proc, "items_map")
    if durations_csv:
        dur_raw = pd.read_csv(durations_csv).rename(columns={"duration": "mp4_duration"})
    else:
        rows = [(int(m.group(1)), mp4_duration(mp4_dir / fn)) for fn in sorted(os.listdir(mp4_dir))
                if (m := re.fullmatch(r"(\d+)\.mp4", fn))] if mp4_dir.exists() else []
        dur_raw = pd.DataFrame(rows, columns=["raw_video_id", "mp4_duration"])
    dur_raw = dur_raw.dropna()
    if dur_raw.empty:
        log("  Chưa đo được mp4 nào (thiếu ffprobe/opencv hoặc chưa tải video): bỏ qua kiểm chứng.")
        return False
    dur_by_pid = link.drop_duplicates("source_pid").set_index("source_pid")["duration"]
    pid_by_vid = imap.dropna(subset=["source_pid"]).set_index("video_id")["source_pid"].astype("int64")
    claim = imap.dropna(subset=["raw_video_id"]).drop_duplicates("raw_video_id").set_index("raw_video_id")
    out = []
    for k, d in zip(dur_raw.raw_video_id.astype(int), dur_raw.mp4_duration):
        center = int(claim.loc[k, "video_id"]) if k in claim.index else k
        row = dict(raw_video_id=k, mp4_duration=d, center_video_id=center, status="không có trong bảng ánh xạ", best_shift=np.nan)
        if k in claim.index:
            cd = dur_by_pid.get(int(claim.loc[k, "source_pid"]), np.nan)
            diff = abs(cd - d) if pd.notna(cd) else np.nan
            row["status"] = "KHỚP" if diff < 0.3 else ("gần" if diff < 1.0 else "LỆCH")
        if row["status"] != "KHỚP":                             # thử video lân cận ±5
            best = (None, 1e9)
            for s in range(-5, 6):
                if center + s in pid_by_vid.index:
                    dd = dur_by_pid.get(int(pid_by_vid.loc[center + s]), np.nan)
                    if pd.notna(dd) and abs(dd - d) < best[1]:
                        best = (s, abs(dd - d))
            if best[0] is not None and best[1] < 0.3:
                row["best_shift"] = best[0]
        out.append(row)
    V = pd.DataFrame(out)
    log("  kết quả kiểm chứng thời lượng:", V.status.value_counts().to_dict(), "| nhận lại nhờ video lân cận:", int(V.best_shift.notna().sum()))
    V["recovered"] = (V.status != "KHỚP") & V.best_shift.notna()
    V = V[(V.status == "KHỚP") | V.recovered].copy()
    V["video_id_final"] = np.where(V.recovered, V.center_video_id + V.best_shift, V.center_video_id).astype("int64")
    V["source_pid_final"] = V.video_id_final.map(pid_by_vid)
    V = V.dropna(subset=["source_pid_final"]).drop_duplicates("source_pid_final")
    V["source_pid_final"] = V.source_pid_final.astype("int64")
    fin = V[["raw_video_id", "video_id_final", "source_pid_final", "mp4_duration", "recovered"]].merge(
        link.drop(columns=["raw_video_id", "video_id", "raw_offset", "raw_dup", "raw_known_bad"]), left_on="source_pid_final", right_on="source_pid")
    fin = fin[(fin.n_inter >= min_inter) & ~fin.multi_root & ~fin.attr_conflict]
    cols = ["source_pid", "video_id_final", "raw_video_id", "mp4_duration", "recovered", "title", "caption", "root_id", "root_name_cn",
            "leaf_cat", "duration", "n_inter", "n_click", "caption_bad", "asr_empty", "asr_hallucinated"]
    fin[[c for c in cols if c in fin.columns]].to_csv(proc / "prototype_catalog_verified.csv", index=False, encoding="utf-8-sig")
    log(f"  danh mục cuối: {len(fin)} video -> processed/prototype_catalog_verified.csv")
    return True


# ============================================================================= (b) mô hình
def fit_model(task, Ftr, ytr, cols, Fva=None, yva=None, n_trees=None, seed=0):
    Xtr = rt.make_X(Ftr, cols)
    if HAVE_LGB:
        params = dict(objective="binary" if task == "clf" else "regression", learning_rate=0.05, num_leaves=63,
                      min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                      lambda_l2=5.0, verbose=-1, seed=seed)
        cats = [c for c in cols if c in rf.CAT_FEATURES]
        dtr = lgb.Dataset(Xtr, np.asarray(ytr), categorical_feature=cats)
        if Fva is not None and n_trees is None:
            dva = lgb.Dataset(rt.make_X(Fva, cols), np.asarray(yva), reference=dtr)
            m = lgb.train(params, dtr, 1500, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
            best = m.best_iteration
        else:
            best = n_trees or 300
            m = lgb.train(params, dtr, best)
        return rt.GB(m, cols, "lgb", task, best)
    Est = HistGradientBoostingClassifier if task == "clf" else HistGradientBoostingRegressor
    est = Est(max_iter=n_trees or 300, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0,
              categorical_features=[c in rf.CAT_FEATURES for c in cols], early_stopping=(n_trees is None), n_iter_no_change=20, random_state=seed)
    est.fit(Xtr.astype("float32"), np.asarray(ytr))
    return rt.GB(est, cols, "hgb", task, getattr(est, "n_iter_", n_trees))


def train_two_phase(Ftr, cols, Fva=None, n_trees=None):
    clf = fit_model("clf", Ftr, Ftr.y_click, cols, Fva, None if Fva is None else Fva.y_click, None if n_trees is None else n_trees[0])
    tc = Ftr[Ftr.y_click == 1]; vc = None if Fva is None else Fva[Fva.y_click == 1]
    reg = fit_model("reg", tc, tc.sat, cols, vc, None if vc is None else vc.sat, None if n_trees is None else n_trees[1])
    return clf, reg


def score_two_phase(clf, reg, F):
    p = clf.predict(F); s = np.clip(reg.predict(F), 0, 1)
    return p * (0.2 + 0.8 * s), p, s


def per_user_eval(F, score_cols, users, k=10, seed=0):
    rng = np.random.default_rng(seed)
    sub = F[F.user_id.isin(users)]; groups = sub.groupby("user_id").indices
    out = {c: {"auc": [], "ndcg": [], "auc_click": []} for c in score_cols}; uids = []
    S = {c: sub[c].values for c in score_cols}; yg, yc, gain = sub.y_good.values, sub.y_click.values, sub.u.values
    for u, idx in groups.items():
        y, c, gn = yg[idx], yc[idx], gain[idx]; uids.append(u)
        disc = 1 / np.log2(np.arange(2, min(k, len(idx)) + 2)); ideal = (np.sort(gn)[::-1][:k] * disc[:min(k, len(idx))]).sum()
        for col in score_cols:
            s = S[col][idx] + rng.normal(0, 1e-9, len(idx)); order = np.argsort(-s)[:k]
            out[col]["auc"].append(roc_auc_score(y, s))
            out[col]["ndcg"].append((gn[order] * disc[:len(order)]).sum() / ideal if ideal > 0 else np.nan)
            out[col]["auc_click"].append(roc_auc_score(c, s) if 0 < c.sum() < len(c) else np.nan)
    return {col: pd.DataFrame(v, index=uids) for col, v in out.items()}


def eligible_users(F, max_users, min_items=5, seed=0):
    st = F.groupby("user_id").y_good.agg(["size", "sum"])
    ok = st[(st["size"] >= min_items) & (st["sum"] > 0) & (st["sum"] < st["size"])].index.to_numpy()
    if len(ok) > max_users:
        ok = np.random.default_rng(seed).choice(ok, max_users, replace=False)
    return np.sort(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("DATA_FOLDER", str(ROOT / "tsinghua_dataset")))
    ap.add_argument("--min-interactions", type=int, default=30)
    ap.add_argument("--durations-csv", default=None, help="CSV raw_video_id,duration thay cho việc đo mp4 bằng ffprobe/opencv")
    ap.add_argument("--skip-verify", action="store_true", help="bỏ kiểm chứng video (chưa tải mp4)")
    ap.add_argument("--skip-eval", action="store_true", help="chỉ huấn luyện và lưu M1, bỏ đánh giá, phát lại, cold-start")
    ap.add_argument("--max-eval-users", type=int, default=4000)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    data = Path(a.data); proc = data / "processed"; out_dir = proc / "b1"; out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    if not a.skip_verify:
        log("[1/2] Kiểm chứng video đã tải")
        verify_videos(proc, data / "mp4_sample", a.durations_csv, a.min_interactions)

    log(f"[2/2] Huấn luyện ({'LightGBM' if HAVE_LGB else 'HistGradientBoosting'})")
    inter, videos, users, vtags = (load(proc, n) for n in ["interactions", "videos", "users", "video_tags"])
    main_ = inter[~inter["fmt_lower"]] if "fmt_lower" in inter.columns else inter
    main_ = main_.copy()
    for c in ["root_id", "duration", "author_id"]:
        if c not in main_.columns:
            main_ = main_.merge(videos[["pid", c]], on="pid", how="left")
    df, ENC = rf.prepare_df(main_, videos, users)
    VT, _ = rf.make_vt(vtags, df.pid.unique())
    rt.CAT_LEVELS.clear(); rt.CAT_LEVELS.update({c: sorted(df[c].dropna().unique().tolist()) for c in rf.CAT_FEATURES})
    DAYS = sorted(df.day_idx.unique().tolist()); TEST_DAY, VAL_DAY = DAYS[-1], DAYS[-2]; TRAIN_DAYS = DAYS[1:-2]
    date_of = df.groupby("day_idx").p_date.first().to_dict()
    log(f"  {len(df):,} tương tác | huấn luyện {TRAIN_DAYS} | validation {VAL_DAY} | test {TEST_DAY} ({date_of[TEST_DAY]})")

    t0 = time.time(); FC = {}
    for d in DAYS[1:]:
        FC[d] = rf.build_features(df, VT, d); print(f"  đặc trưng ngày {d}: {len(FC[d]):,} dòng ({time.time() - t0:.0f}s)", end="\r", flush=True)
    print()
    Ftr = pd.concat([FC[d] for d in TRAIN_DAYS], ignore_index=True); Fva, Fte = FC[VAL_DAY], FC[TEST_DAY].copy()

    m1_clf, m1_reg = train_two_phase(Ftr, rf.FEATURES, Fva)
    NT = (m1_clf.best, m1_reg.best)
    log(f"  M1 huấn luyện xong ({time.time() - t0:.0f}s), số cây: click {NT[0]}, độ sâu {NT[1]}")

    if not a.skip_eval:
        m0 = fit_model("clf", Ftr, Ftr.y_good, rf.FEATURES, Fva, Fva.y_good)
        m0u = fit_model("reg", Ftr, Ftr.u, rf.FEATURES, Fva, Fva.u)
        rng = np.random.default_rng(0)
        Fte["s_random"] = rng.random(len(Fte)); Fte["s_pop"] = Fte.it_ln; Fte["s_item"] = Fte.it_gr
        Fte["s_usercat"] = Fte.ur_gr; Fte["s_hybrid"] = Fte.ur_gr + Fte.it_gr
        Fte["s_M0"], Fte["s_M0u"] = m0.predict(Fte), m0u.predict(Fte)
        Fte["s_M1"], Fte["p_click"], Fte["s_hat"] = score_two_phase(m1_clf, m1_reg, Fte); Fte["s_M1c"] = Fte.p_click
        METHODS = {"Ngẫu nhiên": "s_random", "Phổ biến (hiển thị trước đó)": "s_pop", "Tỉ lệ y_good của video": "s_item",
                   "Hồ sơ user × category": "s_usercat", "Lai (user×category + video)": "s_hybrid",
                   "M0: một pha, nhãn y_good": "s_M0", "M0u: một bộ hồi quy trên u": "s_M0u", "M1c: chỉ P(mở)": "s_M1c", "M1: hai pha": "s_M1"}
        EU = eligible_users(Fte, a.max_eval_users); PU = per_user_eval(Fte, list(METHODS.values()), EU)
        BI = np.random.default_rng(123).integers(0, len(EU), size=(a.n_boot, len(EU)))
        ci = lambda x: np.percentile(np.nanmean(x[BI], axis=1), [2.5, 97.5])
        rows = []
        for name, col in METHODS.items():
            d = PU[col]; la, ha = ci(d.auc.values); ln, hn = ci(d.ndcg.values); lc, hc = ci(d.auc_click.values)
            rows.append({"Phương pháp": name, "AUC y_good": np.nanmean(d.auc), "CI": f"[{la:.3f}, {ha:.3f}]",
                         "NDCG@10 (u)": np.nanmean(d.ndcg), "CI ": f"[{ln:.3f}, {hn:.3f}]",
                         "AUC click": np.nanmean(d.auc_click), "CI  ": f"[{lc:.3f}, {hc:.3f}]"})
        RES = pd.DataFrame(rows).set_index("Phương pháp"); RES.to_csv(out_dir / "results_test.csv", encoding="utf-8-sig")
        log("\n" + RES.round(4).to_string() + "\n")
        pairs = [("M1: hai pha", "Lai (user×category + video)"), ("M0: một pha, nhãn y_good", "Lai (user×category + video)"),
                 ("M1: hai pha", "M0: một pha, nhãn y_good"), ("M1: hai pha", "M0u: một bộ hồi quy trên u"),
                 ("M1: hai pha", "M1c: chỉ P(mở)"), ("Hồ sơ user × category", "Phổ biến (hiển thị trước đó)")]
        prow = []
        for a_, b_ in pairs:
            for metric, label in [("auc", "AUC y_good"), ("ndcg", "NDCG@10")]:
                x = PU[METHODS[a_]][metric].values - PU[METHODS[b_]][metric].values; lo, hi = ci(x)
                prow.append({"So sánh": f"{a_} − {b_}", "Chỉ số": label, "Δ": np.nanmean(x), "95% CI": f"[{lo:.4f}, {hi:.4f}]",
                             "khác 0?": "có" if (lo > 0 or hi < 0) else "chưa chắc"})
        pd.DataFrame(prow).set_index(["So sánh", "Chỉ số"]).to_csv(out_dir / "pairs_test.csv", encoding="utf-8-sig")

        # --- theo độ dài lịch sử user và độ phổ biến trước đó của video ---
        pooled = lambda g, c: roc_auc_score(g.y_good, g[c]) if 0 < g.y_good.sum() < len(g) else np.nan
        Fs = Fte.copy()
        Fs["user_hist"] = pd.cut(np.expm1(Fs.us_ln), [-1, 0, 19, 99, 10**7], labels=["0 (user mới)", "1-19", "20-99", "≥100"])
        Fs["item_hist"] = pd.cut(np.expm1(Fs.it_ln), [-1, 0, 4, 19, 10**7], labels=["0 (video mới)", "1-4", "5-19", "≥20"])
        for seg in ["user_hist", "item_hist"]:
            tab = Fs.groupby(seg, observed=True).apply(lambda g: pd.Series({"số dòng": len(g), "tỉ lệ y_good": g.y_good.mean(),
                        **{n: pooled(g, c) for n, c in {"Lai": "s_hybrid", "M0": "s_M0", "M1": "s_M1", "Video y_good": "s_item"}.items()}}))
            tab.to_csv(out_dir / f"segments_{seg}.csv", encoding="utf-8-sig")

        # --- độ quan trọng theo nhóm đặc trưng (hoán vị cả nhóm trên validation) ---
        F_ = rf.FEATURES
        GROUPS = {
            "Video: thống kê hiển thị (it_)": [c for c in F_ if c.startswith("it_")],
            "Tác giả (au_)": [c for c in F_ if c.startswith("au_")] + ["lfans"],
            "Category (rt_, lf_, root_c, mức)": [c for c in F_ if c.startswith(("rt_", "lf_"))] + ["root_c", "leaf_level", "multi_root"],
            "Tag nội dung (tg_, số tag)": [c for c in F_ if c.startswith("tg_")] + ["n_tags", "n_content_tags"],
            "User: thống kê chung (us_, u_)": [c for c in F_ if c.startswith(("us_", "u_")) and c != "u_ldur"] + ["u_ldur", "dur_diff"],
            "User × category (ur_)": [c for c in F_ if c.startswith("ur_")], "User × tác giả (ua_)": [c for c in F_ if c.startswith("ua_")],
            "Ngữ cảnh: giờ (uh_, hour)": [c for c in F_ if c.startswith("uh_")] + ["hour"],
            "Độ dài video (ldur)": ["ldur"], "Nhân khẩu học": rf.DEMO}
        assert set(sum(GROUPS.values(), [])) >= set(F_)
        rng = np.random.default_rng(0)
        S = Fva.iloc[rng.choice(len(Fva), min(20000, len(Fva)), replace=False)].reset_index(drop=True)
        base_auc = roc_auc_score(S.y_click, m1_clf.predict(S)); sc = S[S.y_click == 1].index
        base_r = np.corrcoef(np.clip(m1_reg.predict(S.loc[sc]), 0, 1), S.loc[sc, "sat"])[0, 1]
        irows = []
        for g, cols in GROUPS.items():
            S2 = S.copy(); S2[cols] = S[cols].values[rng.permutation(len(S))]
            S3 = S.loc[sc].copy(); S3[cols] = S3[cols].values[rng.permutation(len(S3))]
            irows.append({"Nhóm": g, "số đặc trưng": len(cols), "mất AUC click": base_auc - roc_auc_score(S2.y_click, m1_clf.predict(S2)),
                          "mất tương quan độ sâu": base_r - np.corrcoef(np.clip(m1_reg.predict(S3), 0, 1), S3.sat)[0, 1]})
        pd.DataFrame(irows).set_index("Nhóm").sort_values("mất AUC click", ascending=False).to_csv(out_dir / "group_importance.csv", encoding="utf-8-sig")

        # --- học liên tục: phát lại 3 ngày cuối ---
        EVAL_DAYS = DAYS[-3:]; FREEZE = EVAL_DAYS[0]; TRAIN_A = [d for d in DAYS[1:] if d < FREEZE]
        two = lambda days: train_two_phase(pd.concat([FC[d] for d in days], ignore_index=True), rf.FEATURES, n_trees=NT)
        model_A = two(TRAIN_A); rep = []
        for d in EVAL_DAYS:
            F_B = FC[d].copy(); F_A = F_B if d == FREEZE else rf.build_features(df, VT, d, cutoff=FREEZE)
            F_B["s_A"] = score_two_phase(*model_A, F_A)[0]; F_B["s_B"] = score_two_phase(*model_A, F_B)[0]
            mC = model_A if d == FREEZE else two([x for x in DAYS[1:] if x < d])
            F_B["s_C"] = score_two_phase(*mC, F_B)[0]; F_B["s_hybrid"] = F_B.ur_gr + F_B.it_gr
            us = eligible_users(F_B, a.max_eval_users); pu = per_user_eval(F_B, ["s_A", "s_B", "s_C", "s_hybrid"], us)
            for k_, n_ in [("s_A", "A: đóng băng"), ("s_B", "B: cập nhật hồ sơ"), ("s_C", "C: huấn luyện lại hằng ngày"), ("s_hybrid", "Lai (baseline)")]:
                rep.append({"ngày": date_of[d], "chiến lược": n_, "AUC y_good": pu[k_].auc.mean(), "NDCG@10": pu[k_].ndcg.mean(), "số user": len(us)})
            print(f"  phát lại ngày {d} xong", end="\r", flush=True)
        print(); pd.DataFrame(rep).to_csv(out_dir / "replay.csv", index=False, encoding="utf-8-sig")

        # --- cold-start: giữ k lượt đầu của user ---
        nodemo = [c for c in rf.FEATURES if c not in rf.DEMO]
        n1c, n1r = train_two_phase(Ftr, nodemo, Fva)
        past_n = df[df.day_idx < TEST_DAY].groupby("user_id").size()
        Fc = Fte[Fte.user_id.isin(past_n[past_n >= 30].index)]; us_cs = eligible_users(Fc, a.max_eval_users); cs = []
        for k in [0, 3, 10, 30, None]:
            Fk = Fte if k is None else rf.build_features(df, VT, TEST_DAY, user_k=k)
            Fk = Fk[Fk.user_id.isin(us_cs)].copy()
            Fk["s_full"] = score_two_phase(m1_clf, m1_reg, Fk)[0]; Fk["s_nodemo"] = score_two_phase(n1c, n1r, Fk)[0]
            Fk["s_item"] = Fk.it_gr; Fk["s_hyb"] = Fk.ur_gr + Fk.it_gr
            pu = per_user_eval(Fk, ["s_full", "s_nodemo", "s_item", "s_hyb"], us_cs)
            for col, nm in [("s_full", "M1 đầy đủ"), ("s_nodemo", "M1 không nhân khẩu học"), ("s_item", "Chỉ chất lượng video"), ("s_hyb", "Lai (baseline)")]:
                cs.append({"k": "toàn bộ" if k is None else k, "mô hình": nm, "AUC y_good": pu[col].auc.mean(), "NDCG@10": pu[col].ndcg.mean()})
            print(f"  cold-start k={k} xong", end="\r", flush=True)
        print(); pd.DataFrame(cs).to_csv(out_dir / "coldstart.csv", index=False, encoding="utf-8-sig")

    # --- mô hình cuối: huấn luyện lại trên cả ngày validation, số cây cố định ---
    fc, fr = train_two_phase(pd.concat([Ftr, Fva], ignore_index=True), rf.FEATURES, n_trees=NT)
    with open(out_dir / "models.pkl", "wb") as f:
        pickle.dump({"clf": fc, "reg": fr, "features": rf.FEATURES, "cat_features": rf.CAT_FEATURES, "cat_levels": rt.CAT_LEVELS,
                     "smoothing": rf.M, "ms": rf.MS, "kind": "lgb" if HAVE_LGB else "hgb"}, f)
    json.dump({"features": rf.FEATURES, "train_days": TRAIN_DAYS, "val_day": VAL_DAY, "test_day": TEST_DAY, "n_trees": list(NT),
               "utility": "u = 0 neu khong mo; 0.2 + 0.8 * sat neu mo", "score": "p_click * (0.2 + 0.8 * sat_hat)"},
              open(out_dir / "b1_config.json", "w"), ensure_ascii=False, indent=2)
    log(f"Xong sau {time.time() - t_start:.0f}s. Đã lưu {out_dir}/models.pkl. Chạy prototype: cd prototype && python app.py")


if __name__ == "__main__":
    main()
