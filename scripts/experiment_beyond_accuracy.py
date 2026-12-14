#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Thí nghiệm: đánh giá ngoài độ chính xác (coverage, diversity, novelty) và đánh đổi với NDCG.

Bảng kết quả của train.py chỉ đo độ chính xác (AUC, NDCG@10). Một hệ có độ chính xác cao vẫn có thể chỉ gợi ý một nhóm nhỏ
video phổ biến, cùng một category. Thí nghiệm này trả lời hai câu hỏi:
  1. Ngoài độ chính xác, M1 khác các phương pháp đơn giản (phổ biến, lai, ngẫu nhiên) ra sao về độ phủ, độ đa dạng, độ mới lạ?
  2. Hai cơ chế đặt tay trong prototype (nhân hệ số phạt 0,85 khi trùng category; 15% suất khám phá) đổi được bao nhiêu độ đa
     dạng, và phải trả bao nhiêu NDCG?

Hai thiết lập:
  (a) Log ngày test: với mỗi user, xếp top-K trong các video user ĐÃ được hiển thị ở ngày test. Chỉ ở đây biết user thích video
      nào, nên đo được NDCG cùng lúc với diversity/novelty trên cùng một danh sách (đo đánh đổi).
  (b) Kho video của prototype: xếp top-K trong toàn bộ danh mục prototype (bỏ video user đã xem), giả định user mở app lúc --hour.
      Không có nhãn đúng/sai, chỉ đo coverage/diversity/novelty, nhưng không bị giới hạn bởi tập video nền tảng gốc đã chọn hiển thị.

Chỉ số (trên top-K, mặc định K = 10):
  NDCG@K    giống train.py (lợi ích u = 0 nếu không mở; 0,2 + 0,8 × độ sâu nếu mở)
  Diversity trung bình trên các cặp video trong danh sách: 1 nếu khác category gốc, 0 nếu cùng (intra-list diversity)
  Novelty   trung bình −log2 p(video), p = (số lượt hiển thị trước ngày test + 1) / (tổng lượt + số video)
  Coverage  số video khác nhau xuất hiện trong top-K của mọi user / số video ứng viên (chỉ số của cả hệ, không có CI)
Khoảng tin cậy 95%: bootstrap theo user, giống train.py.

Chỉ dùng mô hình đã huấn luyện (processed/b1/models.pkl), không huấn luyện gì; không sửa file nào khác.
Chạy:  python scripts/experiment_beyond_accuracy.py            (cần đã chạy prepare_data.py và train.py)
Đầu ra: processed/b1/exp_beyond_methods.csv, exp_beyond_tradeoff.csv, exp_beyond_catalog.csv, exp_beyond_tradeoff.png
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prototype")); sys.path.insert(0, str(ROOT / "scripts"))
import recsys_features as rf
import recsys_runtime as rt
import train as T

PENALTIES = [1.0, 0.85, 0.7, 0.5]          # hệ số nhân điểm cho mỗi video cùng category đã có trong danh sách (1,0 = không phạt)
EXPLORES = [0.0, 0.15, 0.30]               # tỉ lệ suất khám phá trong top-K
DEMO = (0.85, 0.15)                        # cấu hình prototype đang dùng (recsys_runtime.Store.feed)
# (tên hiển thị, điểm dùng để xếp, hệ số phạt, tỉ lệ khám phá)
METHODS = [("M1 (xếp theo điểm)", "M1", 1.0, 0.0),
           ("M1 + đa dạng hoá của prototype (phạt 0,85; khám phá 15%)", "M1", *DEMO),
           ("Phổ biến (hiển thị trước đó)", "pop", 1.0, 0.0),
           ("Lai (user×category + video)", "hyb", 1.0, 0.0),
           ("Ngẫu nhiên", "rand", 1.0, 0.0)]


# ----------------------------------------------------------------------------- xếp top-K giống prototype
def rerank(score, roots, it_ln, k, penalty=1.0, explore=0.0, rng=None):
    """Chép logic chọn video của recsys_runtime.Store.feed (để đổi được tham số mà không sửa file đó).

    Tham lam: mỗi bước lấy video có score × penalty^(số video cùng category đã chọn) lớn nhất. Sau đó chèn
    round(k × explore) suất khám phá: chọn ngẫu nhiên trong các video ít được hiển thị nhất còn lại (it_ln nhỏ nhất),
    đặt rải từ vị trí thứ 3. Trả về chỉ số (trong mảng đầu vào) của các video theo thứ tự hiển thị.
    """
    n = len(score); k = min(k, n)
    n_exp = int(round(k * explore))
    _, rinv = np.unique(roots, return_inverse=True)
    used = np.zeros(rinv.max() + 1)
    avail = np.ones(n, dtype=bool)
    order = []
    for _ in range(k - n_exp):
        adj = np.where(avail, score * penalty ** used[rinv], -np.inf)
        i = int(np.argmax(adj)); order.append(i); avail[i] = False; used[rinv[i]] += 1
    if n_exp and avail.any():
        rem = np.flatnonzero(avail)
        cold = rem[np.argsort(it_ln[rem], kind="stable")][: max(n_exp * 4, 8)]
        picks = rng.choice(cold, size=min(n_exp, len(cold)), replace=False)
        slots = np.linspace(2, max(len(order), 3), len(picks)).astype(int)
        for sl, i in zip(slots, picks):
            order.insert(int(min(sl, len(order))), int(i))
    return np.asarray(order, dtype=int)


# ----------------------------------------------------------------------------- chỉ số
def ndcg_at_k(gain_all, gain_list, k):
    """Đúng công thức của train.per_user_eval."""
    disc = 1 / np.log2(np.arange(2, k + 2))
    ideal = (np.sort(gain_all)[::-1][:k] * disc[: min(k, len(gain_all))]).sum()
    return (gain_list * disc[: len(gain_list)]).sum() / ideal if ideal > 0 else np.nan


def intra_list_diversity(roots):
    """Tỉ lệ cặp video khác category gốc trong danh sách."""
    L = len(roots)
    if L < 2:
        return np.nan
    _, c = np.unique(roots, return_counts=True)
    return 1 - (c * (c - 1)).sum() / (L * (L - 1))


def run_lists(groups, S, pids, roots, it_ln, nov, k, configs, rng, gain=None):
    """Với mỗi user và mỗi cấu hình: xếp top-K rồi tính chỉ số. Trả về {tên: DataFrame theo user}, {tên: tập pid đã gợi ý}."""
    per = {c[0]: [] for c in configs}; shown = {c[0]: set() for c in configs}
    for u, idx in groups.items():
        for name, key, pen, exp in configs:
            top = idx[rerank(S[key][idx], roots[idx], it_ln[idx], k, pen, exp, rng)]
            row = {"user_id": u, "ild": intra_list_diversity(roots[top]), "nov": nov[top].mean()}
            if gain is not None:
                row["ndcg"] = ndcg_at_k(gain[idx], gain[top], k)
            per[name].append(row); shown[name].update(pids[top].tolist())          # đếm theo video, không theo dòng
    return {n: pd.DataFrame(v).set_index("user_id") for n, v in per.items()}, shown


# ----------------------------------------------------------------------------- tiện ích
def method_scores(clf, reg, F, rng):
    """Bốn cách chấm điểm, định nghĩa như train.py; cộng nhiễu rất nhỏ để phá hoà điểm.

    Hoà điểm xảy ra thật: cùng một video hiển thị 2 lần cho cùng user trong ngày test có cùng đặc trưng nên cùng điểm.
    Nhiễu 1e-6 (lớn hơn nhiễu 1e-9 của train.per_user_eval) để thứ tự do script này quyết định và kiểm tra NDCG khớp được.
    """
    p = clf.predict(F); s = np.clip(reg.predict(F), 0, 1)
    S = {"M1": p * (0.2 + 0.8 * s), "pop": F.it_ln.values.astype(float), "hyb": (F.ur_gr + F.it_gr).values.astype(float),
         "rand": rng.random(len(F))}
    return {k: v + rng.normal(0, 1e-6, len(v)) for k, v in S.items()}


def add_model_cols(F, src, models):
    """Mô hình cũ (huấn luyện khi còn `weekday`) cần cột không có trong rf.FEATURES: lấy từ khung gốc cùng chỉ số dòng."""
    for c in set(models[0].cols) | set(models[1].cols):
        if c not in F.columns and c in src.columns:
            F[c] = src.loc[F.index, c].values
    return F


def ci_text(x, BI):
    lo, hi = np.percentile(np.nanmean(x[BI], axis=1), [2.5, 97.5])
    return f"[{lo:.3f}, {hi:.3f}]"


def summarize(res, shown, n_cand, BI, with_ndcg):
    rows = []
    for name, d in res.items():
        r = {"Phương pháp": name}
        if with_ndcg:
            r["NDCG@10"] = d.ndcg.mean(); r["CI"] = ci_text(d.ndcg.values, BI)
        r["Diversity"] = d.ild.mean(); r["CI "] = ci_text(d.ild.values, BI)
        r["Novelty"] = d.nov.mean(); r["CI  "] = ci_text(d.nov.values, BI)
        r["Coverage"] = len(shown[name]) / n_cand
        rows.append(r)
    return pd.DataFrame(rows).set_index("Phương pháp")


def plot_tradeoff(TR, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("  (không có matplotlib: bỏ qua hình)"); return
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for exp, mk in zip(EXPLORES, ["o", "s", "^"]):
        s = TR[TR["khám phá"] == exp]
        ax.plot(s.Diversity, s["NDCG@10"], marker=mk, label=f"khám phá {exp:.0%}")
        for _, r in s.iterrows():
            ax.annotate(f"{r['hệ số phạt']:g}", (r.Diversity, r["NDCG@10"]), textcoords="offset points", xytext=(5, 3), fontsize=8)
    d = TR[(TR["hệ số phạt"] == DEMO[0]) & (TR["khám phá"] == DEMO[1])].iloc[0]
    ax.scatter([d.Diversity], [d["NDCG@10"]], s=220, facecolors="none", edgecolors="red", label="cấu hình prototype")
    ax.set(xlabel="Diversity (tỉ lệ cặp khác category trong top-10)", ylabel="NDCG@10",
           title="Đánh đổi độ chính xác – độ đa dạng (số cạnh điểm: hệ số phạt)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- chính
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("DATA_FOLDER", str(ROOT / "tsinghua_dataset")))
    ap.add_argument("--models", default=None, help="mặc định <data>/processed/b1/models.pkl")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-eval-users", type=int, default=4000)
    ap.add_argument("--max-catalog-users", type=int, default=1000, help="số user cho thiết lập (b)")
    ap.add_argument("--hour", type=int, default=20, help="giờ giả định user mở app trong thiết lập (b)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--tag", default="", help="hậu tố tên file đầu ra, ví dụ _mo_hinh_cu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    proc = Path(a.data) / "processed"; out = proc / "b1"; out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed); t0 = time.time()

    # --- 1. dữ liệu và mô hình (giống train.py / experiment_session.py) ---
    inter, videos, users, vtags = (T.load(proc, n) for n in ["interactions", "videos", "users", "video_tags"])
    main_ = (inter[~inter["fmt_lower"]] if "fmt_lower" in inter.columns else inter).copy()
    for c in ["root_id", "duration", "author_id"]:
        if c not in main_.columns:
            main_ = main_.merge(videos[["pid", c]], on="pid", how="left")
    df, _ = rf.prepare_df(main_, videos, users)
    VT, _ = rf.make_vt(vtags, df.pid.unique())
    pack = rt.load_models(a.models or str(out / "models.pkl"))      # đặt luôn rt.CAT_LEVELS theo mô hình
    clf, reg = pack["clf"], pack["reg"]
    DAYS = sorted(df.day_idx.unique().tolist()); TEST = DAYS[-1]
    past = df[df.day_idx < TEST]
    cnt = past.groupby("pid").size()
    p_vid = (cnt.reindex(df.pid.unique()).fillna(0) + 1) / (len(past) + df.pid.nunique())
    NOV = -np.log2(p_vid)                                           # độ mới lạ của từng video, chỉ dùng thông tin trước ngày test
    print(f"Dữ liệu: {len(df):,} tương tác, ngày test {TEST}; mô hình {len(clf.cols)} đặc trưng ({time.time() - t0:.0f}s)")

    # --- 2. thiết lập (a): log ngày test ---
    Fte = add_model_cols(rf.build_features(df, VT, TEST), df, (clf, reg))
    EU = T.eligible_users(Fte, a.max_eval_users, seed=a.seed)
    sub = Fte[Fte.user_id.isin(EU)].reset_index(drop=True)
    S = method_scores(clf, reg, sub, rng)
    roots = sub.pid.map(df.drop_duplicates("pid").set_index("pid").root_id).values
    it_ln, nov, gain = sub.it_ln.values, sub.pid.map(NOV).values, sub.u.values
    groups = sub.groupby("user_id").indices
    n_cand = sub.pid.nunique()
    BI = np.random.default_rng(123).integers(0, len(groups), size=(a.n_boot, len(groups)))

    pidsA = sub.pid.values
    resA, shownA = run_lists(groups, S, pidsA, roots, it_ln, nov, a.k, METHODS, rng, gain)
    RA = summarize(resA, shownA, n_cand, BI, True)
    RA.to_csv(out / f"exp_beyond_methods{a.tag}.csv", encoding="utf-8-sig")

    # kiểm tra: M1 không phạt, không khám phá phải cho đúng NDCG của train.per_user_eval
    sub["s_M1"] = S["M1"]
    ref = T.per_user_eval(sub, ["s_M1"], EU, k=a.k)["s_M1"].ndcg
    diff = float(np.nanmax(np.abs(resA[METHODS[0][0]].ndcg.reindex(ref.index).values - ref.values)))
    print(f"Kiểm tra: NDCG của M1 so với train.per_user_eval lệch tối đa {diff:.2e} -> {'KHỚP' if diff < 1e-9 else 'LỆCH, cần xem lại'}")

    grid = [(f"phạt {p:g}, khám phá {e:.0%}", "M1", p, e) for e in EXPLORES for p in PENALTIES]
    resG, shownG = run_lists(groups, S, pidsA, roots, it_ln, nov, a.k, grid, rng, gain)
    base = resG[grid[0][0]]                                        # phạt 1,0, khám phá 0% = M1 xếp theo điểm
    trows = []
    for (name, _, p, e) in grid:
        d = resG[name]
        dn, di = d.ndcg.values - base.ndcg.values, d.ild.values - base.ild.values
        trows.append({"hệ số phạt": p, "khám phá": e, "NDCG@10": d.ndcg.mean(), "ΔNDCG so với không phạt": np.nanmean(dn),
                      "CI ΔNDCG": ci_text(dn, BI), "Diversity": d.ild.mean(), "ΔDiversity": np.nanmean(di), "CI ΔDiversity": ci_text(di, BI),
                      "Novelty": d.nov.mean(), "Coverage": len(shownG[name]) / n_cand})
    TR = pd.DataFrame(trows); TR.to_csv(out / f"exp_beyond_tradeoff{a.tag}.csv", index=False, encoding="utf-8-sig")
    plot_tradeoff(TR, out / f"exp_beyond_tradeoff{a.tag}.png")
    print(f"Thiết lập (a): {len(groups):,} user, {n_cand:,} video ứng viên ({time.time() - t0:.0f}s)")

    # --- 3. thiết lập (b): toàn bộ kho video của prototype ---
    cat_path = proc / "prototype_catalog_verified.csv"
    if not cat_path.exists():
        cat_path = proc / "prototype_candidates.csv"
    cat = pd.read_csv(cat_path).source_pid
    cat = cat[cat.isin(df.pid)].drop_duplicates().to_numpy()
    vcols = ["author_id", "root_id", "leaf_cat", "ldur", "lfans", "n_tags", "n_content_tags", "leaf_level", "multi_root", "root_c"]
    V = df.drop_duplicates("pid", keep="last").set_index("pid").loc[cat, vcols].reset_index()     # thông tin video mới nhất
    U_ids = np.sort(rng.choice(EU, min(a.max_catalog_users, len(EU)), replace=False))
    U = df.drop_duplicates("user_id", keep="last").set_index("user_id").loc[U_ids, rf.DEMO].reset_index()
    Tc = U.merge(V, how="cross")
    seen = past[["user_id", "pid"]].drop_duplicates().assign(_seen=1)
    Tc = Tc.merge(seen, on=["user_id", "pid"], how="left")
    Tc = Tc[Tc._seen.isna()].drop(columns="_seen").reset_index(drop=True)                  # bỏ video user đã xem (như prototype)
    Tc["hour"] = a.hour
    Tc["weekday"] = int(df.loc[df.day_idx == TEST, "weekday"].iloc[0]) if "weekday" in df.columns else 0   # chỉ cho mô hình cũ
    Fc = add_model_cols(rf.build_features(df, VT, TEST, T=Tc), Tc, (clf, reg))
    Sc = method_scores(clf, reg, Fc, rng)
    groupsC = Fc.groupby("user_id").indices
    BIc = np.random.default_rng(123).integers(0, len(groupsC), size=(a.n_boot, len(groupsC)))
    rootsC = Tc.loc[Fc.index, "root_id"].values                                     # build_features không giữ root_id
    resB, shownB = run_lists(groupsC, Sc, Fc.pid.values, rootsC, Fc.it_ln.values, Fc.pid.map(NOV).values, a.k, METHODS, rng)
    RB = summarize(resB, shownB, len(cat), BIc, False)
    RB.to_csv(out / f"exp_beyond_catalog{a.tag}.csv", encoding="utf-8-sig")
    print(f"Thiết lập (b): {len(groupsC):,} user × {len(cat):,} video của prototype, giờ giả định {a.hour}h ({time.time() - t0:.0f}s)")

    # --- 4. in kết quả và vài kiểm tra hợp lý ---
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print("\n(a) Log ngày test\n" + RA.round(4).to_string())
    print("\n(a) Đánh đổi theo hệ số phạt và tỉ lệ khám phá\n" + TR.round(4).to_string(index=False))
    print("\n(b) Kho video của prototype\n" + RB.round(4).to_string())
    t0p = TR[TR["khám phá"] == 0].sort_values("hệ số phạt", ascending=False)
    names = [m[0] for m in METHODS]
    checks = [("Phạt mạnh hơn thì Diversity không giảm (khám phá 0%)", bool(np.all(np.diff(t0p.Diversity.values) >= -1e-9))),
              ("Phổ biến có Novelty thấp nhất ở (b)", RB.Novelty.idxmin() == names[2]),
              ("Ngẫu nhiên có Coverage cao hơn Phổ biến ở (b)", RB.Coverage[names[4]] > RB.Coverage[names[2]])]
    print("\nKiểm tra hợp lý:\n" + "\n".join(f"  {'✔' if ok else '✘'} {t}" for t, ok in checks))
    print(f"\nXong sau {time.time() - t0:.0f}s. Đã ghi {out}/exp_beyond_*{a.tag}.csv và .png")


if __name__ == "__main__":
    main()
