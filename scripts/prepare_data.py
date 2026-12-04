#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bước 1: chuẩn bị dữ liệu.

  (a) Đọc lại interaction.csv bằng bộ đọc chịu lỗi (tiêu đề có dấu " hoặc dấu phẩy, khối boolean chữ thường),
      làm sạch, tách bảng, tạo nhãn, chia train/val/test theo ngày  ->  tsinghua_dataset/processed/
  (b) Nối pid với video bằng items_final_fixed.json (SCOPE-Bench), chọn video cho prototype
      ->  processed/prototype_candidates.csv, processed/files_to_download.txt

Chạy:  python scripts/prepare_data.py            (thư mục dữ liệu mặc định: <repo>/tsinghua_dataset, hoặc biến DATA_FOLDER)
Sau đó: python scripts/download.py --username ... --password ...   rồi   python scripts/train.py
"""
import argparse, csv, gc, io, itertools, json, math, os, pickle, re, sys, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prototype"))
import recsys_common as rc

ITEMS_URL = "https://huggingface.co/datasets/LiweiDeng/SCOPE-Bench/resolve/main/items_final_fixed.json"
BOOL_MAP = {"true": True, "false": False}
INT_COLS = ["user_id", "pid", "author_id", "category_id", "category_level", "parent_id", "root_id",
            "exposed_time", "author_fans_count", "watch_time", "p_hour", "p_date", "age", "mod_price"]
BOOL_COLS = ["cvm_like", "click", "comment", "follow", "collect", "forward", "hate"]
KNOWN_BAD_RAW = {75313, 152452, 133952, 120169, 150324}      # mp4 hỏng đã biết (issue #13 của repo dataset)


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- 1. đọc file thô
def cast_frame(d):
    d = d.copy()
    for c in INT_COLS + ["duration"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["fmt_lower"] = d["click"].isin(["true", "false"])          # dòng viết boolean chữ thường
    for c in BOOL_COLS:
        d[c] = d[c].astype(str).str.lower().map(BOOL_MAP)
    ok = d[INT_COLS + ["duration"] + BOOL_COLS].notna().all(axis=1)
    ok &= d["gender"].isin(["M", "F"]) & d["category_level"].isin([1, 2, 3]) & d["p_hour"].between(0, 23)
    ok &= d["p_date"].between(20200101, 20301231)
    bad = int((~ok).sum())
    d = d[ok]
    for c in INT_COLS:
        d[c] = d[c].astype("int64")
    for c in BOOL_COLS:
        d[c] = d[c].astype(bool)
    d["duration"] = d["duration"].astype("float32")
    return d, bad


def _unquote(x):
    # Bỏ ngoặc kép kiểu CSV:  "a ""b"""  ->  a "b"
    # (strip('"') cũ xoá luôn dấu " thật ở cuối tiêu đề, ví dụ ra  a "b  thay vì  a "b")
    if len(x) >= 2 and x[0] == '"' and x[-1] == '"':
        return x[1:-1].replace('""', '"')
    return x.replace('""', '"').strip('"')                   # trường hợp khác: giữ nguyên cách xử lý cũ


def clean_quotes(s):
    s = s.astype(str)
    if s.str.contains('"', regex=False).any():
        s = s.map(_unquote)
    return s


def stream_parse(path, chunk_lines=400_000):
    """Đọc theo dòng, không phụ thuộc ngoặc kép. Dòng đúng số dấu phẩy: đọc thường; dư dấu phẩy: giữ 18 cột đầu và
    8 cột cuối, phần giữa tách thành tag + title; thiếu cột: bỏ."""
    cols = rc.COLUMNS
    parts = {k: [] for k in ["inter", "vcore", "vtitle", "user", "tag", "cat", "vtitle_rec", "tag_rec"]}
    st = dict(n_lines=0, n_good=0, n_recovered=0, n_dropped_short=0, n_bad_cast=0)
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        header = f.readline().rstrip("\r\n").split(",")
        assert header == cols, f"Header khác dự kiến: {header}"
        n_commas = len(cols) - 1
        i_tag, i_title = cols.index("tag_name"), cols.index("title")
        n_tail = len(cols) - i_title - 1
        k = 0
        while True:
            lines = [l.rstrip("\r\n") for l in itertools.islice(f, chunk_lines)]
            if not lines:
                break
            k += 1
            lines = [l for l in lines if l]
            st["n_lines"] += len(lines)
            good = [l for l in lines if l.count(",") == n_commas]
            odd = [l for l in lines if l.count(",") != n_commas]
            frames = []
            if good:
                d = pd.read_csv(io.StringIO("\n".join(good)), header=None, names=cols, dtype=str,
                                quoting=csv.QUOTE_NONE, keep_default_na=False)
                d["tag_name"] = clean_quotes(d["tag_name"]); d["title"] = clean_quotes(d["title"])
                d, bad = cast_frame(d); st["n_good"] += len(d); st["n_bad_cast"] += bad
                frames.append((d, False))
            rec = []
            for l in odd:
                fs = l.split(",")
                if len(fs) > len(cols):
                    mid = fs[i_tag:len(fs) - n_tail]
                    rec.append(fs[:i_tag] + [mid[0], ",".join(mid[1:])] + fs[-n_tail:])
                else:
                    st["n_dropped_short"] += 1
            if rec:
                d = pd.DataFrame(rec, columns=cols)
                d["tag_name"] = clean_quotes(d["tag_name"]); d["title"] = clean_quotes(d["title"])
                d, bad = cast_frame(d); st["n_recovered"] += len(d); st["n_bad_cast"] += bad
                frames.append((d, True))
            for d, recovered in frames:
                parts["inter"].append(d[rc.KEY + rc.INTERACTION_COLS + ["fmt_lower"]].drop_duplicates())
                parts["vcore"].append(d[["pid", "author_id", "duration"]].drop_duplicates())
                parts["user"].append(d[["user_id", "p_date"] + rc.USER_COLS].drop_duplicates())
                parts["cat"].append(d[rc.CAT_COLS].drop_duplicates())
                kt, kg = ("vtitle_rec", "tag_rec") if recovered else ("vtitle", "tag")
                parts[kt].append(d[["pid", "title"]].drop_duplicates())
                parts[kg].append(d[["pid", "tag_name"]].drop_duplicates())
            print(f"  khối {k}: {st['n_lines']:,} dòng", end="\r", flush=True)
    print()
    return parts, st


# ----------------------------------------------------------------------------- 2. dựng bảng
def build_tables(parts, st, cat_path, vi_path):
    inter_all = pd.concat(parts["inter"], ignore_index=True).drop_duplicates()
    vcore = pd.concat(parts["vcore"], ignore_index=True).drop_duplicates()
    vtitle = pd.concat(parts["vtitle"], ignore_index=True).drop_duplicates()
    user_all = pd.concat(parts["user"], ignore_index=True).drop_duplicates()
    video_tags = pd.concat(parts["tag"], ignore_index=True).drop_duplicates().reset_index(drop=True)
    video_cats = pd.concat(parts["cat"], ignore_index=True).drop_duplicates().reset_index(drop=True)
    if parts["vtitle_rec"]:                                   # dòng dư dấu phẩy: chỉ dùng khi video không có dòng sạch
        vt_rec = pd.concat(parts["vtitle_rec"], ignore_index=True).drop_duplicates("pid")
        vtitle = pd.concat([vtitle, vt_rec[~vt_rec.pid.isin(vtitle.pid)]], ignore_index=True)
        tg_rec = pd.concat(parts["tag_rec"], ignore_index=True).drop_duplicates()
        video_tags = pd.concat([video_tags, tg_rec[~tg_rec.pid.isin(video_tags.pid)]], ignore_index=True)
    del parts; gc.collect()

    # tương tác xung đột: bỏ; video xung đột: bộ giá trị nhiều lượt nhất; user: bộ thuộc tính nhiều ngày nhất
    bad_keys = inter_all[inter_all.duplicated(rc.KEY, keep=False)][rc.KEY].drop_duplicates()
    inter = inter_all.merge(bad_keys.assign(_bad=1), on=rc.KEY, how="left")
    inter = inter[inter["_bad"].isna()].drop(columns="_bad").reset_index(drop=True)
    cnt = inter.merge(vcore, on="pid").groupby(["pid", "author_id", "duration"]).size().reset_index(name="n")
    vid = cnt.sort_values("n", ascending=False).drop_duplicates("pid")[["pid", "author_id", "duration"]]
    vid = vid.merge(vtitle.drop_duplicates("pid"), on="pid", how="left")
    uc = user_all.groupby(["user_id"] + rc.USER_COLS).p_date.nunique().reset_index(name="n_days")
    users = uc.sort_values("n_days", ascending=False).drop_duplicates("user_id").drop(columns="n_days")
    users["age_bucket"] = rc.age_bucket(users["age"].values).astype(str).values
    inter = inter[inter.pid.isin(vid.pid) & inter.user_id.isin(users.user_id)].reset_index(drop=True)
    log(f"  bỏ {len(bad_keys):,} tương tác xung đột; còn {len(inter):,} tương tác, {len(vid):,} video, {len(users):,} user")

    # category: bảng sạch, root chính, category sâu nhất
    categories = pd.read_csv(cat_path).drop_duplicates("category_id", keep="first").reset_index(drop=True)
    if vi_path.exists():
        vi = pd.read_csv(vi_path, encoding="utf-8-sig")[["category_id", "category_name_vi"]]
        categories = categories.merge(vi, on="category_id", how="left")
    else:
        categories["category_name_vi"] = np.nan
    video_cats = video_cats[video_cats.pid.isin(vid.pid)].reset_index(drop=True)
    video_tags = video_tags[video_tags.pid.isin(vid.pid)].reset_index(drop=True)
    rcnt = video_cats.groupby(["pid", "root_id"]).size().reset_index(name="n")
    primary = rcnt.sort_values(["pid", "n", "root_id"], ascending=[True, False, True]).drop_duplicates("pid")[["pid", "root_id"]]
    main = video_cats.merge(primary, on=["pid", "root_id"])
    deepest = main.sort_values(["pid", "category_level"]).groupby("pid").tail(1).set_index("pid")
    vid = vid.set_index("pid")
    vid["root_id"], vid["leaf_cat"], vid["leaf_level"] = deepest["root_id"], deepest["category_id"], deepest["category_level"]
    vid["multi_root"] = vid.index.isin(rcnt.pid[rcnt.duplicated("pid", keep=False)])
    video_tags["is_campaign"] = rc.is_campaign_tag(video_tags.tag_name)
    tg = video_tags.groupby("pid").agg(n_tags=("tag_name", "size"), n_content_tags=("is_campaign", lambda s: int((~s).sum())))
    vid = vid.join(tg).fillna({"n_tags": 0, "n_content_tags": 0})
    vid[["n_tags", "n_content_tags"]] = vid[["n_tags", "n_content_tags"]].astype("int16")
    vid = vid.reset_index()

    # đặc trưng thời gian, chia ngày, nhãn khử bias độ dài (khớp chỉ trên train)
    inter = inter.merge(vid[["pid", "duration", "root_id"]].rename(columns={"duration": "duration_v"}), on="pid", how="left")
    inter["duration"] = inter["duration_v"].astype("float32"); inter = inter.drop(columns="duration_v")
    inter["author_id"] = inter.pid.map(vid.set_index("pid").author_id)
    inter = inter.sort_values("exposed_time").reset_index(drop=True)
    h, w = rc.hour_features(inter.exposed_time)
    inter["hour"], inter["weekday"] = h.astype("int8"), w.astype("int8")
    dates = sorted(inter.p_date.unique())
    inter["day_idx"] = inter.p_date.map({d: i for i, d in enumerate(dates)}).astype("int8")
    test_day, val_day = dates[-1], dates[-2]
    inter["split"] = np.where(inter.p_date == test_day, "test", np.where(inter.p_date == val_day, "val", "train"))
    tr = inter[inter.split == "train"]; trc = tr[tr.click]
    tf_all = rc.fit_wt_transform(tr.duration.values, tr.watch_time.values, n_bins=20)
    tf_click = rc.fit_wt_transform(trc.duration.values, trc.watch_time.values, n_bins=20)
    inter["wt_pct"] = rc.apply_wt_transform(tf_all, inter.duration.values, inter.watch_time.values).astype("float32")
    wc = rc.apply_wt_transform(tf_click, inter.duration.values, inter.watch_time.values)
    inter["wt_pct_click"] = np.where(inter.click.values, wc, np.nan).astype("float32")
    inter["watch_ratio"] = (inter.watch_time / inter.duration).astype("float32")
    inter["skip"] = inter.watch_time <= 3
    inter["explicit_pos"] = inter[["cvm_like", "comment", "follow", "collect", "forward"]].any(axis=1)
    cfg = dict(raw_lines=st["n_lines"], n_recovered_lines=st["n_recovered"],
               n_dropped_lines=st["n_dropped_short"] + st["n_bad_cast"], n_interactions=len(inter), n_videos=len(vid),
               n_users=len(users), n_lowercase_interactions=int(inter.fmt_lower.sum()),
               dates=[int(d) for d in dates], val_day=int(val_day), test_day=int(test_day), tz_hours=rc.TZ_HOURS, wt_bins=20)
    return dict(interactions=inter, videos=vid, users=users, video_tags=video_tags, video_cats=video_cats,
                categories=categories), dict(all=tf_all, click=tf_click), cfg


def save_table(df, d, name):
    try:
        df.to_parquet(d / f"{name}.parquet", index=False)
    except Exception:
        df.to_pickle(d / f"{name}.pkl")


# ----------------------------------------------------------------------------- 3. nối pid với video, chọn video
def ensure_items(path):
    if path.exists():
        return True
    log(f"  chưa có {path.name}; thử tải từ Hugging Face (~320 MB)...")
    try:
        urllib.request.urlretrieve(ITEMS_URL, str(path))
        return True
    except Exception as e:
        log(f"  KHÔNG tải được ({e}).\n  Tải thủ công từ https://huggingface.co/datasets/LiweiDeng/SCOPE-Bench "
            f"(file items_final_fixed.json) vào {path.parent}, rồi chạy lại.")
        if path.exists():
            path.unlink()
        return False


def load_items(path):
    items = pd.DataFrame(json.load(open(path, encoding="utf-8")))
    for c in ["video_id", "source_pid", "raw_video_id"]:
        assert c in items.columns, f"items_final_fixed.json thiếu cột {c}"
        items[c] = pd.to_numeric(items[c], errors="coerce")
    for c in items.columns:
        if items[c].dtype == object or pd.api.types.is_string_dtype(items[c]):   # pandas 3: chuỗi có kiểu "str", không còn là object
            items[c] = items[c].replace({"null": np.nan, "None": np.nan, "": np.nan})
    return items


def text_flags(items):
    f = items[["video_id", "source_pid"]].copy()
    noise = r"[🎼😊😔😡😀あはかんいをはが\s\W_]+"
    if "caption" in items.columns:
        f["caption_bad"] = items.caption.astype(str).str.contains(r"translate the Chinese title|sensitive words|No translation provided", case=False, regex=True)
    if "asr_text_cn" in items.columns:
        # dùng `re` của Python: pandas 3 chạy .str.replace bằng RE2 (pyarrow), ở đó \W coi chữ Hán là "không phải chữ" và xoá hết
        f["asr_empty"] = items.asr_text_cn.isna().to_numpy() | np.array([re.sub(noise, "", str(x)) == "" for x in items.asr_text_cn])
    if "asr_text" in items.columns:
        f["asr_hallucinated"] = items.asr_text.astype(str).str.contains(r"helpful human assistant|How can I assist you|I'm sorry, but", case=False, regex=True)
    return f.drop(columns=["video_id"])


def link_and_select(T, items, mp4_dir, a):
    inter, videos, cats = T["interactions"], T["videos"], T["categories"]
    main = inter[~inter.fmt_lower]
    ours = videos[videos.pid.isin(set(main.pid))]
    log(f"  video khối chính: {len(ours):,} | có trong items_final_fixed: {ours.pid.isin(set(items.source_pid.dropna().astype('int64'))).sum():,}")
    cnt = main.groupby("pid").agg(n_inter=("user_id", "size"), n_click=("click", "sum")).reset_index().rename(columns={"pid": "source_pid"})
    keep = ["video_id", "source_pid", "raw_video_id"] + [c for c in ["raw_file_mp4", "caption", "source_match_title_cn"] if c in items.columns]
    v = ours[["pid", "duration", "title", "root_id", "leaf_cat", "multi_root"]].rename(columns={"pid": "source_pid"})
    v["attr_conflict"] = False
    link = items[keep].merge(v, on="source_pid", how="inner").merge(cnt, on="source_pid", how="left")
    link = link.merge(text_flags(items), on="source_pid", how="left")
    link["root_name_cn"] = link.root_id.map(cats.set_index("category_id").category_name_cn)
    link["raw_offset"] = link.raw_video_id - link.video_id
    link["raw_dup"] = link.raw_video_id.duplicated(keep=False) & link.raw_video_id.notna()
    link["raw_known_bad"] = link.raw_video_id.isin(KNOWN_BAD_RAW)

    ok = link[link.raw_video_id.notna() & ~link.raw_dup & ~link.raw_known_bad & (link.n_inter >= a.min_interactions)
              & (link.duration <= a.max_duration) & ~link.multi_root].copy()
    log(f"  video nối được: {len(link):,} | thỏa điều kiện chọn: {len(ok):,}")
    n_dl = math.ceil(a.n_target * a.oversample)
    rng = np.random.default_rng(0)
    roots = list(rng.permutation(sorted(ok.root_id.unique())))
    base, extra = divmod(n_dl, max(len(roots), 1))
    picks = []
    for j, r in enumerate(roots):
        k_r = base + (1 if j < extra else 0)
        g = ok[ok.root_id == r].copy()
        if len(g) == 0 or k_r == 0:
            continue
        nb = min(3, g.duration.nunique())
        g["dur_bin"] = pd.qcut(g.duration, q=nb, duplicates="drop", labels=False) if nb > 1 else 0
        bins = sorted(g.dur_bin.unique())
        for b, kk in zip(bins, np.array_split(np.arange(k_r), len(bins))):
            gg = g[g.dur_bin == b]
            picks.append(gg.sample(min(len(gg), len(kk)), random_state=int(rng.integers(1e9))))
    cand = pd.concat(picks) if picks else ok.head(0)
    if len(cand) < n_dl:
        rest = ok[~ok.source_pid.isin(cand.source_pid)]
        cand = pd.concat([cand, rest.sample(min(len(rest), n_dl - len(cand)), random_state=0)])
    cand = cand.sort_values(["root_id", "duration"])
    return link, cand


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("DATA_FOLDER", str(ROOT / "tsinghua_dataset")))
    ap.add_argument("--items", default=None, help="đường dẫn items_final_fixed.json (mặc định: <data>/items_final_fixed.json)")
    ap.add_argument("--n-target", type=int, default=200, help="số video muốn có trong danh mục cuối")
    ap.add_argument("--oversample", type=float, default=1.25, help="tải dư để còn đủ sau khi kiểm chứng thời lượng")
    ap.add_argument("--min-interactions", type=int, default=30)
    ap.add_argument("--max-duration", type=float, default=60)
    ap.add_argument("--skip-clean", action="store_true", help="bỏ bước làm sạch nếu processed/ đã có")
    a = ap.parse_args()
    data = Path(a.data); proc = data / "processed"; proc.mkdir(parents=True, exist_ok=True)
    mp4_dir = data / "mp4_sample"
    t0 = time.time()

    if not a.skip_clean:
        log("[1/2] Làm sạch interaction.csv")
        parts, st = stream_parse(str(data / "interaction.csv"))
        T, tf, cfg = build_tables(parts, st, str(data / "categories_cn_en.csv"), data / "root_category_names_vi_todo.csv")
        for name, df in T.items():
            save_table(df, proc, name)
        with open(proc / "wt_transform.pkl", "wb") as f:
            pickle.dump(tf, f)
        tt = T["video_tags"].groupby("tag_name").agg(n_videos=("pid", "nunique"), is_campaign=("is_campaign", "max"))
        tt.sort_values("n_videos", ascending=False).head(300).to_csv(proc / "tag_review_top300.csv", encoding="utf-8-sig")
        json.dump(cfg, open(proc / "config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        log(f"  đã ghi processed/ ({cfg['n_interactions']:,} tương tác, {cfg['n_users']:,} user, {cfg['n_videos']:,} video; "
            f"{cfg['n_dropped_lines']:,} dòng không dùng được) sau {time.time() - t0:.0f}s")
    else:
        T = {n: (pd.read_parquet(proc / f"{n}.parquet") if (proc / f"{n}.parquet").exists() else pd.read_pickle(proc / f"{n}.pkl"))
             for n in ["interactions", "videos", "users", "video_tags", "video_cats", "categories"]}

    log("[2/2] Nối pid với video và chọn video cho prototype")
    ip = Path(a.items) if a.items else data / "items_final_fixed.json"
    if not ensure_items(ip):
        sys.exit(1)
    items = load_items(ip)
    link, cand = link_and_select(T, items, mp4_dir, a)
    save_table(items[["video_id", "source_pid", "raw_video_id"]], proc, "items_map")
    save_table(link, proc, "catalog_link")
    cols = ["source_pid", "video_id", "raw_video_id", "raw_offset", "raw_file_mp4", "title", "caption", "root_id", "root_name_cn",
            "leaf_cat", "duration", "n_inter", "n_click", "caption_bad", "asr_empty", "asr_hallucinated"]
    cand[[c for c in cols if c in cand.columns]].to_csv(proc / "prototype_candidates.csv", index=False, encoding="utf-8-sig")
    have = {int(m.group(1)) for fn in (os.listdir(mp4_dir) if mp4_dir.exists() else []) if (m := re.fullmatch(r"(\d+)\.mp4", fn))}
    need = [int(x) for x in cand.raw_video_id if int(x) not in have]
    (proc / "files_to_download.txt").write_text("".join(f"raw_file/{r}.mp4\n" for r in need))
    log(f"  chọn {len(cand)} video; còn {len(need)} file chưa có trong {mp4_dir}")
    log("\nXong. Tiếp theo:\n  python scripts/download.py --username <user> --password <mật khẩu>   (tải các file trong processed/files_to_download.txt)\n"
        "  python scripts/train.py")


if __name__ == "__main__":
    main()
