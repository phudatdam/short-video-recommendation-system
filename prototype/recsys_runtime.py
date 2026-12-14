# -*- coding: utf-8 -*-
"""Phục vụ gợi ý: nạp dữ liệu và mô hình B1, tính đặc trưng trực tuyến, xếp hạng, ghi log, cập nhật hồ sơ."""
import csv, json, math, os, pickle, sys, threading, time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import recsys_features as rf

try:
    import lightgbm  # noqa: F401
    HAVE_LGB = True
except Exception:
    HAVE_LGB = False

CAT_LEVELS = {}

# Dữ liệu gốc quy ngày và giờ theo UTC+8 (xem recsys_common.TZ_HOURS). Prototype dùng đúng múi giờ này cho giờ hiển thị,
# cho giờ/ngày ghi vào log và cho đặc trưng giờ khi xếp hạng, không phụ thuộc múi giờ của máy chạy.
from recsys_common import TZ_HOURS
TZ = timezone(timedelta(hours=TZ_HOURS))


def make_X(F, cols):
    X = F[cols].copy()
    if HAVE_LGB:
        for c in cols:
            if c in rf.CAT_FEATURES:
                X[c] = pd.Categorical(X[c], categories=CAT_LEVELS[c])
    return X


class GB:
    """Khớp với lớp GB trong notebook B1 (mô hình đã pickle)."""
    def __init__(self, model, cols, kind, task, best):
        self.model, self.cols, self.kind, self.task, self.best = model, cols, kind, task, best

    def predict(self, F):
        X = make_X(F, self.cols)
        if self.kind == "lgb":
            return self.model.predict(X, num_iteration=self.best)
        X = X.astype("float32")
        return self.model.predict_proba(X)[:, 1] if self.task == "clf" else self.model.predict(X)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "GB":
            return GB
        return super().find_class(module, name)


def load_models(path):
    with open(path, "rb") as f:
        pack = _Unpickler(f).load()
    CAT_LEVELS.clear(); CAT_LEVELS.update(pack["cat_levels"])
    return pack


AGE_MID = {"<=12": 10, "13-18": 16, "19-25": 22, "26-35": 30, "36-50": 43, "51-65": 58, ">65": 70}
LOG_COLS = ["user_id", "pid", "exposed_time", "p_date", "hour", "click", "watch_time", "cvm_like", "comment", "follow",
            "collect", "forward", "hate", "author_id", "duration", "root_id", "leaf_cat", "mode", "explore",
            "p_click", "s_hat", "wt_pct_click", "created_at"]


def load_table(d, name):
    p = os.path.join(d, f"{name}.parquet")
    return pd.read_parquet(p) if os.path.exists(p) else pd.read_pickle(os.path.join(d, f"{name}.pkl"))


class Store:
    def __init__(self, processed_dir, models_path, catalog_csv, mp4_dir, log_dir,
                 vi_titles_csv=None, vi_roots_csv=None, require_video=True, seed=0,
                 onboard_boost=0.3, onboard_tau=15):
        self.lock = threading.RLock()
        self.rng = np.random.default_rng(seed)
        self.mp4_dir, self.log_dir = mp4_dir, log_dir
        self.onboard_boost, self.onboard_tau = onboard_boost, onboard_tau
        os.makedirs(log_dir, exist_ok=True)
        import recsys_common as rcm
        self.rcm = rcm
        with open(os.path.join(processed_dir, "wt_transform.pkl"), "rb") as f:
            self.tf = pickle.load(f)

        inter = load_table(processed_dir, "interactions"); videos = load_table(processed_dir, "videos")
        users = load_table(processed_dir, "users"); vtags = load_table(processed_dir, "video_tags")
        cats = load_table(processed_dir, "categories")
        main = inter[~inter["fmt_lower"]] if "fmt_lower" in inter.columns else inter
        self.df, self.ENC = rf.prepare_df(main, videos, users)
        self.VT, vt_names = rf.make_vt(vtags, self.df.pid.unique())
        self.base = rf.BaseStats(self.df, self.VT)
        self.day = int(self.base.max_day) + 1
        self.hist_idx = self.df.groupby("user_id").indices
        self.pid_arr = self.df.pid.values

        self.users = users.set_index("user_id")
        self.videos = videos.set_index("pid")
        self.fans = self.df.groupby("pid").author_fans_count.last()
        cn = cats.drop_duplicates("category_id").set_index("category_id")["category_name_cn"]
        self.root_cn = cn.to_dict()
        self.root_vi = {}
        if vi_roots_csv and os.path.exists(vi_roots_csv):
            r = pd.read_csv(vi_roots_csv, encoding="utf-8-sig")
            if "category_name_vi" in r.columns:
                r = r.dropna(subset=["category_name_vi"])
                r = r[r.category_name_vi.astype(str).str.strip() != ""]
                self.root_vi = {int(k): str(v).strip() for k, v in zip(r.category_id, r.category_name_vi)}
        self.roots = sorted(self.df.root_id.dropna().unique().tolist())

        # ---- danh mục video ----
        cat = pd.read_csv(catalog_csv)
        cat = cat.rename(columns={"source_pid": "pid"})
        cat = cat[cat.pid.isin(self.videos.index)].drop_duplicates("pid")
        cat["has_video"] = [os.path.exists(os.path.join(mp4_dir, f"{int(r)}.mp4")) for r in cat.raw_video_id]
        if require_video:
            cat = cat[cat.has_video]
        self.catalog = cat.set_index("pid")
        self.title_vi = {}
        if vi_titles_csv and os.path.exists(vi_titles_csv):
            t = pd.read_csv(vi_titles_csv, encoding="utf-8-sig")
            t = t.dropna(subset=[t.columns[0], t.columns[1]])                 # ô trống -> dùng tiêu đề gốc, không hiện "nan"
            t = t[t.iloc[:, 1].astype(str).str.strip() != ""]
            self.title_vi = {int(k): str(v).strip() for k, v in zip(t.iloc[:, 0], t.iloc[:, 1])}
        tg = vt_names[vt_names.pid.isin(self.catalog.index)].groupby("pid").tag_name.apply(lambda s: list(s)[:4])
        self.tags = tg.to_dict()

        # ---- mô hình ----
        pack = load_models(models_path)
        self.clf, self.reg = pack["clf"], pack["reg"]
        self.model_kind = pack.get("kind")

        # ---- trạng thái trực tuyến ----
        self.new = pd.DataFrame({c: pd.Series(dtype="float64") for c in rf.NEW_COLS})
        self.new["user_only"] = self.new["user_only"].astype(bool)
        self.sessions, self.logged, self.n_events = {}, set(), 0
        self.log_path = os.path.join(log_dir, "events.csv")
        self.users_path = os.path.join(log_dir, "new_users.json")
        self.new_users = {}
        self._load_logs()
        self.personas = self._make_personas()

    def reload_models(self, path):
        pack = load_models(path)
        with self.lock:
            self.clf, self.reg, self.model_kind = pack["clf"], pack["reg"], pack.get("kind")
        return self.model_kind

    # ------------------------------------------------------------------ tên hiển thị
    def root_name(self, rid):
        return self.root_vi.get(rid) or self.root_cn.get(rid) or str(rid)

    def title_of(self, pid):
        r = self.catalog.loc[pid]
        return self.title_vi.get(pid) or str(r.get("title", "")), str(r.get("title", ""))

    # ------------------------------------------------------------------ phiên người dùng
    def _demo_for(self, uid, kind, demo):
        if kind == "existing":
            u = self.users.loc[uid]
            return dict(gender_c=self.ENC["gender_c"].get(u.gender, np.nan), age=float(u.age),
                        age_bucket_c=self.ENC["age_bucket_c"].get(u.age_bucket, np.nan),
                        mod_price_l=float(np.log1p(u.mod_price)),
                        city_c=self.ENC["city_c"].get(u.fre_city_level, np.nan),
                        comm_c=self.ENC["comm_c"].get(u.fre_community_type, np.nan))
        g = demo.get("gender"); b = demo.get("age_bucket")
        return dict(gender_c=self.ENC["gender_c"].get(g, np.nan) if g else np.nan,
                    age=float(AGE_MID[b]) if b in AGE_MID else np.nan,
                    age_bucket_c=self.ENC["age_bucket_c"].get(b, np.nan) if b else np.nan,
                    mod_price_l=np.nan, city_c=np.nan, comm_c=np.nan)

    def open_existing(self, uid):
        uid = int(uid)
        if uid not in self.hist_idx:
            raise KeyError(f"user_id {uid} không có trong dữ liệu")
        key = f"u{uid}"
        with self.lock:
            self.sessions[key] = dict(user_id=uid, kind="existing", demo=self._demo_for(uid, "existing", {}))
        return key

    def open_new(self, picks, gender=None, age_bucket=None, strength=3):
        with self.lock:
            uid = 10_000_000 + len(self.new_users) + 1
            rec = dict(user_id=uid, picks=[int(p) for p in picks], gender=gender, age_bucket=age_bucket, strength=strength)
            self.new_users[str(uid)] = rec
            self._save_new_users()
            self._add_pseudo(rec)
            key = f"n{uid}"
            self.sessions[key] = dict(user_id=uid, kind="new", demo=self._demo_for(uid, "new", rec))
        return key

    def _add_pseudo(self, rec):
        """Chọn sở thích lúc đầu = vài lượt mở giả (chỉ ảnh hưởng hồ sơ user, không ảnh hưởng thống kê video)."""
        rows = []
        mean_ldur = float(self.df.ldur.mean())
        for rid in rec["picks"]:
            for _ in range(rec.get("strength", 3)):
                rows.append(dict(user_id=rec["user_id"], pid=-1, author_id=-1, root_id=rid, leaf_cat=-1, hour=np.nan,
                                 y_click=1, sat=0.6, pos=0, good=1, ldur=mean_ldur, day_idx=self.day - 0.001, user_only=True))
        if rows:
            self.new = pd.concat([self.new, pd.DataFrame(rows)], ignore_index=True)

    def _save_new_users(self):
        with open(self.users_path, "w", encoding="utf-8") as f:
            json.dump(self.new_users, f, ensure_ascii=False)

    # ------------------------------------------------------------------ nạp lại log sau khi khởi động lại
    def _load_logs(self):
        if os.path.exists(self.users_path):
            self.new_users = json.load(open(self.users_path, encoding="utf-8"))
            for rec in self.new_users.values():
                self._add_pseudo(rec)
        if os.path.exists(self.log_path):
            ev = pd.read_csv(self.log_path)
            rows = [self._to_new_row(r) for r in ev.to_dict("records")]
            if rows:
                self.new = pd.concat([self.new, pd.DataFrame(rows)], ignore_index=True)
            self.n_events = len(ev)
            self.logged = {(int(r["user_id"]), int(r["pid"]), int(r["exposed_time"])) for r in ev.to_dict("records")}

    # ------------------------------------------------------------------ lịch sử đã xem
    def seen_pids(self, uid):
        s = set()
        idx = self.hist_idx.get(uid)
        if idx is not None:
            s.update(self.pid_arr[idx].tolist())
        n = self.new[(self.new.user_id == uid) & (~self.new.user_only)]
        s.update(n.pid.astype("int64").tolist())
        return s

    # ------------------------------------------------------------------ khung ứng viên
    def _candidate_frame(self, uid, pids, demo, now):
        V = self.videos.loc[pids]
        fans = self.fans.reindex(pids).fillna(0).values
        T = pd.DataFrame({
            "user_id": uid, "pid": pids, "author_id": V.author_id.values, "root_id": V.root_id.values,
            "leaf_cat": V.leaf_cat.values,
            "ldur": np.log(V.duration.clip(lower=0.5).values).astype("float32"),
            "lfans": np.log1p(np.clip(fans, 0, None)).astype("float32"),
            "n_tags": V.n_tags.values, "n_content_tags": V.n_content_tags.values, "leaf_level": V.leaf_level.values,
            "multi_root": V.multi_root.astype("float32").values,
            "root_c": [self.ENC["root_c"].get(r, np.nan) for r in V.root_id.values],
            "hour": now.hour, "weekday": now.weekday()})
        for k, v in demo.items():
            T[k] = v
        return T

    # ------------------------------------------------------------------ xếp hạng
    def feed(self, key, n=12, mode="model", explore_frac=0.15, now=None, exclude_seen=True):
        now = now or datetime.now(TZ)
        with self.lock:
            sess = self.sessions[key]; uid = sess["user_id"]
            pool = list(self.catalog.index)
            if exclude_seen:
                seen = self.seen_pids(uid)
                rest = [p for p in pool if p not in seen]
                pool = rest if len(rest) >= n else pool
            T = self._candidate_frame(uid, pool, sess["demo"], now)
            X = rf.online_features(self.base, self.new, T, self.day)
            for c in set(self.clf.cols) | set(self.reg.cols):        # mô hình cũ (huấn luyện khi còn `weekday`) vẫn chạy
                if c not in X.columns and c in T.columns:
                    X[c] = T[c].values
        p = self.clf.predict(X); s = np.clip(self.reg.predict(X), 0, 1)
        util = p * (0.2 + 0.8 * s)
        roots = T.root_id.values
        picked = np.zeros(len(pool), dtype=bool)
        if sess["kind"] == "new" and self.onboard_boost > 0:
            picks = set(self.new_users[str(uid)]["picks"])
            n_real = int(((self.new.user_id == uid) & (~self.new.user_only)).sum())
            decay = 1.0 / (1.0 + n_real / self.onboard_tau)
            picked = np.isin(roots, list(picks))
            util = util * (1.0 + self.onboard_boost * decay * picked)
        if mode == "random":
            score = self.rng.random(len(pool))
        elif mode == "popular":
            score = X.it_ln.values + 1e-6 * self.rng.random(len(pool))
        else:
            score = util
        chosen, counts = [], {}
        remaining = set(range(len(pool)))
        n_exp = int(round(n * explore_frac)) if mode == "model" else 0
        for _ in range(n - n_exp):
            if not remaining:
                break
            best = max(remaining, key=lambda i: score[i] * (0.85 ** counts.get(roots[i], 0)) if mode == "model" else score[i])
            chosen.append((best, False)); remaining.discard(best); counts[roots[best]] = counts.get(roots[best], 0) + 1
        if n_exp and remaining:
            cold = sorted(remaining, key=lambda i: X.it_ln.values[i])[: max(n_exp * 4, 8)]
            picks = list(self.rng.choice(cold, size=min(n_exp, len(cold)), replace=False))
            slots = np.linspace(2, max(len(chosen), 3), len(picks)).astype(int)
            for sl, i in zip(slots, picks):
                chosen.insert(int(min(sl, len(chosen))), (int(i), True))
        reasons = self._explain(X, T, chosen, picked)
        items = []
        for pos, ((i, expl), why) in enumerate(zip(chosen, reasons)):
            pid = int(pool[i]); row = self.catalog.loc[pid]
            vi, cn = self.title_of(pid)
            items.append(dict(
                pid=pid, raw_video_id=int(row.raw_video_id), video_url=f"/video/{int(row.raw_video_id)}.mp4",
                title=vi, title_cn=cn, category=self.root_name(int(row.root_id)), duration=float(row.duration),
                tags=self.tags.get(pid, []), p_click=float(p[i]), s_hat=float(s[i]), score=float(util[i]),
                explore=bool(expl), reason=("Khám phá: video ít được hiển thị" if expl else why), position=pos,
                exposed_time=int(now.timestamp())))
        return items

    def _explain(self, X, T, chosen, picked=None):
        us_ctr = X.us_ctr.values
        z = lambda a: (a - np.nanmean(a)) / (np.nanstd(a) + 1e-9)
        r_cat = z(X.ur_ctr.values - us_ctr)
        r_auth = z(np.where(X.ua_ln.values > 0, X.ua_ctr.values - us_ctr, 0.0))
        r_item = z(X.it_gr.values)
        r_dur = z(-np.abs(np.nan_to_num(X.dur_diff.values)))
        out = []
        for i, _ in chosen:
            sc = {"cat": r_cat[i], "auth": r_auth[i], "item": r_item[i], "dur": r_dur[i]}
            k = max(sc, key=sc.get)
            if picked is not None and picked[i]:
                out.append(f"Bạn đã chọn nhóm “{self.root_name(int(T.root_id.values[i]))}” lúc đầu")
            elif sc[k] < 0.5:
                out.append("Phù hợp với hồ sơ hiện tại của bạn")
            elif k == "cat":
                out.append(f"Bạn hay mở video thuộc nhóm “{self.root_name(int(T.root_id.values[i]))}”")
            elif k == "auth":
                out.append("Bạn từng xem video của tác giả này")
            elif k == "item":
                out.append("Nhiều người xem video này lâu")
            else:
                out.append("Thời lượng giống video bạn hay mở")
        return out

    # ------------------------------------------------------------------ ghi log + cập nhật trực tuyến
    def _to_new_row(self, r):
        """Một dòng log -> một dòng trong bảng sự kiện mới (cùng định nghĩa nhãn với B1)."""
        click = bool(r["click"])
        w = r.get("wt_pct_click")
        sat = float(w) if (click and w is not None and w == w) else np.nan
        explicit = any(bool(r.get(k)) for k in ["cvm_like", "comment", "follow", "collect", "forward"])
        hate = bool(r.get("hate"))
        deep = (sat == sat) and sat >= 0.5
        dur = float(r["duration"])
        return dict(user_id=int(r["user_id"]), pid=int(r["pid"]), author_id=int(r["author_id"]), root_id=int(r["root_id"]),
                    leaf_cat=int(r["leaf_cat"]), hour=float(r["hour"]), y_click=int(click), sat=sat,
                    pos=int(explicit and not hate), good=int(click and (deep or explicit) and not hate),
                    ldur=float(np.log(max(dur, 0.5))), day_idx=self.day - 0.001, user_only=False)

    def log(self, key, records, mode="model", session=""):
        sess = self.sessions[key]; uid = sess["user_id"]
        written = []
        with self.lock:
            for rec in records:
                pid = int(rec["pid"])
                if pid not in self.catalog.index:
                    continue
                et = int(rec["exposed_time"])
                if (uid, pid, et) in self.logged:
                    continue
                click = bool(rec.get("click"))
                wt = float(np.clip(float(rec.get("watch_time", 0)), 0, 3600 if click else 10))
                row = self.catalog.loc[pid]; dur = float(self.videos.loc[pid, "duration"])
                wpc = float(self.rcm.apply_wt_transform(self.tf["click"], [dur], [wt])[0]) if click else np.nan
                dt = datetime.fromtimestamp(et, TZ)
                out = dict(user_id=uid, pid=pid, exposed_time=et, p_date=int(dt.strftime("%Y%m%d")), hour=dt.hour,
                           click=click, watch_time=int(wt), cvm_like=bool(rec.get("like")), comment=bool(rec.get("comment")),
                           follow=bool(rec.get("follow")), collect=bool(rec.get("collect")), forward=bool(rec.get("forward")),
                           hate=bool(rec.get("hate")), author_id=int(self.videos.loc[pid, "author_id"]), duration=dur,
                           root_id=int(row.root_id), leaf_cat=int(self.videos.loc[pid, "leaf_cat"]), mode=mode,
                           explore=bool(rec.get("explore", False)), p_click=rec.get("p_click"), s_hat=rec.get("s_hat"),
                           wt_pct_click=wpc, created_at=datetime.now().isoformat(timespec="seconds"))
                new_row = self._to_new_row(out)
                self.new = pd.concat([self.new, pd.DataFrame([new_row])], ignore_index=True)
                self.logged.add((uid, pid, et)); self.n_events += 1; written.append(out)
            if written:
                new_file = not os.path.exists(self.log_path)
                with open(self.log_path, "a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore")
                    if new_file:
                        w.writeheader()
                    w.writerows(written)
        return len(written)

    # ------------------------------------------------------------------ hồ sơ
    def profile(self, key, top=5):
        sess = self.sessions[key]; uid = sess["user_id"]
        parts = []
        idx = self.hist_idx.get(uid)
        if idx is not None:
            h = self.df.iloc[idx]
            parts.append(pd.DataFrame({"root_id": h.root_id.values, "clk": h.y_click.values, "sat": h.sat.values, "src": "log"}))
        n = self.new[self.new.user_id == uid]
        if len(n):
            parts.append(pd.DataFrame({"root_id": n.root_id.values, "clk": n.y_click.values, "sat": n.sat.values,
                                       "src": np.where(n.user_only, "chọn lúc đầu", "prototype")}))
        if not parts:
            return dict(user_id=uid, kind=sess["kind"], n_history=0, n_new=0, top=[])
        P = pd.concat(parts, ignore_index=True)
        g = P.groupby("root_id").agg(n=("clk", "size"), clicks=("clk", "sum"), depth=("sat", "mean"))
        g = g.sort_values(["clicks", "n"], ascending=False).head(top)
        tot = max(P.clk.sum(), 1)
        return dict(user_id=uid, kind=sess["kind"],
                    n_history=int(len(idx)) if idx is not None else 0,
                    n_new=int(len(self.new[(self.new.user_id == uid) & (~self.new.user_only)])),
                    top=[dict(root_id=int(r), name=self.root_name(int(r)), clicks=int(x.clicks), n=int(x.n),
                              share=float(x.clicks / tot), depth=None if x.depth != x.depth else float(x.depth))
                         for r, x in g.iterrows()])

    # ------------------------------------------------------------------ nhân vật mẫu cho người chấm
    def _make_personas(self, k=12):
        n_hist = self.df.groupby("user_id").size()
        top = self.df[self.df.y_click == 1].groupby(["user_id", "root_id"]).size().reset_index(name="c")
        top = top.sort_values(["user_id", "c"], ascending=[True, False]).groupby("user_id").head(2)
        top_roots = top.groupby("user_id").root_id.apply(list)
        rng = np.random.default_rng(1)
        tiers = [("nhiều lịch sử", 200, 10**9, 3), ("lịch sử vừa", 50, 199, 4), ("ít lịch sử", 5, 49, 5)]
        out = []
        for name, lo, hi, cnt in tiers:
            ids = n_hist[(n_hist >= lo) & (n_hist <= hi)].index.values
            ids = [u for u in ids if u in self.users.index]
            if not ids:
                continue
            ids = list(rng.permutation(ids))
            seen_b, picked = set(), []
            for u in ids:                                   # trải đều nhóm tuổi
                b = self.users.loc[u].age_bucket
                if b not in seen_b:
                    seen_b.add(b); picked.append(u)
                if len(picked) == cnt:
                    break
            picked += [u for u in ids if u not in picked][: max(0, cnt - len(picked))]
            for u in picked:
                us = self.users.loc[u]
                tr = ", ".join(self.root_name(int(r)) for r in top_roots.get(u, [])[:2])
                gen = "Nam" if us.gender == "M" else "Nữ"
                out.append(dict(user_id=int(u), tier=name, n_history=int(n_hist[u]),
                                desc=f"{gen}, nhóm tuổi {us.age_bucket} · {int(n_hist[u])} lượt xem" + (f" · hay mở: {tr}" if tr else "")))
        return out

    def meta(self):
        return dict(roots=[dict(root_id=int(r), name=self.root_name(int(r))) for r in self.roots],
                    age_buckets=list(AGE_MID.keys()), personas=self.personas, day=self.day,
                    n_catalog=int(len(self.catalog)), model=self.model_kind)

    def stats(self):
        ev = self.new[~self.new.user_only]
        return dict(n_events=int(self.n_events), n_clicks=int(ev.y_click.sum()), n_new_users=len(self.new_users),
                    n_catalog=int(len(self.catalog)), log_path=self.log_path)
