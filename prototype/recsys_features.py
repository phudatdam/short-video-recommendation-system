# -*- coding: utf-8 -*-
"""Đặc trưng as-of dùng chung cho huấn luyện (offline) và phục vụ (online).

Một lõi duy nhất `core_features(T, src, day)`; nguồn thống kê `src` có hai dạng:
  - OfflineSource: tính từ bảng log theo ngày (giống B1).
  - OnlineSource : bảng thống kê gộp sẵn (BaseStats) + các sự kiện mới của prototype.
Nhờ vậy đặc trưng lúc huấn luyện và lúc phục vụ cùng một định nghĩa (kiểm bằng tools/check_consistency.py).
"""
import numpy as np
import pandas as pd

M = dict(item=5, author=5, user=10, root=50, leaf=20, ur=10, ua=3, uh=5, tag=10)
MS = 3
PREFIX_KEYS = {"it": ["pid"], "au": ["author_id"], "rt": ["root_id"], "lf": ["leaf_cat"],
               "us": ["user_id"], "ur": ["user_id", "root_id"], "ua": ["user_id", "author_id"], "uh": ["user_id", "hour"]}
PREFIX_M = {"it": "item", "au": "author", "rt": "root", "lf": "leaf", "us": "user", "ur": "ur", "ua": "ua", "uh": "uh"}
USER_LEVEL = {"us", "ur", "ua", "uh"}
RAWC = ["n", "clk", "ss", "ns", "pos", "good"]

# Không dùng `weekday`: dữ liệu chỉ có 7 ngày liên tiếp nên mỗi ngày đúng một giá trị weekday, đặc trưng này thành mã của
# ngày (ngày test mang giá trị chưa từng thấy lúc huấn luyện; prototype thì khớp ngẫu nhiên với một ngày huấn luyện).
STATIC = ["ldur", "n_tags", "n_content_tags", "leaf_level", "multi_root", "lfans", "hour",
          "root_c", "gender_c", "age", "age_bucket_c", "mod_price_l", "city_c", "comm_c"]
DEMO = ["gender_c", "age", "age_bucket_c", "mod_price_l", "city_c", "comm_c"]
DYN = ([f"{p}_{s}" for p in ["it", "au", "rt", "lf", "us", "ur", "ua", "uh"] for s in ["ctr", "sat", "posr", "gr", "ln"]]
       + ["it_age", "it_gap", "it_nd", "it_last1", "u_ldur", "dur_diff", "u_nd", "u_gap", "uh_share",
          "tg_ctr_mean", "tg_ctr_max", "tg_gr_mean", "tg_gr_max", "tg_ln", "tg_known"])
FEATURES = STATIC + DYN
META = ["user_id", "pid", "day_idx", "exposed_time", "y_click", "sat", "y_good", "u", "pos"]
CAT_FEATURES = ["root_c", "gender_c", "age_bucket_c", "city_c", "comm_c"]


# ----------------------------------------------------------------------------- chuẩn bị bảng làm việc
def _codes(s):
    c = pd.Categorical(s).codes.astype("float32")
    c[c < 0] = np.nan
    return c

def prepare_df(main, videos, users):
    """Giống hệt mục 1 của B1. Trả về (df, ENC); ENC ánh xạ giá trị -> mã dùng cho đặc trưng loại."""
    df = main.sort_values("exposed_time").reset_index(drop=True)
    df = df.merge(videos[["pid", "leaf_cat", "leaf_level", "n_tags", "n_content_tags", "multi_root"]], on="pid", how="left")
    df = df.merge(users[["user_id", "gender", "age", "age_bucket", "mod_price", "fre_city_level", "fre_community_type"]],
                  on="user_id", how="left")
    df["y_click"] = df.click.astype("int8")
    df["sat"] = df.wt_pct_click.astype("float32")
    df["pos"] = (df.explicit_pos & ~df.hate).astype("int8")
    df["y_good"] = (df.click & ((df.wt_pct_click >= 0.5) | df.explicit_pos) & ~df.hate).astype("int8")
    df["good"] = df["y_good"]
    df["u"] = np.where(df.click, 0.2 + 0.8 * df.wt_pct_click.fillna(0), 0.0).astype("float32")
    df["ldur"] = np.log(df.duration.clip(lower=0.5)).astype("float32")
    df["lfans"] = np.log1p(df.author_fans_count.clip(lower=0)).astype("float32")
    enc_src = {"root_c": "root_id", "gender_c": "gender", "age_bucket_c": "age_bucket",
               "city_c": "fre_city_level", "comm_c": "fre_community_type"}
    ENC = {}
    for c, src in enc_src.items():
        df[c] = _codes(df[src])
        cats = pd.Categorical(df[src]).categories
        ENC[c] = {k: float(i) for i, k in enumerate(cats)}
    df["mod_price_l"] = np.log1p(df.mod_price.clip(lower=0)).astype("float32")
    df["multi_root"] = df.multi_root.astype("float32")
    return df, ENC

def make_vt(vtags, pids):
    vt = vtags[~vtags.is_campaign][["pid", "tag_name"]].copy()
    vt["tag_c"] = pd.factorize(vt.tag_name)[0]
    VT = vt[["pid", "tag_c"]].drop_duplicates()
    return VT[VT.pid.isin(pids)].reset_index(drop=True), vt


# ----------------------------------------------------------------------------- tiện ích thống kê
def agg_raw(P, keys, p):
    return P.groupby(keys, sort=False).agg(**{
        f"{p}_n": ("y_click", "size"), f"{p}_clk": ("y_click", "sum"), f"{p}_ss": ("sat", "sum"),
        f"{p}_ns": ("sat", "count"), f"{p}_pos": ("pos", "sum"), f"{p}_good": ("good", "sum")})

def finish(T, p, pc, ps, pp, pg, m):
    n = T[f"{p}_n"]
    T[f"{p}_ctr"] = (T[f"{p}_clk"] + m * pc) / (n + m)
    T[f"{p}_sat"] = (T[f"{p}_ss"] + MS * ps) / (T[f"{p}_ns"] + MS)
    T[f"{p}_posr"] = (T[f"{p}_pos"] + m * pp) / (n + m)
    T[f"{p}_gr"] = (T[f"{p}_good"] + m * pg) / (n + m)
    T[f"{p}_ln"] = np.log1p(n)
    return T.drop(columns=[f"{p}_{c}" for c in RAWC])

def _tag_block(T, gt, VT, c0, g0):
    """gt: bảng tag_c -> n, clk, good (đã gộp)."""
    vv = VT[VT.pid.isin(T.pid.unique())].merge(gt, left_on="tag_c", right_index=True, how="left")
    vv[["n", "clk", "good"]] = vv[["n", "clk", "good"]].fillna(0)
    mt = M["tag"]
    vv["ctr"] = (vv.clk + mt * c0) / (vv.n + mt); vv["gr"] = (vv.good + mt * g0) / (vv.n + mt)
    vv["known"] = (vv.n >= 5).astype("float32")
    a = vv.groupby("pid").agg(tg_ctr_mean=("ctr", "mean"), tg_ctr_max=("ctr", "max"), tg_gr_mean=("gr", "mean"),
                              tg_gr_max=("gr", "max"), tg_n=("n", "sum"), tg_known=("known", "mean"))
    a["tg_ln"] = np.log1p(a.pop("tg_n"))
    return T.join(a, on="pid")


# ----------------------------------------------------------------------------- lõi dùng chung
def core_features(T, src, day):
    c0, s0, p0, g0 = src.priors()
    for p in ["it", "au", "rt"]:
        T = src.attach(T, PREFIX_KEYS[p], p); T = finish(T, p, c0, s0, p0, g0, M[PREFIX_M[p]])
    T = src.attach(T, PREFIX_KEYS["lf"], "lf"); T = finish(T, "lf", T.rt_ctr, T.rt_sat, T.rt_posr, T.rt_gr, M["leaf"])
    T = src.attach(T, PREFIX_KEYS["us"], "us"); T = finish(T, "us", c0, s0, p0, g0, M["user"])
    for p in ["ur", "ua", "uh"]:
        T = src.attach(T, PREFIX_KEYS[p], p); T = finish(T, p, T.us_ctr, T.us_sat, T.us_posr, T.us_gr, M[PREFIX_M[p]])
    T["uh_share"] = np.expm1(T.uh_ln) / (np.expm1(T.us_ln) + 1e-9)
    T = src.item_life(T, day)
    T = src.user_habits(T, day)
    T = src.tag_stats(T, c0, g0)
    return T


# ----------------------------------------------------------------------------- nguồn offline (huấn luyện)
class OfflineSource:
    def __init__(self, df, VT, day, cutoff=None, user_k=None):
        self.VT, self.day = VT, day
        self.cutoff = day if cutoff is None else cutoff
        self.P = df[df.day_idx < self.cutoff]
        self.Pu = self.P if user_k is None else self.P.groupby("user_id", sort=False).head(user_k)

    def priors(self):
        P = self.P
        if len(P):
            c0, s0, p0, g0 = P.y_click.mean(), P.sat.mean(), P.pos.mean(), P.good.mean()
            s0 = 0.5 if np.isnan(s0) else s0
            return c0, s0, p0, g0
        return 0.6, 0.5, 0.03, 0.3

    def attach(self, T, keys, p):
        g = agg_raw(self.Pu if p in USER_LEVEL else self.P, keys, p)
        T = T.join(g, on=keys)
        cols = list(g.columns); T[cols] = T[cols].fillna(0)
        return T

    def item_life(self, T, day):
        P = self.P
        g = P.groupby("pid", sort=False).day_idx.agg(first="min", last="max", nd="nunique")
        T = T.join(g, on="pid")
        T["it_age"] = day - T["first"]; T["it_gap"] = day - T["last"]; T["it_nd"] = T["nd"]
        T = T.drop(columns=["first", "last", "nd"])
        last1 = P[P.day_idx == self.cutoff - 1].groupby("pid").size()
        T["it_last1"] = T.pid.map(last1).fillna(0)
        return T

    def user_habits(self, T, day):
        Pu = self.Pu
        cl = Pu[Pu.y_click == 1].groupby("user_id").ldur.mean()
        T["u_ldur"] = T.user_id.map(cl); T["dur_diff"] = T.ldur - T.u_ldur
        ud = Pu.groupby("user_id").day_idx.agg(nd="nunique", last="max")
        T["u_nd"] = T.user_id.map(ud["nd"]).fillna(0); T["u_gap"] = day - T.user_id.map(ud["last"])
        return T

    def tag_stats(self, T, c0, g0):
        Pt = self.P[["pid", "y_click", "good"]].merge(self.VT, on="pid")
        gt = Pt.groupby("tag_c").agg(n=("y_click", "size"), clk=("y_click", "sum"), good=("good", "sum"))
        return _tag_block(T, gt, self.VT, c0, g0)


def build_features(df, VT, day, cutoff=None, user_k=None, T=None):
    """Đặc trưng as-of cho mọi lượt ở ngày `day` (hoặc cho khung T tự cung cấp)."""
    src = OfflineSource(df, VT, day, cutoff, user_k)
    T = df[df.day_idx == day].copy() if T is None else T.copy()
    T = core_features(T, src, day)
    out = T[[c for c in META if c in T.columns] + FEATURES].copy()
    for c in FEATURES:
        if out[c].dtype == "float64":
            out[c] = out[c].astype("float32")
    return out


# ----------------------------------------------------------------------------- nguồn online (phục vụ)
class BaseStats:
    """Thống kê gộp sẵn từ toàn bộ log lịch sử (tính một lần lúc khởi động)."""
    def __init__(self, df, VT):
        self.tables = {p: agg_raw(df, keys, p) for p, keys in PREFIX_KEYS.items()}
        self.tot = dict(n=len(df), clk=float(df.y_click.sum()), ss=float(df.sat.sum()), ns=int(df.sat.count()),
                        pos=float(df.pos.sum()), good=float(df.good.sum()))
        self.life = df.groupby("pid", sort=False).day_idx.agg(first="min", last="max", nd="nunique")
        self.max_day = df.day_idx.max()
        self.last1 = df[df.day_idx == self.max_day].groupby("pid").size()
        clk = df[df.y_click == 1].groupby("user_id").ldur.agg(ldur_sum="sum", ldur_n="size")
        ud = df.groupby("user_id").day_idx.agg(nd="nunique", last="max")
        self.user_hab = ud.join(clk).fillna({"ldur_sum": 0, "ldur_n": 0})
        Pt = df[["pid", "y_click", "good"]].merge(VT, on="pid")
        self.tags = Pt.groupby("tag_c").agg(n=("y_click", "size"), clk=("y_click", "sum"), good=("good", "sum"))
        self.VT = VT

NEW_COLS = ["user_id", "pid", "author_id", "root_id", "leaf_cat", "hour", "y_click", "sat", "pos", "good",
            "ldur", "day_idx", "user_only"]

class OnlineSource:
    def __init__(self, base, new, day):
        self.b, self.day = base, day
        self.new = new
        self.new_item = new[~new.user_only] if len(new) else new

    def _tot(self):
        b, n = self.b.tot, self.new_item
        return dict(n=b["n"] + len(n), clk=b["clk"] + float(n.y_click.sum()), ss=b["ss"] + float(n.sat.sum()),
                    ns=b["ns"] + int(n.sat.count()), pos=b["pos"] + float(n.pos.sum()), good=b["good"] + float(n.good.sum()))

    def priors(self):
        t = self._tot()
        if t["n"] == 0:
            return 0.6, 0.5, 0.03, 0.3
        s0 = t["ss"] / t["ns"] if t["ns"] else 0.5
        return t["clk"] / t["n"], s0, t["pos"] / t["n"], t["good"] / t["n"]

    def attach(self, T, keys, p):
        base = self.b.tables[p]
        T = T.join(base, on=keys)
        cols = list(base.columns); T[cols] = T[cols].fillna(0)
        Pn = self.new if p in USER_LEVEL else self.new_item
        if len(Pn):
            gn = agg_raw(Pn, keys, p)
            add = T[keys].join(gn, on=keys)[cols].fillna(0)
            T[cols] = T[cols].values + add.values
        return T

    def item_life(self, T, day):
        bl = self.b.life
        f_b, l_b, nd_b = T.pid.map(bl["first"]), T.pid.map(bl["last"]), T.pid.map(bl["nd"])
        if len(self.new_item):
            ng = self.new_item.groupby("pid").day_idx.agg(first="min", last="max", nd="nunique")
            f_n, l_n, nd_n = T.pid.map(ng["first"]), T.pid.map(ng["last"]), T.pid.map(ng["nd"])
        else:
            f_n = l_n = nd_n = pd.Series(np.nan, index=T.index)
        first = np.fmin(f_b.values, f_n.values); last = np.fmax(l_b.values, l_n.values)
        nd = np.nan_to_num(nd_b.values) + np.nan_to_num(nd_n.values)
        T["it_age"] = day - first; T["it_gap"] = day - last
        T["it_nd"] = np.where(nd == 0, np.nan, nd)
        T["it_last1"] = T.pid.map(self.b.last1).fillna(0)
        return T

    def user_habits(self, T, day):
        h = self.b.user_hab
        s_b = T.user_id.map(h["ldur_sum"]).fillna(0).values; n_b = T.user_id.map(h["ldur_n"]).fillna(0).values
        nd_b = T.user_id.map(h["nd"]).fillna(0).values; l_b = T.user_id.map(h["last"]).values
        s_n = n_n = nd_n = 0; l_n = np.nan
        if len(self.new):
            c = self.new[self.new.y_click == 1].groupby("user_id").ldur.agg(s="sum", n="size")
            s_n = T.user_id.map(c["s"]).fillna(0).values; n_n = T.user_id.map(c["n"]).fillna(0).values
            g = self.new.groupby("user_id").day_idx.agg(nd="nunique", last="max")
            nd_n = T.user_id.map(g["nd"]).fillna(0).values; l_n = T.user_id.map(g["last"]).values
        n = n_b + n_n
        T["u_ldur"] = np.where(n > 0, (s_b + s_n) / np.where(n > 0, n, 1), np.nan)
        T["dur_diff"] = T.ldur - T.u_ldur
        T["u_nd"] = nd_b + nd_n
        T["u_gap"] = day - np.fmax(l_b, l_n)
        return T

    def tag_stats(self, T, c0, g0):
        gt = self.b.tags
        if len(self.new_item):
            Pt = self.new_item[["pid", "y_click", "good"]].merge(self.b.VT, on="pid")
            gn = Pt.groupby("tag_c").agg(n=("y_click", "size"), clk=("y_click", "sum"), good=("good", "sum"))
            gt = gt.add(gn, fill_value=0)
        return _tag_block(T, gt, self.b.VT, c0, g0)


def online_features(base, new, T, day):
    T = core_features(T.copy(), OnlineSource(base, new, day), day)
    out = T[[c for c in META if c in T.columns] + FEATURES].copy()
    for c in FEATURES:
        if out[c].dtype == "float64":
            out[c] = out[c].astype("float32")
    return out
