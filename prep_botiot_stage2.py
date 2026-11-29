import pandas as pd, numpy as np, joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder

RAW = Path(r"C:\AI-IDS-Project\processed\botiot\raw_sample")
OUT = Path(r"C:\AI-IDS-Project\processed\botiot")
NUMF = ["pkts","bytes","dur","mean","stddev","sum","min","max","spkts","dpkts","sbytes","dbytes","rate","srate","drate"]
RAWF = ["flgs","proto","sport","dport","state"] + NUMF

d = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("*.parquet"))], ignore_index=True)
print("1. Loaded:", d.shape)
d["stime"] = pd.to_numeric(d["stime"], errors="coerce")
d = d.dropna(subset=["stime"]).reset_index(drop=True)
d["sub"] = d["category"] + "|" + d["subcategory"]

h = pd.util.hash_pandas_object(d[RAWF], index=False)
nl = d.groupby(h)["sub"].transform("nunique")
n_conf = int((nl > 1).sum())
d, h = d[nl == 1], h[nl == 1]
dup = h.duplicated()
d = d[~dup].reset_index(drop=True)
print("\n2. Removed - conflicting-label rows:", n_conf, "| cross-file duplicates:", int(dup.sum()))
print("   Rows after cleaning:", len(d))

d = d.sort_values(["sub", "stime"]).reset_index(drop=True)
pos = d.groupby("sub").cumcount().to_numpy()
n = d.groupby("sub")["stime"].transform("size").to_numpy()
b1, b2 = (0.70 * n).astype(int), (0.85 * n).astype(int)
gap = np.where(n < 200, 0, np.maximum(5, (0.005 * n).astype(int)))
split = np.where(pos < b1, "train", np.where(pos < b2, "val", "test"))
split = np.where(n < 10, "train", split)
emb = (gap > 0) & ((np.abs(pos - b1) <= gap) | (np.abs(pos - b2) <= gap)) & (n >= 10)
d["split"] = split
print("\n3. Embargo rows removed at split boundaries:", int(emb.sum()))
d = d[~emb].reset_index(drop=True)
tab = pd.crosstab(d["sub"], d["split"])
print(tab.to_string())
for c in tab.index:
    for k in ["train", "val", "test"]:
        if k not in tab.columns or tab.loc[c, k] == 0:
            print("   WARNING: group", c, "has no", k, "rows")

sp = {k: d[d.split == k].reset_index(drop=True) for k in ["train", "val", "test"]}

def num(s): return pd.to_numeric(s, errors="coerce")
def toport(s):
    s = s.astype(str).str.strip()
    v = pd.to_numeric(s, errors="coerce")
    hx = s.str.lower().str.startswith("0x")
    if hx.any():
        v = v.copy()
        v[hx] = s[hx].apply(lambda t: float(int(t, 16)) if all(ch in "0123456789abcdefx" for ch in t.lower()) else np.nan)
    return v
def norm(s): return s.fillna("none").astype(str).str.replace(r"\s+", " ", regex=True).str.strip().replace("", "none")

cats = {}
for col in ["proto", "flgs", "state"]:
    fr = norm(sp["train"][col]).value_counts(normalize=True)
    cats[col] = fr[fr >= 0.01].index.tolist()
print("\n4. Categories kept (>=1% of train):", cats)

def engineer(x):
    f = pd.DataFrame(index=x.index)
    for c in NUMF: f[c] = num(x[c])
    f["bytes_per_pkt"] = f["bytes"] / np.maximum(f["pkts"], 1)
    f["spkt_ratio"] = f["spkts"] / (f["dpkts"] + 1)
    f["sbyte_ratio"] = f["sbytes"] / (f["dbytes"] + 1)
    f["sbytes_per_pkt"] = f["sbytes"] / np.maximum(f["spkts"], 1)
    f["dbytes_per_pkt"] = f["dbytes"] / np.maximum(f["dpkts"], 1)
    sp_, dp_ = toport(x["sport"]), toport(x["dport"])
    f["sport_missing"] = sp_.isna().astype("int8"); f["dport_missing"] = dp_.isna().astype("int8")
    f["sport_wellknown"] = ((sp_ >= 0) & (sp_ < 1024)).astype("int8")
    f["sport_dynamic"] = (sp_ >= 49152).astype("int8")
    f["dport_wellknown"] = ((dp_ >= 0) & (dp_ < 1024)).astype("int8")
    f["dport_registered"] = ((dp_ >= 1024) & (dp_ < 49152)).astype("int8")
    f["dport_dynamic"] = (dp_ >= 49152).astype("int8")
    f["dport_web"] = dp_.isin([80, 443, 8080, 8081, 8443]).astype("int8")
    f["dport_ssh"] = (dp_ == 22).astype("int8"); f["dport_telnet"] = dp_.isin([23, 2323]).astype("int8")
    f["dport_dns"] = (dp_ == 53).astype("int8")
    for col, pre in [("proto", "proto"), ("flgs", "flg"), ("state", "state")]:
        s = norm(x[col])
        for c in cats[col]:
            f[pre + "_" + c.replace(" ", "_")] = (s == c).astype("int8")
        f[pre + "_other"] = (~s.isin(cats[col])).astype("int8")
    return f.replace([np.inf, -np.inf], np.nan)

F = {k: engineer(v) for k, v in sp.items()}
cols = list(F["train"].columns)
print("\n5. Engineered features:", len(cols), "| NaN cells in train:", int(F["train"].isna().sum().sum()))
med = F["train"].median()
for k in F: F[k] = F[k].fillna(med)

clean = pd.concat([pd.concat([F[k], sp[k][["file","stime","attack","category","subcategory","split"]]], axis=1) for k in F], ignore_index=True)
clean.to_parquet(OUT / "botiot_cleaned.parquet", index=False)

const = [c for c in cols if F["train"][c].nunique() <= 1]
f2 = [c for c in cols if c not in const]
sk = F["train"][f2].skew()
logc = [c for c in f2 if sk[c] > 5 and F["train"][c].min() >= 0 and F["train"][c].nunique() > 2]
for k in F: F[k][logc] = np.log1p(F[k][logc].clip(lower=0))
cm = F["train"][f2].corr().abs()
up = cm.where(np.triu(np.ones(cm.shape), k=1).astype(bool))
corr_drop = [c for c in up.columns if (up[c] > 0.95).any()]
final = [c for c in f2 if c not in corr_drop]
print("6. Constant dropped:", len(const), "| log1p applied:", len(logc), "| correlated dropped:", len(corr_drop), "| FINAL FEATURES:", len(final))

le = LabelEncoder().fit(d["category"]); ls = LabelEncoder().fit(d["sub"])
sc = StandardScaler().fit(F["train"][final])
out, meta = {}, {}
for k, v in sp.items():
    o = pd.DataFrame(sc.transform(F[k][final]), columns=final).astype("float32")
    o["y_binary"] = (v["attack"].astype(str).str.strip() == "1").astype("int8").values
    o["y_multi"] = le.transform(v["category"]).astype("int8")
    o["y_sub"] = ls.transform(v["sub"]).astype("int8")
    out[k] = o; meta[k] = v[["file", "stime", "category", "subcategory"]].reset_index(drop=True)

# remove conflicting / duplicate / cross-split rows on the final feature set
K = ["train", "val", "test"]
H = {k: pd.util.hash_pandas_object(out[k][final], index=False) for k in K}
allh = pd.concat([H[k] for k in K]); ally = pd.concat([out[k]["y_sub"] for k in K])
nl2 = ally.groupby(allh.values).nunique()
bad = set(nl2[nl2 > 1].index)
mtr = ~H["train"].isin(bad) & ~H["train"].duplicated(); trs = set(H["train"][mtr])
mte = ~H["test"].isin(bad) & ~H["test"].isin(trs) & ~H["test"].duplicated(); tes = set(H["test"][mte])
mva = ~H["val"].isin(bad) & ~H["val"].isin(trs) & ~H["val"].isin(tes) & ~H["val"].duplicated()
masks = {"train": mtr, "val": mva, "test": mte}
print("\n7. Final-feature conflict patterns:", len(bad))
for k in K:
    o, m = out[k][masks[k]].reset_index(drop=True), meta[k][masks[k]].reset_index(drop=True)
    print("   saved", k, "rows:", len(out[k]), "->", len(o))
    o.to_parquet(OUT / (k + ".parquet"), index=False); m.to_parquet(OUT / ("meta_" + k + ".parquet"), index=False)
    out[k] = o

joblib.dump(sc, OUT / "scaler.pkl"); joblib.dump(le, OUT / "label_encoder.pkl"); joblib.dump(ls, OUT / "sub_encoder.pkl")
joblib.dump({"features": final, "log1p_cols": logc, "corr_dropped": corr_drop, "const_dropped": const, "categories": cats}, OUT / "feature_info.pkl")
names = dict(enumerate(le.classes_))
print("\n8. Classes:", names)
print(pd.DataFrame({k: out[k]["y_multi"].map(names).value_counts() for k in K}).to_string())
for c in range(len(le.classes_)):
    for k in K:
        if (out[k]["y_multi"] == c).sum() == 0: print("WARNING: class", le.classes_[c], "has no", k, "rows")
hh = lambda x: set(pd.util.hash_pandas_object(out[x][final], index=False))
print("\n9. Overlap - train-test:", len(hh("train") & hh("test")), "| train-val:", len(hh("train") & hh("val")), "| val-test:", len(hh("val") & hh("test")))
print("\nDONE. Files in", OUT)
