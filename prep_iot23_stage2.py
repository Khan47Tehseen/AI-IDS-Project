import pandas as pd, numpy as np, joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder

RAW = Path(r"C:\AI-IDS-Project\processed\iot23\raw_sample")
OUT = Path(r"C:\AI-IDS-Project\processed\iot23")
RAWF = ["resp_p","proto","service","duration","orig_bytes","resp_bytes","conn_state",
        "missed_bytes","history","orig_pkts","orig_ip_bytes","resp_pkts","resp_ip_bytes"]

d = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("*.parquet"))], ignore_index=True)
print("1. Loaded:", d.shape)
d["ts"] = pd.to_numeric(d["ts"], errors="coerce")
d = d.dropna(subset=["ts"]).reset_index(drop=True)
d["cat2"] = d["cat"].replace({"FileDownload": "C&C"})

# duplicates and conflicting labels (raw feature columns)
h = pd.util.hash_pandas_object(d[RAWF], index=False)
nl = d.groupby(h)["cat2"].transform("nunique")
n_conf = int((nl > 1).sum())
d, h = d[nl == 1], h[nl == 1]
dup = h.duplicated()
d = d[~dup].reset_index(drop=True)
print("\n2. Removed - conflicting-label rows:", n_conf, "| cross-capture duplicates:", int(dup.sum()))
print("   Rows after cleaning:", len(d))

# time-blocked split per (capture, class); tiny groups go to train
d["grp"] = d["capture"] + "|" + d["cat2"]
d = d.sort_values(["grp", "ts"]).reset_index(drop=True)
pos = d.groupby("grp").cumcount().to_numpy()
n = d.groupby("grp")["ts"].transform("size").to_numpy()
b1, b2 = (0.70 * n).astype(int), (0.85 * n).astype(int)
gap = np.where(n < 200, 0, np.maximum(5, (0.005 * n).astype(int)))
split = np.where(pos < b1, "train", np.where(pos < b2, "val", "test"))
split = np.where(n < 10, "train", split)
emb = (gap > 0) & ((np.abs(pos - b1) <= gap) | (np.abs(pos - b2) <= gap)) & (n >= 10)
d["split"] = split
print("\n3. Embargo rows removed at split boundaries:", int(emb.sum()))
d = d[~emb].reset_index(drop=True)
tab = pd.crosstab(d["cat2"], d["split"])
print(tab.to_string())
for c in tab.index:
    for k in ["train", "val", "test"]:
        if k not in tab.columns or tab.loc[c, k] == 0:
            print("   WARNING: class", c, "has no", k, "rows")

sp = {k: d[d.split == k].reset_index(drop=True) for k in ["train", "val", "test"]}

def num(s):
    return pd.to_numeric(s, errors="coerce")

cats = {}
for col in ["proto", "service", "conn_state"]:
    s = sp["train"][col].fillna("-").astype(str).replace("-", "none")
    fr = s.value_counts(normalize=True)
    cats[col] = fr[fr >= 0.01].index.tolist()
print("\n4. Categories kept (>=1% of train):", cats)

def engineer(x, cats):
    f = pd.DataFrame(index=x.index)
    for c in ["duration", "orig_bytes", "resp_bytes"]:
        v = num(x[c])
        f[c + "_missing"] = v.isna().astype("int8")
        f[c] = v.fillna(0)
    for c in ["missed_bytes", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]:
        f[c] = num(x[c]).fillna(0)
    f["total_pkts"] = f["orig_pkts"] + f["resp_pkts"]
    f["total_ip_bytes"] = f["orig_ip_bytes"] + f["resp_ip_bytes"]
    f["orig_bytes_per_pkt"] = f["orig_ip_bytes"] / np.maximum(f["orig_pkts"], 1)
    f["resp_bytes_per_pkt"] = f["resp_ip_bytes"] / np.maximum(f["resp_pkts"], 1)
    f["pkt_ratio"] = f["orig_pkts"] / (f["resp_pkts"] + 1)
    f["byte_ratio"] = f["orig_ip_bytes"] / (f["resp_ip_bytes"] + 1)
    f["pkts_per_sec"] = f["total_pkts"] / np.maximum(f["duration"], 1e-3)
    rp = num(x["resp_p"]).fillna(-1)
    f["port_wellknown"] = ((rp >= 0) & (rp < 1024)).astype("int8")
    f["port_registered"] = ((rp >= 1024) & (rp < 49152)).astype("int8")
    f["port_dynamic"] = (rp >= 49152).astype("int8")
    f["port_telnet"] = rp.isin([23, 2323]).astype("int8")
    f["port_web"] = rp.isin([80, 443, 8080, 8081, 8443]).astype("int8")
    f["port_dns"] = (rp == 53).astype("int8")
    f["port_ssh"] = (rp == 22).astype("int8")
    for col, pre in [("proto", "proto"), ("service", "service"), ("conn_state", "state")]:
        s = x[col].fillna("-").astype(str).replace("-", "none")
        for c in cats[col]:
            f[pre + "_" + c] = (s == c).astype("int8")
        f[pre + "_other"] = (~s.isin(cats[col])).astype("int8")
    hs = x["history"].fillna("").astype(str).replace("-", "")
    f["hist_len"] = hs.str.len().astype("int16")
    for ch in "ShAaDdFfRrTt":
        f["hist_" + ch + ("_o" if ch.isupper() else "_r")] = hs.str.contains(ch, regex=False).astype("int8")
    return f

F = {k: engineer(v, cats) for k, v in sp.items()}
cols = list(F["train"].columns)
med = F["train"].median()
for k in F:
    F[k] = F[k].fillna(med)
print("\n5. Engineered features:", len(cols))

# save cleaned (unscaled) data with labels and metadata
clean = pd.concat([pd.concat([F[k], sp[k][["capture", "ts", "cat", "det_s", "cat2", "split"]]], axis=1) for k in F],
                  ignore_index=True)
clean.to_parquet(OUT / "iot23_cleaned.parquet", index=False)

const = [c for c in cols if F["train"][c].nunique() <= 1]
f2 = [c for c in cols if c not in const]
sk = F["train"][f2].skew()
logc = [c for c in f2 if sk[c] > 5 and F["train"][c].min() >= 0 and F["train"][c].nunique() > 2]
for k in F:
    F[k][logc] = np.log1p(F[k][logc].clip(lower=0))
cm = F["train"][f2].corr().abs()
up = cm.where(np.triu(np.ones(cm.shape), k=1).astype(bool))
corr_drop = [c for c in up.columns if (up[c] > 0.95).any()]
final = [c for c in f2 if c not in corr_drop]
print("6. Constant dropped:", len(const), "| log1p applied:", len(logc),
      "| correlated dropped:", len(corr_drop), "| FINAL FEATURES:", len(final))

le = LabelEncoder().fit(d["cat2"])
sc = StandardScaler().fit(F["train"][final])
for k, v in sp.items():
    out = pd.DataFrame(sc.transform(F[k][final]), columns=final).astype("float32")
    out["y_binary"] = (v["cat2"] != "Benign").astype("int8").values
    out["y_multi"] = le.transform(v["cat2"]).astype("int8")
    out.to_parquet(OUT / (k + ".parquet"), index=False)
    v[["capture", "ts", "cat", "det_s"]].to_parquet(OUT / ("meta_" + k + ".parquet"), index=False)
    print("   saved", k, out.shape)

joblib.dump(sc, OUT / "scaler.pkl")
joblib.dump(le, OUT / "label_encoder.pkl")
joblib.dump({"features": final, "log1p_cols": logc, "corr_dropped": corr_drop,
             "const_dropped": const, "categories": cats}, OUT / "feature_info.pkl")
print("\n7. Classes:", dict(enumerate(le.classes_)))
print("   Train binary balance:", sp["train"]["cat2"].ne("Benign").value_counts().to_dict())
print("\nDONE. Files in", OUT)
