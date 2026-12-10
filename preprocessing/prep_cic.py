import pandas as pd, numpy as np, re, os, joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder

F = r"C:\AI-IDS-Project\data\cic_iiot_2025\combined_dataset.csv"
OUT = r"C:\AI-IDS-Project\processed\cic_iiot_2025"
os.makedirs(OUT, exist_ok=True)

hdr = pd.read_csv(F, nrows=0).columns.tolist()
drop = {"label3","label4","device_name","device_mac","log_data-types","timestamp",
        "network_protocols_src","network_protocols_dst"}
lists = {c for c in hdr if re.match(r"network_(ips|macs|ports)_(all|dst|src)$", c)}
use = [c for c in hdr if c not in drop and c not in lists]
d = pd.read_csv(F, usecols=use, low_memory=False)
print("1. Loaded:", d.shape)

# --- time columns (used only for splitting, never as features)
epoch = pd.Timestamp("1970-01-01", tz="UTC")
for new, old in [("t0","timestamp_start"), ("t1","timestamp_end")]:
    d[new] = (pd.to_datetime(d[old], format="ISO8601", utc=True) - epoch).dt.total_seconds()
d["win_s"] = d["t1"] - d["t0"]
d = d.drop(columns=["timestamp_start","timestamp_end"])
print("\n2. Window length (s) by class:")
print(d.groupby("label1")["win_s"].describe().round(2).to_string())

# --- protocol list -> yes/no flags (common protocols only)
prot = d["network_protocols_all"].astype(str)
tok = prot.str.findall(r"'([^']+)'").explode().value_counts()
keep_tok = tok[tok / len(d) >= 0.01].index.tolist()
for t in keep_tok:
    d["proto_has_" + re.sub(r"\W+", "_", t)] = prot.str.contains("'" + t + "'", regex=False).astype("int8")
d = d.drop(columns=["network_protocols_all"])
print("\n3. Protocol flags:", keep_tok)

LABELS = ["label1","label2","label_full"]
META = ["t0","t1","win_s"]
feat = [c for c in d.columns if c not in LABELS + META]
d[feat] = d[feat].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
print("   Candidate features:", len(feat))

# --- duplicates and conflicting labels (features only)
d = d.sort_values(["label_full","t0"])
h = pd.util.hash_pandas_object(d[feat], index=False)
nl = d.groupby(h)["label2"].transform("nunique")
n_conf = int((nl > 1).sum())
d, h = d[nl == 1], h[nl == 1]
dup = h.duplicated()
print("\n4. Rows removed - conflicting-label patterns:", n_conf, "| duplicates:", int(dup.sum()))
d = d[~dup].reset_index(drop=True)
print("   Rows after cleaning:", len(d))

# --- time-blocked split per capture run, with purge of overlapping windows
pos = d.groupby("label_full").cumcount()
n = d.groupby("label_full")["t0"].transform("size")
frac = pos / n
d["split"] = np.where(frac < 0.70, "train", np.where(frac < 0.85, "val", "test"))
vmin = d["label_full"].map(d[d.split == "val"].groupby("label_full")["t0"].min())
tmin = d["label_full"].map(d[d.split == "test"].groupby("label_full")["t0"].min())
bad = ((d.split == "train") & (d.t1 > vmin)) | ((d.split == "val") & (d.t1 > tmin))
print("\n5. Rows purged at split boundaries:", int(bad.sum()))
d = d[~bad].reset_index(drop=True)
print(pd.crosstab(d["label2"], d["split"]).to_string())

d.to_parquet(OUT + r"\cic_iiot_2025_cleaned.parquet", index=False)

# --- feature processing, fitted on train only
parts = {k: d[d.split == k].reset_index(drop=True) for k in ["train","val","test"]}
med = parts["train"][feat].median()
X = {k: v[feat].fillna(med).copy() for k, v in parts.items()}

const = [c for c in feat if X["train"][c].nunique() <= 1]
feat = [c for c in feat if c not in const]
sk = X["train"][feat].skew()
logc = [c for c in feat if sk[c] > 5 and X["train"][c].min() >= 0]
for k in X:
    X[k][logc] = np.log1p(X[k][logc].clip(lower=0))
cm = X["train"][feat].corr().abs()
up = cm.where(np.triu(np.ones(cm.shape), k=1).astype(bool))
corr_drop = [c for c in up.columns if (up[c] > 0.95).any()]
feat = [c for c in feat if c not in corr_drop]
print("\n6. Constant dropped:", len(const), "| log1p applied:", len(logc),
      "| correlated dropped:", len(corr_drop), "| FINAL FEATURES:", len(feat))

sc = StandardScaler().fit(X["train"][feat])
le = LabelEncoder().fit(d["label2"])
for k, v in parts.items():
    out = pd.DataFrame(sc.transform(X[k][feat]), columns=feat).astype("float32")
    out["y_binary"] = (v["label1"] == "attack").astype("int8").values
    out["y_multi"] = le.transform(v["label2"]).astype("int8")
    out.to_parquet(OUT + "\\" + k + ".parquet", index=False)
    print("   saved", k, out.shape)

joblib.dump(sc, OUT + r"\scaler.pkl")
joblib.dump(le, OUT + r"\label_encoder.pkl")
joblib.dump({"features": feat, "log1p_cols": logc, "corr_dropped": corr_drop,
             "const_dropped": const, "protocol_flags": keep_tok}, OUT + r"\feature_info.pkl")
print("\n7. Classes:", dict(enumerate(le.classes_)))
print("   Binary balance (train):", out.shape and parts["train"]["label1"].value_counts().to_dict())
print("\nDONE. Files in", OUT)
