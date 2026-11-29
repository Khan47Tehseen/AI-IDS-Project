import pandas as pd, numpy as np, joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder

ROOT = Path(r"C:\AI-IDS-Project\data\nbaiot")
OUT = Path(r"C:\AI-IDS-Project\processed\nbaiot"); OUT.mkdir(parents=True, exist_ok=True)
CAP_BENIGN, CAP_ATTACK = 40000, 15000

feat = pd.read_csv(ROOT / "demonstrate_structure.csv", nrows=0).columns.tolist()
files = sorted(p for p in ROOT.rglob("*.csv") if p.name != "demonstrate_structure.csv")
print("1. Features expected:", len(feat), "| CSV files found:", len(files))

parts, stats = [], []
for p in files:
    device = p.relative_to(ROOT).parts[0]
    if p.name == "benign_traffic.csv":
        family, label, cap = "benign", "benign", CAP_BENIGN
    else:
        family = p.parent.name.replace("_attacks", "")
        label, cap = family + "_" + p.stem, CAP_ATTACK
    x = pd.read_csv(p, dtype=np.float32)
    assert list(x.columns) == feat, "Column mismatch in " + str(p)
    n_raw = len(x)
    x = x.replace([np.inf, -np.inf], np.nan)
    n_nan = int(x.isna().any(axis=1).sum())
    x = x.drop_duplicates()
    n_dd = len(x)
    step = int(np.ceil(n_dd / cap))
    x = x.iloc[::step].reset_index(drop=True)
    x["device"], x["label"], x["family"] = device, label, family
    x["file"] = device + "/" + label
    x["order"] = np.arange(len(x))
    parts.append(x)
    stats.append((device, label, n_raw, n_nan, n_dd, len(x)))
    print("   read", device, label, n_raw, "->", len(x))

st = pd.DataFrame(stats, columns=["device","label","raw","nan_inf_rows","after_dedup","after_cap"])
print("\n2. Per-class totals (raw -> within-file dedup -> after cap):")
print(st.groupby("label")[["raw","after_dedup","after_cap"]].sum().to_string())
print("   Total raw rows:", int(st.raw.sum()), "| rows with NaN/inf:", int(st.nan_inf_rows.sum()))

d = pd.concat(parts, ignore_index=True); del parts

h = pd.util.hash_pandas_object(d[feat], index=False)
nl = d.groupby(h)["label"].transform("nunique")
n_conf = int((nl > 1).sum())
d, h = d[nl == 1], h[nl == 1]
dup = h.duplicated()
print("\n3. Removed - conflicting-label rows:", n_conf, "| cross-file duplicates:", int(dup.sum()))
d = d[~dup].reset_index(drop=True)
print("   Rows after cleaning:", len(d))

d = d.sort_values(["file", "order"]).reset_index(drop=True)
pos = d.groupby("file").cumcount().to_numpy()
n = d.groupby("file")["order"].transform("size").to_numpy()
b1, b2 = (0.70 * n).astype(int), (0.85 * n).astype(int)
gap = np.where(n < 1000, 2, np.maximum(20, (0.01 * n).astype(int)))
d["split"] = np.where(pos < b1, "train", np.where(pos < b2, "val", "test"))
embargo = (np.abs(pos - b1) <= gap) | (np.abs(pos - b2) <= gap)
print("\n4. Embargo rows removed at split boundaries:", int(embargo.sum()))
d = d[~embargo].reset_index(drop=True)
print(pd.crosstab(d["label"], d["split"]).to_string())

d.to_parquet(OUT / "nbaiot_cleaned.parquet", index=False)
le = LabelEncoder().fit(d["label"])
lf = LabelEncoder().fit(d["family"])

sp = {k: d[d.split == k].reset_index(drop=True) for k in ["train", "val", "test"]}
del d
med = sp["train"][feat].median()
X = {k: v[feat].fillna(med) for k, v in sp.items()}
const = [c for c in feat if X["train"][c].nunique() <= 1]
f2 = [c for c in feat if c not in const]
sk = X["train"][f2].skew()
logc = [c for c in f2 if sk[c] > 5 and X["train"][c].min() >= 0]
for k in X:
    X[k][logc] = np.log1p(X[k][logc].clip(lower=0))
cm = X["train"][f2].corr().abs()
up = cm.where(np.triu(np.ones(cm.shape), k=1).astype(bool))
corr_drop = [c for c in up.columns if (up[c] > 0.95).any()]
final = [c for c in f2 if c not in corr_drop]
print("\n5. Constant dropped:", len(const), "| log1p applied:", len(logc),
      "| correlated dropped:", len(corr_drop), "| FINAL FEATURES:", len(final))

sc = StandardScaler().fit(X["train"][final])
for k, v in sp.items():
    out = pd.DataFrame(sc.transform(X[k][final]), columns=final).astype("float32")
    out["y_binary"] = (v["label"] != "benign").astype("int8").values
    out["y_multi"] = le.transform(v["label"]).astype("int8")
    out["y_family"] = lf.transform(v["family"]).astype("int8")
    out.to_parquet(OUT / (k + ".parquet"), index=False)
    v[["device", "label", "family"]].to_parquet(OUT / ("meta_" + k + ".parquet"), index=False)
    print("   saved", k, out.shape)

joblib.dump(sc, OUT / "scaler.pkl")
joblib.dump(le, OUT / "label_encoder.pkl")
joblib.dump(lf, OUT / "family_encoder.pkl")
joblib.dump({"features": final, "log1p_cols": logc, "corr_dropped": corr_drop, "const_dropped": const}, OUT / "feature_info.pkl")
print("\n6. Classes:", dict(enumerate(le.classes_)))
print("   Family classes:", dict(enumerate(lf.classes_)))
print("   Train binary balance:", sp["train"]["label"].ne("benign").value_counts().to_dict())
print("\nDONE. Files in", OUT)

