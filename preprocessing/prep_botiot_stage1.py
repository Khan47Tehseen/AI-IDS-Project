import pandas as pd, numpy as np, time, re
from pathlib import Path

D = Path(r"C:\AI-IDS-Project\data\Bot IOT dataset")
OUT = Path(r"C:\AI-IDS-Project\processed\botiot\raw_sample"); OUT.mkdir(parents=True, exist_ok=True)
CAP, CHUNK = 700, 500000
rng = np.random.default_rng(42)

names = [c.strip() for c in re.split(r"[,\r\n]+", (D / "UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv").read_text().strip()) if c.strip()]
print("Feature names:", len(names))
FEATS = ["flgs","proto","sport","dport","pkts","bytes","state","dur","mean","stddev","sum","min","max",
         "spkts","dpkts","sbytes","dbytes","rate","srate","drate"]
KEEP = ["stime"] + FEATS + ["attack","category","subcategory"]
files = sorted([p for p in D.glob("UNSW_2018_IoT_Botnet_Dataset_*.csv") if "Feature_Names" not in p.name],
               key=lambda p: int(re.search(r"_(\d+)\.csv$", p.name).group(1)))
print("Data files:", len(files))

for f in files:
    dst = OUT / (f.stem.split("_")[-1].zfill(2) + ".parquet")
    if dst.exists():
        print("skip", f.name, flush=True); continue
    t0, n_read, pools, counts = time.time(), 0, {}, {}
    rd = pd.read_csv(f, header=None, names=names, usecols=KEEP, dtype=str, na_filter=False,
                     on_bad_lines="skip", chunksize=CHUNK)
    for ch in rd:
        n_read += len(ch)
        ch["grp"] = ch["category"] + "|" + ch["subcategory"]
        for g, sub in ch.groupby("grp", sort=False):
            counts[g] = counts.get(g, 0) + len(sub)
            sub = sub.drop_duplicates(subset=FEATS)
            sub = sub.assign(_u=rng.random(len(sub)))
            if len(sub) > CAP:
                sub = sub.nsmallest(CAP, "_u")
            if g in pools:
                sub = pd.concat([pools[g], sub]).drop_duplicates(subset=FEATS)
                if len(sub) > CAP:
                    sub = sub.nsmallest(CAP, "_u")
            pools[g] = sub
    out = pd.concat(list(pools.values()), ignore_index=True).drop(columns=["_u","grp"])
    out.insert(0, "file", f.stem.split("_")[-1])
    out.to_parquet(dst, index=False)
    pd.Series(counts, name="flows_read").to_csv(OUT / (dst.stem + "_counts.csv"))
    print("%s: %s flows in %.0fs | kept %s" % (f.name, format(n_read, ","), time.time() - t0, format(len(out), ",")), flush=True)

parts = [pd.read_parquet(p) for p in sorted(OUT.glob("*.parquet"))]
allk = pd.concat(parts, ignore_index=True)
print("\n=== FILES DONE:", len(parts), "| ROWS KEPT:", len(allk), "===")
tot = pd.Series(dtype="float64")
for p in OUT.glob("*_counts.csv"):
    tot = tot.add(pd.read_csv(p, index_col=0).iloc[:, 0], fill_value=0)
print("\n=== TOTAL FLOWS READ PER CATEGORY|SUBCATEGORY ===")
print(tot.astype("int64").sort_values(ascending=False).to_string())
print("   TOTAL:", int(tot.sum()))
print("\n=== ROWS KEPT PER CATEGORY|SUBCATEGORY ===")
print(allk.groupby(["category","subcategory"]).size().to_string())
print("\n=== attack COLUMN vs category (sanity check) ===")
print(pd.crosstab(allk["category"], allk["attack"]).to_string())
print("\n=== sample values: flgs / proto / state ===")
for c in ["flgs","proto","state"]:
    print(c, allk[c].value_counts().head(8).to_dict())
