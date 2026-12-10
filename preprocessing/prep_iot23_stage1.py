import pandas as pd, numpy as np, tarfile, io, time, csv
from pathlib import Path

TAR = r"C:\AI-IDS-Project\data\iot_23_datasets_small.tar.gz"
OUT = Path(r"C:\AI-IDS-Project\processed\iot23\raw_sample")
OUT.mkdir(parents=True, exist_ok=True)
CAP, CHUNK = 25000, 500000
rng = np.random.default_rng(42)

N21 = ["ts","uid","orig_h","orig_p","resp_h","resp_p","proto","service","duration","orig_bytes",
       "resp_bytes","conn_state","local_orig","local_resp","missed_bytes","history","orig_pkts",
       "orig_ip_bytes","resp_pkts","resp_ip_bytes","tail"]
FEATS = ["resp_p","proto","service","duration","orig_bytes","resp_bytes","conn_state",
         "missed_bytes","history","orig_pkts","orig_ip_bytes","resp_pkts","resp_ip_bytes"]
KEEP = ["ts"] + FEATS + ["cat","lab_s","det_s"]

def first_data_fields(bf):
    buf = bf.peek(1 << 20).decode("latin-1")
    for line in buf.split("\n"):
        if line and not line.startswith("#"):
            return len(line.split("\t"))
    return None

def process(bf):
    nf = first_data_fields(bf)
    if nf is None:
        return None, {}, 0
    wide = nf >= 23
    names = (N21[:-1] + ["tp","lab","det"]) if wide else N21
    use = ["ts"] + FEATS + (["tp","lab","det"] if wide else ["tail"])
    rd = pd.read_csv(bf, sep="\t", comment="#", header=None, names=names, usecols=use,
                     dtype=str, na_filter=False, quoting=csv.QUOTE_NONE,
                     on_bad_lines="skip", chunksize=CHUNK)
    pools, counts, n_read, t0 = {}, {}, 0, time.time()
    for i, ch in enumerate(rd):
        n_read += len(ch)
        s = (ch["tp"] + " " + ch["lab"] + " " + ch["det"]) if wide else ch["tail"]
        tok = s.str.split()
        ch["lab_s"] = tok.str[-2].fillna("").str.lower()
        ch["det_s"] = tok.str[-1].fillna("")
        ch = ch[ch["lab_s"].isin(["benign", "malicious"])]
        if len(ch) > 0:
            dl = ch["det_s"].str.lower()
            conds = [ch["lab_s"].eq("benign").to_numpy(dtype=bool),
                     dl.str.startswith("c&c").to_numpy(dtype=bool),
                     dl.str.contains("portscan", regex=False).to_numpy(dtype=bool),
                     dl.str.startswith("ddos").to_numpy(dtype=bool),
                     dl.str.contains("okiru", regex=False).to_numpy(dtype=bool),
                     dl.str.contains("filedownload", regex=False).to_numpy(dtype=bool),
                     dl.str.contains("torii", regex=False).to_numpy(dtype=bool),
                     dl.eq("attack").to_numpy(dtype=bool)]
            labels = ["Benign","C&C","PortScan","DDoS","Okiru","FileDownload","Torii","Attack"]
            ch = ch.assign(cat=np.select(conds, labels, default="OtherMalicious"))
            for c, sub in ch[KEEP].groupby("cat", sort=False):
                counts[c] = counts.get(c, 0) + len(sub)
                sub = sub.drop_duplicates(subset=FEATS)
                sub = sub.assign(_u=rng.random(len(sub)))
                if len(sub) > CAP:
                    sub = sub.nsmallest(CAP, "_u")
                if c in pools:
                    sub = pd.concat([pools[c], sub]).drop_duplicates(subset=FEATS)
                    if len(sub) > CAP:
                        sub = sub.nsmallest(CAP, "_u")
                pools[c] = sub
        if i > 0 and i % 20 == 0:
            print("      ... %.0fM rows read, %.0fs" % (n_read / 1e6, time.time() - t0), flush=True)
    if not pools:
        return None, counts, n_read
    return pd.concat(list(pools.values()), ignore_index=True).drop(columns="_u"), counts, n_read

with tarfile.open(TAR, "r:gz") as tf:
    for m in tf:
        if not (m.isfile() and m.name.endswith("conn.log.labeled")):
            continue
        capture = m.name.split("/")[-3]
        dst = OUT / (capture + ".parquet")
        if dst.exists():
            print("skip (already done):", capture, flush=True); continue
        if m.size == 0:
            print("empty file:", capture, flush=True); continue
        t0 = time.time()
        bf = io.BufferedReader(tf.extractfile(m), buffer_size=1 << 22)
        out, counts, n_read = process(bf)
        if out is None:
            print("no usable rows:", capture, "| flows read:", n_read, flush=True); continue
        out.insert(0, "capture", capture)
        out.to_parquet(dst, index=False)
        pd.Series(counts, name="flows_read").to_csv(OUT / (capture + "_counts.csv"))
        print("%s: read %s flows in %.0fs | kept %s | flows by category: %s" %
              (capture, format(n_read, ","), time.time() - t0, format(len(out), ","), counts), flush=True)

parts = [pd.read_parquet(p) for p in sorted(OUT.glob("*.parquet"))]
allk = pd.concat(parts, ignore_index=True)
print("\n=== FILES DONE:", len(parts), "| ROWS KEPT:", len(allk), "===")
tot = pd.Series(dtype="float64")
for p in OUT.glob("*_counts.csv"):
    tot = tot.add(pd.read_csv(p, index_col=0).iloc[:, 0], fill_value=0)
print("\n=== TOTAL FLOWS READ PER CATEGORY ===")
print(tot.astype("int64").sort_values(ascending=False).to_string())
print("\n=== ROWS KEPT PER CATEGORY ===")
print(allk.groupby("cat").size().sort_values(ascending=False).to_string())
print("\n=== KEPT ROWS: CAPTURE x CATEGORY ===")
print(pd.crosstab(allk["capture"], allk["cat"]).to_string())
print("\n=== RAW DETAILED LABEL -> CATEGORY (kept rows) ===")
print(allk.groupby(["cat", "det_s"]).size().to_string())
