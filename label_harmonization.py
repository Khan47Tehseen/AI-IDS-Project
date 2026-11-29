"""
Cross-dataset label harmonization.

Maps each dataset's native multi-class labels into one shared coarse scheme:

  0 Benign
  1 DoS_DDoS
  2 Recon_Scan
  3 Botnet_Malware
  4 Other

Does NOT change features or train/val/test membership.
Adds column y_harmonized to each split parquet and saves mapping artifacts.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "processed"

HARMONIZED_CLASSES = ["Benign", "DoS_DDoS", "Recon_Scan", "Botnet_Malware", "Other"]
CLASS_TO_ID = {c: i for i, c in enumerate(HARMONIZED_CLASSES)}

# Native class name (from each dataset's label_encoder) -> harmonized class name
MAPPINGS: dict[str, dict[str, str]] = {
    "botiot": {
        "Normal": "Benign",
        "DoS": "DoS_DDoS",
        "DDoS": "DoS_DDoS",
        "Reconnaissance": "Recon_Scan",
        "Theft": "Other",
    },
    "cic": {
        "benign": "Benign",
        "dos": "DoS_DDoS",
        "ddos": "DoS_DDoS",
        "recon": "Recon_Scan",
        "malware": "Botnet_Malware",
        "bruteforce": "Other",
        "mitm": "Other",
        "web": "Other",
    },
    "nbaiot": {
        "benign": "Benign",
        "gafgyt_scan": "Recon_Scan",
        "mirai_scan": "Recon_Scan",
        # Botnet flood / junk / combo traffic treated as volumetric DoS/DDoS-like
        "gafgyt_combo": "DoS_DDoS",
        "gafgyt_junk": "DoS_DDoS",
        "gafgyt_tcp": "DoS_DDoS",
        "gafgyt_udp": "DoS_DDoS",
        "mirai_ack": "DoS_DDoS",
        "mirai_syn": "DoS_DDoS",
        "mirai_udp": "DoS_DDoS",
        "mirai_udpplain": "DoS_DDoS",
    },
    "iot23": {
        "Benign": "Benign",
        "DDoS": "DoS_DDoS",
        "PortScan": "Recon_Scan",
        "C&C": "Botnet_Malware",
        "Okiru": "Botnet_Malware",
        "Attack": "Botnet_Malware",
    },
}

DATASETS = {
    "botiot": PROCESSED / "botiot",
    "cic": PROCESSED / "cic_iiot_2025",
    "nbaiot": PROCESSED / "nbaiot",
    "iot23": PROCESSED / "iot23",
}


def _apply_one(name: str, path: Path) -> None:
    le = joblib.load(path / "label_encoder.pkl")
    native = list(le.classes_)
    mapping = MAPPINGS[name]

    missing = [c for c in native if c not in mapping]
    if missing:
        raise ValueError(f"{name}: unmapped native classes: {missing}")

    # id maps: native multi id -> harmonized id
    native_to_h = {i: CLASS_TO_ID[mapping[c]] for i, c in enumerate(native)}

    print(f"\n=== {name} ===")
    print("native -> harmonized:")
    for c in native:
        print(f"  {c:20s} -> {mapping[c]}")

    for split in ("train", "val", "test"):
        f = path / f"{split}.parquet"
        df = pd.read_parquet(f)
        if "y_multi" not in df.columns:
            raise ValueError(f"{f} missing y_multi")
        df["y_harmonized"] = df["y_multi"].map(native_to_h).astype("int8")
        if df["y_harmonized"].isna().any():
            raise ValueError(f"{name}/{split}: NaN in y_harmonized")
        df.to_parquet(f, index=False)
        counts = (
            df["y_harmonized"]
            .map({i: c for i, c in enumerate(HARMONIZED_CLASSES)})
            .value_counts()
            .reindex(HARMONIZED_CLASSES, fill_value=0)
        )
        print(f"{split}: {counts.to_dict()}")

    joblib.dump(HARMONIZED_CLASSES, path / "harmonized_classes.pkl")
    joblib.dump(
        {
            "classes": HARMONIZED_CLASSES,
            "native_classes": native,
            "mapping_native_to_harmonized": mapping,
            "native_id_to_harmonized_id": native_to_h,
        },
        path / "harmonized_mapping.pkl",
    )


def main() -> None:
    for name, path in DATASETS.items():
        _apply_one(name, path)

    # Shared project-level artifact
    out = ROOT / "processed" / "harmonized_label_scheme.pkl"
    joblib.dump(
        {
            "classes": HARMONIZED_CLASSES,
            "mappings": MAPPINGS,
            "note": (
                "Cross-dataset label harmonization only. "
                "Feature spaces remain dataset-specific; do not concatenate X across datasets."
            ),
        },
        out,
    )
    print("\nSaved shared scheme:", out)
    print("DONE.")


if __name__ == "__main__":
    main()
