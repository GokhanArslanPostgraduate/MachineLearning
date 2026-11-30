import os
import numpy as np
import pandas as pd
from Src.config import DATA_RAW_DIR, DATA_ANNOT_DIR, DATA_PROC_DIR


def _map_probes_to_symbols(X: pd.DataFrame, annot_filename: str, probe_col: str, symbol_col: str) -> pd.DataFrame:
    annot_path = os.path.join(DATA_ANNOT_DIR, annot_filename)
    annot = pd.read_csv(annot_path)[[probe_col, symbol_col]].dropna()
    annot[probe_col] = annot[probe_col].astype(str).str.strip()
    annot[symbol_col] = annot[symbol_col].astype(str).str.split("///").str[0].str.strip()
    mapping = dict(zip(annot[probe_col], annot[symbol_col]))

    # Yalnızca gen sembolüne karşılık gelen geçerli probları tut
    valid_probes = [c for c in X.columns if str(c) in mapping and mapping[str(c)] != ""]
    X = X[valid_probes].copy()
    X.columns = [mapping[str(c)] for c in X.columns]

    # Aynı gene ait çoklu probları silmek yerine ortalamasını al
    X = X.T.groupby(level=0).mean().T
    return X


def load_golub():
    train_raw = pd.read_csv(os.path.join(DATA_RAW_DIR, "data_set_ALL_AML_train.csv"))
    test_raw = pd.read_csv(os.path.join(DATA_RAW_DIR, "data_set_ALL_AML_independent.csv"))
    actual = pd.read_csv(os.path.join(DATA_RAW_DIR, "actual.csv"))

    actual_map = actual.set_index("patient")["cancer"].map({"ALL": 0, "AML": 1})
    actual_map.index = actual_map.index.astype(str).str.strip()

    def extract(df):
        cols = [c for c in df.columns if "call" not in c.lower() and c != "Gene Description"]
        X = df[cols].set_index("Gene Accession Number").T
        X.index = X.index.astype(str).str.strip()
        return X.apply(pd.to_numeric, errors="coerce")

    X_train = extract(train_raw)
    X_test = extract(test_raw)
    X = pd.concat([X_train, X_test], axis=0)
    y = X.index.map(actual_map).to_numpy()

    X = _map_probes_to_symbols(X, "golub_probe_annotation.csv", "Gene Accession Number", "Gene Symbol")
    return X, y, {"train_samples": len(X_train), "test_samples": len(X_test), "platform": "GPL31"}


def load_gse(geo_id: str):
    expr_path = os.path.join(DATA_PROC_DIR, f"{geo_id}_expression_matrix.csv")
    actual_path = os.path.join(DATA_PROC_DIR, f"{geo_id}_actual.csv")

    X = pd.read_csv(expr_path, index_col=0).T
    X.index = X.index.astype(str).str.strip()
    X = X.apply(pd.to_numeric, errors="coerce")

    # GPL570 prob kodlarını HUGO gen sembollerine dönüştür
    X = _map_probes_to_symbols(X, "gpl570_annotation.csv", "Probe_ID", "Gene_Symbol")

    actual = pd.read_csv(actual_path)
    actual_map = actual.set_index("patient")["cancer"].map({"ALL": 0, "AML": 1})
    actual_map.index = actual_map.index.astype(str).str.strip()
    y = X.index.map(actual_map).to_numpy()

    return X, y, {"platform": "GPL570"}


def merge_gse_cohorts(id1: str = "GSE6891", id2: str = "GSE26713"):
    X1, y1, _ = load_gse(id1)
    X2, y2, _ = load_gse(id2)

    common_genes = sorted(list(set(X1.columns).intersection(set(X2.columns))))
    X_merged = pd.concat([X1[common_genes], X2[common_genes]], axis=0)
    y_merged = np.concatenate([y1, y2])

    return X_merged, y_merged, {"platform": "GPL570 (Merged)"}