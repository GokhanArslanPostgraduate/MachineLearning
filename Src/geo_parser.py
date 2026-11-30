import gzip
import os
import re
import pandas as pd
from Src.config import DATA_RAW_DIR, DATA_PROC_DIR


def classify_leukemia_label(text: str):
    """
    Klinik metinden yalnızca kesin ALL ve AML hastalarını ayırır.
    CLL, CML, MDS, sağlıklı kontrol veya belirsiz kayıtları None döndürerek eler.
    """
    t = text.lower()

    # ALL/AML dışındaki alt tipleri ve kontrolleri ele
    exclude_patterns = [
        r"\bcll\b", r"chronic lymphocytic",
        r"\bcml\b", r"chronic myeloid", r"chronic myelogenous",
        r"\bmds\b", r"myelodysplastic",
        r"non-leukemia", r"healthy", r"normal control", r"bone marrow donor"
    ]
    for pat in exclude_patterns:
        if re.search(pat, t):
            return None

    # Kesin ALL eşleşmesi (kelime sınırı \b ile sıradan 'all' kelimesi engellenir)
    is_all = bool(
        re.search(r"acute lymphoblastic|acute lymphoid|\bt-all\b|\bb-all\b|\bc-all\b|\bpre-b-all\b|\bpro-b-all\b", t)
        or re.search(r"(?:diagnosis|subtype|disease|leukemia|type)\s*[:=]\s*all\b", t)
    )

    # Kesin AML eşleşmesi
    is_aml = bool(
        re.search(r"acute myeloid|acute myelogenous|acute myeloblastic|\baml\b", t)
    )

    if is_all and not is_aml:
        return "ALL"
    if is_aml and not is_all:
        return "AML"
    return None


def parse_series_matrix(gz_filename: str, geo_id: str):
    file_path = os.path.join(DATA_RAW_DIR, gz_filename)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dosya bulunamadı: {file_path}")

    print(f"--- {geo_id} işleniyor ---")
    metadata_lines = []
    matrix_start_row = 0

    with gzip.open(file_path, "rt", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if line.startswith(("!Sample_characteristics_ch1", "!Sample_title", "!Sample_source_name_ch1")):
                metadata_lines.append(line.strip())
            if line.startswith("!series_matrix_table_begin"):
                matrix_start_row = idx + 1
                break

    expr_df = pd.read_csv(
        file_path,
        sep="\t",
        skiprows=matrix_start_row,
        comment="!",
        index_col=0,
        compression="gzip"
    )
    if "!series_matrix_table_end" in expr_df.index:
        expr_df = expr_df.drop("!series_matrix_table_end")

    expr_df.index = expr_df.index.astype(str).str.strip()
    expr_df.columns = expr_df.columns.astype(str).str.strip()

    sample_ids = expr_df.columns.tolist()
    clinical_text = {sid: "" for sid in sample_ids}

    for line in metadata_lines:
        parts = line.split("\t")[1:]
        if len(parts) == len(sample_ids):
            for sid, val in zip(sample_ids, parts):
                clinical_text[sid] += " " + val.strip('"').strip()

    valid_samples = []
    labels = []
    for sid in sample_ids:
        lbl = classify_leukemia_label(clinical_text[sid])
        if lbl is not None:
            valid_samples.append(sid)
            labels.append(lbl)

    expr_filtered = expr_df[valid_samples]
    actual_df = pd.DataFrame({"patient": valid_samples, "cancer": labels})

    expr_filtered.to_csv(os.path.join(DATA_PROC_DIR, f"{geo_id}_expression_matrix.csv"))
    actual_df.to_csv(os.path.join(DATA_PROC_DIR, f"{geo_id}_actual.csv"), index=False)

    print(f"{geo_id} tamamlandı -> ALL: {labels.count('ALL')}, AML: {labels.count('AML')} (Elenen: {len(sample_ids) - len(valid_samples)})")