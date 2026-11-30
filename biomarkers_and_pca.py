import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

from Src.config import SEED_VALUE, OUTPUT_DIR
from Src.data_loader import load_golub, load_gse, merge_gse_cohorts
from Src.preprocessing import SignPreservingTransformer, SampleWiseStandardizer

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def main():
    print("1/4 Veriler yükleniyor...", flush=True)
    X_golub, y_golub, meta = load_golub()
    X_ext1, y_ext1, _ = merge_gse_cohorts("GSE6891", "GSE26713")
    X_ext2, y_ext2, _ = load_gse("GSE13159")

    common_genes = sorted(list(set(X_golub.columns) & set(X_ext1.columns) & set(X_ext2.columns)))
    n_train = meta["train_samples"]

    X_train, y_train = X_golub.iloc[:n_train][common_genes], y_golub[:n_train]
    X_test_int, y_test_int = X_golub.iloc[n_train:][common_genes], y_golub[n_train:]

    # 1) TABLO 1: KOHORT ÖZET TABLOSU
    print("2/4 Tablo 1 oluşturuluyor...", flush=True)
    cohort_rows = []
    for name, plat, X_d, y_d in [
        ("Golub (Train)", "GPL31", X_train, y_train),
        ("Golub (Internal Test)", "GPL31", X_test_int, y_test_int),
        ("External GSE6891+26713", "GPL570", X_ext1[common_genes], y_ext1),
        ("External GSE13159", "GPL570", X_ext2[common_genes], y_ext2),
    ]:
        valid = pd.notna(y_d)
        yv = y_d[valid].astype(int)
        n_all = int(np.sum(yv == 0))
        n_aml = int(np.sum(yv == 1))
        cohort_rows.append({
            "Cohort": name,
            "Platform": plat,
            "Total_Samples": len(yv),
            "ALL_Count": n_all,
            "AML_Count": n_aml,
            "AML_Ratio_Pct": round(100.0 * n_aml / len(yv), 1),
        })
    df_cohorts = pd.DataFrame(cohort_rows)
    df_cohorts.to_csv(os.path.join(OUTPUT_DIR, "table1_cohort_summary.csv"), index=False)
    print("\n=== TABLO 1: KOHORT ÖZETİ ===", flush=True)
    print(df_cohorts.to_string(index=False), flush=True)

    # 2) ŞEKİL 4: EN ÖNEMLİ 15 BİYOBELİRTEÇ GEN (LOGISTIC REGRESSION KATSAYILARI)
    print("3/4 Şekil 4 (Biyobelirteç Genler) çiziliyor...", flush=True)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("sign_transform", SignPreservingTransformer("arsinh", 100.0)),
        ("sample_norm", SampleWiseStandardizer()),
        ("feature_select", SelectKBest(score_func=f_classif, k=200)),
        ("feature_scaler", StandardScaler()),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED_VALUE)),
    ])
    pipe.fit(X_train, y_train)

    selected_mask = pipe.named_steps["feature_select"].get_support()
    selected_genes = np.array(common_genes)[selected_mask]
    coefs = pipe.named_steps["classifier"].coef_.flatten()

    top_idx = np.argsort(np.abs(coefs))[-15:]
    top_genes = selected_genes[top_idx]
    top_coefs = coefs[top_idx]

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    colors = ["#ff7f0e" if c > 0 else "#1f77b4" for c in top_coefs]
    ax.barh(top_genes, top_coefs, color=colors)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("L2-Logistic Regression Weight (Negative: ALL, Positive: AML)")
    ax.set_title("Top 15 Cross-Platform Discriminative Biomarker Genes", fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig4_top_biomarkers.png"))
    plt.close()

    # 3) ŞEKİL 5: PCA İLE PLATFORM HİZALAMA (ÖNCESİ VS SONRASI)
    print("4/4 Şekil 5 (PCA Platform Hizalama) çiziliyor...", flush=True)
    imp = SimpleImputer(strategy="median").fit(X_train)
    X_tr_raw = imp.transform(X_train)
    X_e1_raw = imp.transform(X_ext1[common_genes])
    X_e2_raw = imp.transform(X_ext2[common_genes])

    sign_t = SignPreservingTransformer("arsinh", 100.0)
    norm_t = SampleWiseStandardizer()

    X_tr_aligned = norm_t.transform(sign_t.transform(X_tr_raw))
    X_e1_aligned = norm_t.transform(sign_t.transform(X_e1_raw))
    X_e2_aligned = norm_t.transform(sign_t.transform(X_e2_raw))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, (d_tr, d_e1, d_e2, title) in zip(axes, [
        (X_tr_raw, X_e1_raw, X_e2_raw, "Before Alignment (Raw Platform Scale)"),
        (X_tr_aligned, X_e1_aligned, X_e2_aligned, "After Arsinh + Sample-Wise Standardization"),
    ]):
        pca = PCA(n_components=2, random_state=SEED_VALUE)
        all_data = np.vstack([d_tr, d_e1, d_e2])
        coords = pca.fit_transform(all_data)
        n1, n2 = len(d_tr), len(d_e1)
        ax.scatter(coords[:n1, 0], coords[:n1, 1], alpha=0.8, s=25, label="Golub GPL31 (n=38)", color="#2ca02c")
        ax.scatter(coords[n1:n1+n2, 0], coords[n1:n1+n2, 1], alpha=0.35, s=15, label="GSE6891+26713 GPL570 (n=648)", color="#1f77b4")
        ax.scatter(coords[n1+n2:, 0], coords[n1+n2:, 1], alpha=0.35, s=15, label="GSE13159 GPL570 (n=1158)", color="#ff7f0e")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="best", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig5_pca_alignment.png"))
    plt.close()
    print("Tablo 1, Şekil 4 ve Şekil 5 outputs/ klasörüne kaydedildi!", flush=True)


if __name__ == "__main__":
    main()