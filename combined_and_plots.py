import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, matthews_corrcoef, roc_curve

from Src.config import SEED_VALUE, OUTPUT_DIR
from Src.data_loader import load_golub, load_gse, merge_gse_cohorts
from Src.preprocessing import (
    SignPreservingTransformer,
    SampleWiseStandardizer,
    SampleWiseRankTransformer,
    InductiveComBat,
    unsupervised_otsu_threshold,
    unsupervised_gmm_threshold,
)

# Akademik yayın kalitesi için Matplotlib ayarları
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def evaluate_predictions(y_true, y_pred, y_prob=None):
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "F1_Macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "MCC": round(matthews_corrcoef(y_true, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_true, y_prob), 4) if y_prob is not None else np.nan,
    }


def main():
    print("1/4 Veriler yükleniyor...", flush=True)
    X_golub, y_golub, meta = load_golub()
    X_ext1, y_ext1, _ = merge_gse_cohorts("GSE6891", "GSE26713")
    X_ext2, y_ext2, _ = load_gse("GSE13159")

    common_genes = sorted(list(set(X_golub.columns) & set(X_ext1.columns) & set(X_ext2.columns)))

    n_train = meta["train_samples"]
    X_train, y_train = X_golub.iloc[:n_train][common_genes], y_golub[:n_train]
    X_test_int, y_test_int = X_golub.iloc[n_train:][common_genes], y_golub[n_train:]

    test_sets = {
        "Golub_Internal_Test": (X_test_int, y_test_int),
        "External_GSE6891_26713": (X_ext1[common_genes], y_ext1),
        "External_GSE13159": (X_ext2[common_genes], y_ext2),
    }

    models = {
        "Logistic_Regression": LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED_VALUE),
        "Linear_SVM": SVC(kernel="linear", class_weight="balanced", probability=True, random_state=SEED_VALUE),
    }

    # --- 1) RANK-ECDF + UNSUPERVISED GMM / OTSU BİRLEŞİK DENEY ---
    print("2/4 Rank-ECDF + Kalibrasyon deneyleri çalışıyor...", flush=True)
    combined_results = []
    for model_name, clf in models.items():
        pipe_rank = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rank_ecdf", SampleWiseRankTransformer()),
            ("feature_select", SelectKBest(score_func=f_classif, k=200)),
            ("feature_scaler", StandardScaler()),
            ("classifier", clf),
        ])
        pipe_rank.fit(X_train, y_train)

        for test_name, (X_eval, y_eval) in test_sets.items():
            valid = pd.notna(y_eval)
            X_v, y_v = X_eval.iloc[valid], y_eval[valid].astype(int)
            y_prob = pipe_rank.predict_proba(X_v)[:, 1]

            calibrators = {
                "Rank_Fixed_0.50": 0.50,
                "Rank_Otsu": unsupervised_otsu_threshold(y_prob),
                "Rank_GMM": unsupervised_gmm_threshold(y_prob, random_state=SEED_VALUE),
            }
            for cal_name, thresh in calibrators.items():
                y_pred = (y_prob >= thresh).astype(int)
                metrics = evaluate_predictions(y_v, y_pred, y_prob)
                metrics.update({
                    "Pipeline": cal_name,
                    "Threshold": round(thresh, 4),
                    "Model": model_name,
                    "Cohort": test_name,
                    "Samples": len(y_v),
                })
                combined_results.append(metrics)

    df_comb = pd.DataFrame(combined_results)[
        ["Pipeline", "Model", "Cohort", "Samples", "Threshold", "Accuracy", "F1_Macro", "MCC", "ROC_AUC"]
    ]
    df_comb.to_csv(os.path.join(OUTPUT_DIR, "exp04_combined_rank_gmm_results.csv"), index=False)
    print("\n=== DENEY 4: RANK-ECDF + DENETİMSİZ KALİBRASYON SONUÇLARI ===", flush=True)
    print(df_comb.to_string(index=False), flush=True)

    # --- 2) ŞEKİL 1: OLASILIK DAĞILIMI KAYMASI VE GMM EŞİK KALİBRASYONU ---
    print("3/4 Şekil 1 ve Şekil 2 çiziliyor...", flush=True)
    svm_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("sign_transform", SignPreservingTransformer(method="arsinh", scale_factor=100.0)),
        ("sample_norm", SampleWiseStandardizer()),
        ("feature_select", SelectKBest(score_func=f_classif, k=200)),
        ("feature_scaler", StandardScaler()),
        ("classifier", SVC(kernel="linear", class_weight="balanced", probability=True, random_state=SEED_VALUE)),
    ])
    svm_pipe.fit(X_train, y_train)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ext_cohorts = [
        ("External_GSE6891_26713", "GSE6891 + GSE26713 (n=648, AML-Dominant)"),
        ("External_GSE13159", "GSE13159 MILE Cohort (n=1158, ALL-Dominant)"),
    ]

    for ax, (cname, title) in zip(axes, ext_cohorts):
        X_e, y_e = test_sets[cname]
        valid = pd.notna(y_e)
        X_v, y_v = X_e.iloc[valid], y_e[valid].astype(int)
        probs = svm_pipe.predict_proba(X_v)[:, 1]
        gmm_t = unsupervised_gmm_threshold(probs, random_state=SEED_VALUE)

        bins = np.linspace(0, 1, 35)
        ax.hist(probs[y_v == 0], bins=bins, alpha=0.65, color="#1f77b4", label="True ALL (Class 0)", density=True)
        ax.hist(probs[y_v == 1], bins=bins, alpha=0.65, color="#ff7f0e", label="True AML (Class 1)", density=True)
        ax.axvline(0.50, color="#d62728", linestyle="--", linewidth=2, label="Fixed Threshold (0.50)")
        ax.axvline(gmm_t, color="#2ca02c", linestyle="-", linewidth=2.2, label=f"Unsupervised GMM ({gmm_t:.4f})")

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Predicted Probability P(AML)")
        ax.set_ylabel("Density")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper center", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig1_probability_shift_gmm.png"))
    plt.close()

    # --- 3) ŞEKİL 2: CROSS-PLATFORM ROC EĞRİLERİ ---
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e"]
    labels_map = {
        "Golub_Internal_Test": "Golub Internal Test (n=34)",
        "External_GSE6891_26713": "External GSE6891+26713 (n=648)",
        "External_GSE13159": "External GSE13159 (n=1158)",
    }

    for (cname, (X_e, y_e)), col in zip(test_sets.items(), colors):
        valid = pd.notna(y_e)
        X_v, y_v = X_e.iloc[valid], y_e[valid].astype(int)
        probs = svm_pipe.predict_proba(X_v)[:, 1]
        fpr, tpr, _ = roc_curve(y_v, probs)
        auc_val = roc_auc_score(y_v, probs)
        ax.plot(fpr, tpr, color=col, linewidth=2.2, label=f"{labels_map[cname]} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.7, label="Random Classifier")
    ax.set_title("Cross-Platform ROC Curves (Trained on Golub GPL31, n=38)", fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig2_cross_platform_roc.png"))
    plt.close()

    # --- 4) ŞEKİL 3: YÖNTEMLER ARASI DIŞ TEST MCC KARŞILAŞTIRMASI ---
    print("4/4 Şekil 3 çiziliyor...", flush=True)
    pipelines_to_compare = {
        "Baseline\n(Fixed 0.50)": (SignPreservingTransformer("arsinh", 100.0), SampleWiseStandardizer(), None, 0.50),
        "Inductive\nComBat": (SignPreservingTransformer("arsinh", 100.0), SampleWiseStandardizer(), InductiveComBat(), 0.50),
        "Rank-ECDF\n(YuGene)": (SampleWiseRankTransformer(), None, None, 0.50),
        "Arsinh +\nGMM Calib.": (SignPreservingTransformer("arsinh", 100.0), SampleWiseStandardizer(), None, "gmm"),
    }

    mcc_records = {c: [] for c in ["External_GSE6891_26713", "External_GSE13159"]}
    method_names = list(pipelines_to_compare.keys())

    for mname, (t1, t2, t3, thresh_mode) in pipelines_to_compare.items():
        steps = [("imputer", SimpleImputer(strategy="median")), ("t1", t1)]
        if t2 is not None:
            steps.append(("t2", t2))
        if t3 is not None:
            steps.append(("t3", t3))
        steps.extend([
            ("feature_select", SelectKBest(score_func=f_classif, k=200)),
            ("feature_scaler", StandardScaler()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED_VALUE)),
        ])
        p = Pipeline(steps)
        p.fit(X_train, y_train)

        for cname in mcc_records.keys():
            X_e, y_e = test_sets[cname]
            valid = pd.notna(y_e)
            X_v, y_v = X_e.iloc[valid], y_e[valid].astype(int)
            probs = p.predict_proba(X_v)[:, 1]
            t_val = unsupervised_gmm_threshold(probs, random_state=SEED_VALUE) if thresh_mode == "gmm" else thresh_mode
            preds = (probs >= t_val).astype(int)
            mcc_records[cname].append(matthews_corrcoef(y_v, preds))

    x = np.arange(len(method_names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    rects1 = ax.bar(x - width / 2, mcc_records["External_GSE6891_26713"], width, label="External GSE6891+26713 (n=648)", color="#4c72b0")
    rects2 = ax.bar(x + width / 2, mcc_records["External_GSE13159"], width, label="External GSE13159 (n=1158)", color="#dd8452")

    ax.set_ylabel("Matthews Correlation Coefficient (MCC)")
    ax.set_title("Cross-Platform Generalization Comparison Across Alignment Strategies (Logistic Regression)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(method_names)
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True)
    for rect in list(rects1) + list(rects2):
        h = rect.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )   
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig3_method_comparison_mcc.png"))
    plt.close()
    print("Grafikler başarıyla outputs/ klasörüne kaydedildi!", flush=True)

if __name__ == "__main__":
    main()