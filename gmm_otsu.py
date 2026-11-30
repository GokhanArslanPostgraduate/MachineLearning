import os
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, matthews_corrcoef

from Src.config import SEED_VALUE, OUTPUT_DIR
from Src.data_loader import load_golub, load_gse, merge_gse_cohorts
from Src.preprocessing import (
    SignPreservingTransformer,
    SampleWiseStandardizer,
    unsupervised_otsu_threshold,
    unsupervised_gmm_threshold,
)


def evaluate_predictions(y_true, y_pred, y_prob=None):
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "F1_Macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "MCC": round(matthews_corrcoef(y_true, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_true, y_prob), 4) if y_prob is not None else np.nan
    }


def main():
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
        "Random_Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED_VALUE, n_jobs=-1),
    }

    all_results = []

    for model_name, clf in models.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("sign_transform", SignPreservingTransformer(method="arsinh", scale_factor=100.0)),
            ("sample_norm", SampleWiseStandardizer()),
            ("feature_select", SelectKBest(score_func=f_classif, k=200)),
            ("feature_scaler", StandardScaler()),
            ("classifier", clf)
        ])
        pipe.fit(X_train, y_train)

        for test_name, (X_eval, y_eval) in test_sets.items():
            valid = pd.notna(y_eval)
            X_v, y_v = X_eval.iloc[valid], y_eval[valid].astype(int)

            y_prob = pipe.predict_proba(X_v)[:, 1]

            # 1) Standart sabit eşik (0.50)
            # 2) Denetimsiz Otsu eşiği
            # 3) Denetimsiz GMM eşiği
            calibrators = {
                "Fixed_0.50": 0.50,
                "Unsupervised_Otsu": unsupervised_otsu_threshold(y_prob),
                "Unsupervised_GMM": unsupervised_gmm_threshold(y_prob, random_state=SEED_VALUE),
            }

            for cal_name, thresh in calibrators.items():
                y_pred = (y_prob >= thresh).astype(int)
                metrics = evaluate_predictions(y_v, y_pred, y_prob)
                metrics.update({
                    "Calibrator": cal_name,
                    "Threshold": round(thresh, 4),
                    "Model": model_name,
                    "Cohort": test_name,
                    "Samples": len(y_v),
                })
                all_results.append(metrics)

    df = pd.DataFrame(all_results)[
        ["Calibrator", "Model", "Cohort", "Samples", "Threshold", "Accuracy", "F1_Macro", "MCC", "ROC_AUC"]
    ]
    df.to_csv(os.path.join(OUTPUT_DIR, "exp03_calibration_results.csv"), index=False)
    print("\n=== DENEY 3: DENETİMSİZ OLASILIK KALİBRASYONU (OTSU & GMM) SONUÇLARI ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()