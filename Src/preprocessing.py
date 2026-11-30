import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.mixture import GaussianMixture


class SignPreservingTransformer(BaseEstimator, TransformerMixin):
    """
    Mikrodizi verilerindeki negatif değerleri (baskılanmış genleri) kırpmadan
    ve NaN üretmeden normalize eden işaret koruyucu dönüştürücü.
    """
    def __init__(self, method: str = "arsinh", scale_factor: float = 100.0):
        self.method = method
        self.scale_factor = scale_factor

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        if self.method == "arsinh":
            return np.arcsinh(X_arr / self.scale_factor)
        elif self.method == "signed_log2":
            return np.sign(X_arr) * np.log2(np.abs(X_arr) + 1.0)
        raise ValueError("Desteklenmeyen dönüşüm yöntemi.")


class SampleWiseStandardizer(BaseEstimator, TransformerMixin):
    """
    Her hastanın kendi gen ifade vektörünü kendi içinde Z-skoruna çevirir.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        means = np.nanmean(X_arr, axis=1, keepdims=True)
        stds = np.nanstd(X_arr, axis=1, keepdims=True) + 1e-8
        return (X_arr - means) / stds


class InductiveComBat(BaseEstimator, TransformerMixin):
    """
    Johnson et al. (2007) Parametrik Empirical Bayes ComBat algoritmasının
    veri sızıntısız (inductive) uyarlaması.
    """
    def __init__(self, max_iter: int = 100, tol: float = 1e-4):
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=np.float64)
        self.ref_mean_ = np.mean(X_arr, axis=0)
        self.ref_std_ = np.std(X_arr, axis=0, ddof=1) + 1e-8
        self.n_ref_ = X_arr.shape[0]
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples, n_genes = X_arr.shape

        Z = (X_arr - self.ref_mean_) / self.ref_std_

        gamma_hat = np.mean(Z, axis=0)
        delta_hat_sq = np.var(Z, axis=0, ddof=1) + 1e-8

        gamma_bar = np.mean(gamma_hat)
        tau_bar_sq = np.var(gamma_hat, ddof=1) + 1e-8

        m = np.mean(delta_hat_sq)
        s2 = np.var(delta_hat_sq, ddof=1) + 1e-8
        lambda_bar = (m ** 2 + 2.0 * s2) / s2
        theta_bar = (m * (m ** 2 + s2)) / s2

        gamma_star = gamma_hat.copy()
        delta_star_sq = delta_hat_sq.copy()

        for _ in range(self.max_iter):
            gamma_old = gamma_star.copy()
            delta_old = delta_star_sq.copy()

            gamma_star = (n_samples * tau_bar_sq * gamma_hat + delta_star_sq * gamma_bar) / (
                n_samples * tau_bar_sq + delta_star_sq
            )

            sum_sq = np.sum((Z - gamma_star[None, :]) ** 2, axis=0)
            delta_star_sq = (theta_bar + 0.5 * sum_sq) / (0.5 * n_samples + lambda_bar - 1.0)

            diff_g = np.max(np.abs(gamma_star - gamma_old) / (np.abs(gamma_old) + 1e-8))
            diff_d = np.max(np.abs(delta_star_sq - delta_old) / (np.abs(delta_old) + 1e-8))
            if max(diff_g, diff_d) < self.tol:
                break

        Z_adj = (Z - gamma_star[None, :]) / np.sqrt(delta_star_sq[None, :])
        X_adj = Z_adj * self.ref_std_ + self.ref_mean_
        return X_adj


class SampleWiseRankTransformer(BaseEstimator, TransformerMixin):
    """
    YuGene / Sample-wise ECDF (Rank) dönüşümü.
    Her hastanın gen ifadelerini kendi içinde [0, 1] aralığında kümülatif yüzdelik
    sıraya çevirir. Kohort sınıf dengesizliğinden HİÇ etkilenmez.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        n_genes = X_arr.shape[1]
        ranks = np.apply_along_axis(rankdata, 1, X_arr, method="average")
        return (ranks - 0.5) / n_genes


def unsupervised_otsu_threshold(probs: np.ndarray) -> float:
    """
    Etiketlere (y_true) HİÇ bakmadan, 1 boyutlu olasılık dağılımındaki
    iki küme (ALL ve AML) arasındaki en iyi ayırıcı vadiyi (Otsu eşiği) bulur.
    """
    p = np.asarray(probs, dtype=np.float64)
    thresholds = np.linspace(0.01, 0.99, 200)
    best_thresh = 0.5
    best_var = -1.0

    for t in thresholds:
        w0 = np.mean(p < t)
        w1 = 1.0 - w0
        if w0 < 0.05 or w1 < 0.05:
            continue
        mu0 = np.mean(p[p < t])
        mu1 = np.mean(p[p >= t])
        between_var = w0 * w1 * ((mu0 - mu1) ** 2)
        if between_var > best_var:
            best_var = between_var
            best_thresh = t
    return float(best_thresh)


def unsupervised_gmm_threshold(probs: np.ndarray, random_state: int = 42) -> float:
    """
    Etiketlere HİÇ bakmadan, tahmin olasılıklarına 2-bileşenli Gaussian Mixture Model
    uygulayarak iki sınıfın kesişim/karar noktasını bulur.
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1, 1)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=random_state)
    gmm.fit(p)
    means = gmm.means_.flatten()
    if np.abs(means[0] - means[1]) < 0.05:
        return 0.5
    grid = np.linspace(min(means), max(means), 500).reshape(-1, 1)
    post = gmm.predict_proba(grid)
    high_cluster = int(np.argmax(means))
    idx = int(np.argmin(np.abs(post[:, high_cluster] - 0.5)))
    return float(grid[idx, 0])