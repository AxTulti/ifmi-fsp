import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from multiviewstacking import MultiViewStacking
from sklearn.ensemble import RandomForestClassifier

def _rbf_kernel_matrix(X: np.ndarray, sigma: float) -> np.ndarray:
    """Compute the Gaussian RBF kernel matrix K[i,j] = exp(-||x_i - x_j||^2 / (2 * sigma^2)).

    Uses the expansion ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a·b to avoid
    forming an explicit n×n×d difference tensor, keeping memory O(n^2).
    """
    # X: (n, d)
    sq_norms = np.sum(X ** 2, axis=1)                      # (n,)
    # Squared‑distance matrix via the expansion trick
    sq_dists = sq_norms[:, None] + sq_norms[None, :] - 2.0 * X @ X.T  # (n, n)
    np.maximum(sq_dists, 0.0, out=sq_dists)                 # clamp numerical noise
    return np.exp(-sq_dists / (2.0 * sigma * sigma))


def _median_bandwidth(X: np.ndarray) -> float:
    """Median heuristic: sigma = median of pairwise distances (upper triangle only for speed)."""
    sq_norms = np.sum(X ** 2, axis=1)
    sq_dists = sq_norms[:, None] + sq_norms[None, :] - 2.0 * X @ X.T
    np.maximum(sq_dists, 0.0, out=sq_dists)
    # Extract upper‑triangle (excluding diagonal) for median
    triu_idx = np.triu_indices_from(sq_dists, k=1)
    median_dist = np.sqrt(np.median(sq_dists[triu_idx]))
    # Guard against zero (e.g. constant features)
    return median_dist if median_dist > 0.0 else 1.0


def _center_kernel(K: np.ndarray) -> np.ndarray:
    """Double‑center a kernel matrix: Kc = H @ K @ H, where H = I - 1/n·11^T.

    Implemented without materializing H to stay O(n^2).
    """
    n = K.shape[0]
    row_mean = K.mean(axis=1, keepdims=True)  # (n, 1)
    col_mean = K.mean(axis=0, keepdims=True)  # (1, n)
    total_mean = K.mean()
    return K - row_mean - col_mean + total_mean


def _hsic_biased(Kc: np.ndarray, Lc: np.ndarray) -> float:
    """Biased HSIC estimator: HSIC_b = (1/n^2) * trace(Kc @ Lc).

    Using the identity trace(A @ B) = sum(A * B^T) — but since Lc is
    symmetric, B^T = B, so this is just the Frobenius inner product.
    """
    n = Kc.shape[0]
    return float(np.sum(Kc * Lc)) / (n * n)


def get_inter_view_redundancy(views: list[pd.DataFrame]):
    """Measure inter‑view redundancy via normalised HSIC (≈ CKA).

    For every pair of views (i, j) we compute:

        nHSIC(i,j) = HSIC(K_i, K_j) / sqrt(HSIC(K_i, K_i) * HSIC(K_j, K_j))

    which is equivalent to Centered Kernel Alignment (CKA) when using the
    biased HSIC estimator.  The value lies in [0, 1]: 0 = independent,
    1 = perfectly dependent.

    Kernel: Gaussian RBF with bandwidth chosen by the median heuristic.
    Standardisation: each view is z‑scored before kernel computation so
    that scale differences across views don't dominate.
    """
    n_views = len(views)

    # --- 1. Pre‑compute centred kernel matrices and self‑HSIC for each view ---
    centered_kernels: list[np.ndarray] = []
    self_hsic: list[float] = []

    scaler = StandardScaler()

    for v in views:
        X = scaler.fit_transform(v.values.astype(np.float64))  # z‑score
        sigma = _median_bandwidth(X)
        K = _rbf_kernel_matrix(X, sigma)
        Kc = _center_kernel(K)
        centered_kernels.append(Kc)
        self_hsic.append(_hsic_biased(Kc, Kc))

    # --- 2. Pairwise normalised HSIC (CKA) ---
    cka_scores: list[float] = []
    for i in range(n_views):
        for j in range(i + 1, n_views):
            hsic_ij = _hsic_biased(centered_kernels[i], centered_kernels[j])
            denom = np.sqrt(self_hsic[i] * self_hsic[j])
            nhsic = hsic_ij / denom if denom > 0.0 else 0.0
            cka_scores.append(nhsic)

    inter_view_redundancy = float(np.mean(cka_scores)) if cka_scores else np.nan
    return inter_view_redundancy
    

def get_intra_view_redundancy(views: list[pd.DataFrame]):
    intra_corrs = []
    for v in views:
        if v.shape[1] < 2:
            continue
        c = np.abs(np.corrcoef(v.values, rowvar=False))
        triu_idx = np.triu_indices_from(c, k=1)
        if len(triu_idx[0]) > 0:
            intra_corrs.append(np.mean(c[triu_idx]))
        
    intra_view_redundancy = float(np.mean(intra_corrs)) if intra_corrs else np.nan
    return intra_view_redundancy
    

def get_silhouette_score(target:pd.Series, views: list[pd.DataFrame]):
    y = target.values
    
    n_classes = len(np.unique(y))
    sil_scores = []
    for v in views:
        X_scaled = StandardScaler().fit_transform(v.values)
        km = KMeans(n_clusters=n_classes, random_state=42, n_init='auto')
        cluster_labels = km.fit_predict(X_scaled)
        sil_scores.append(silhouette_score(X_scaled, cluster_labels))
        
    avg_silhouette = float(np.mean(sil_scores))
    return avg_silhouette
    

def get_MVCA(views: list[pd.DataFrame], df: pd.DataFrame, indexes: list[list[int]], target:str):
    results = []
    
    for seed in [10, 20, 30, 40, 50]:
        X_train, X_test, y_train, y_test = train_test_split(
        df.drop(columns=[target]), df[target] , test_size=0.4, random_state=seed)
        l1_models = [ RandomForestClassifier( n_estimators=50, random_state=123, n_jobs=6 ) for _ in views ]
        
        m_meta = RandomForestClassifier(n_estimators=50, random_state=123, n_jobs=6)
        
        model = MultiViewStacking(views_indices = indexes,
                                first_level_learners = l1_models,
                                meta_learner = m_meta)
        
        #results = cross_val_score(model, df.drop(columns=[target]).to_numpy() , df[target].to_numpy(), cv=5)
        model.fit(X_train, y_train)
        
        result = model.score(X_test, y_test)
        results.append(result)
    
    return np.mean(results)

def evaluate_multiview_segmentation(views: list[pd.DataFrame], views_indexes: list[list[int]], df: pd.DataFrame, target: str) -> dict[str, float]:
    
    inter_view_redundancy = get_inter_view_redundancy(views)
    intra_view_redundancy = get_intra_view_redundancy(views)
    silhouette_score_avg = get_silhouette_score(df[target], views)
    MVCA = get_MVCA(views, df, views_indexes, target)
    
    return {
        "Total Selected Features": sum(v.shape[1] for v in views),
        "Inter-View Redundancy (Lower is better)": inter_view_redundancy,
        "Intra-View Redundancy (Lower is better)": intra_view_redundancy,
        "MVL Accuracy (Higher is better)": MVCA,
        "View Silhouette Score (Higher is better)": silhouette_score_avg
    }