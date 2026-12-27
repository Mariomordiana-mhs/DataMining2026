import os
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.spatial.distance import euclidean, cityblock, cosine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.cluster import DBSCAN

warnings.filterwarnings("ignore")

OUTPUT_PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def load_retail_data() -> pd.DataFrame:
    """Membuat dataset simulasi pelanggan ritel + beberapa transaksi anomali/outlier."""
    np.random.seed(42)

    # 3 segmen pelanggan utama (tumpang tindih ringan agar cocok untuk GMM)
    s1 = np.random.multivariate_normal([3, 180, 12], [[1.2, 20, 2], [20, 2500, 30], [2, 30, 6]], size=140)
    s2 = np.random.multivariate_normal([12, 650, 7], [[4.0, 50, -3], [50, 12000, -40], [-3, -40, 5]], size=160)
    s3 = np.random.multivariate_normal([24, 1400, 2], [[6.0, 120, -4], [120, 28000, -50], [-4, -50, 2]], size=100)

    # 15 transaksi anomali ekstrem (untuk diuji DBSCAN)
    outliers = np.column_stack([
        np.random.uniform(35, 55, 15),
        np.random.uniform(2500, 4200, 15),
        np.random.uniform(1, 25, 15),
    ])

    raw = np.vstack([s1, s2, s3, outliers])
    df = pd.DataFrame(raw, columns=["frekuensi_bln", "rata_belanja_ribu", "hari_terakhir_belanja"])
    df["frekuensi_bln"] = np.clip(np.round(df["frekuensi_bln"], 1), 1, None)
    df["rata_belanja_ribu"] = np.clip(np.round(df["rata_belanja_ribu"], 1), 50, None)
    df["hari_terakhir_belanja"] = np.clip(np.round(df["hari_terakhir_belanja"], 1), 1, None)
    return df


def compare_distance_metrics(X_scaled: np.ndarray, idx_a: int = 0, idx_b: int = 1) -> pd.Series:
    """Membandingkan jarak Euclidean, Manhattan, dan Cosine antara 2 pelanggan."""
    a, b = X_scaled[idx_a], X_scaled[idx_b]
    return pd.Series({
        "Euclidean": round(float(euclidean(a, b)), 4),
        "Manhattan (Cityblock)": round(float(cityblock(a, b)), 4),
        "Cosine Distance": round(float(cosine(a, b)), 4),
    }, name=f"Pelanggan {idx_a} vs {idx_b}")


def find_optimal_gmm(X_scaled: np.ndarray, max_k: int = 6):
    """Menghitung AIC & BIC untuk memilih jumlah komponen GMM terbaik."""
    k_range = list(range(1, max_k + 1))
    bics, aics = [], []
    for k in k_range:
        gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=42)
        gmm.fit(X_scaled)
        bics.append(gmm.bic(X_scaled))
        aics.append(gmm.aic(X_scaled))

    res = pd.DataFrame({"k": k_range, "BIC": bics, "AIC": aics}).set_index("k")
    fig, ax = plt.subplots(figsize=(8, 4))
    res.plot(marker="o", ax=ax)
    ax.set(title="Pemilihan Jumlah Segmen GMM (BIC & AIC)", xlabel="Jumlah Komponen (k)", ylabel="Skor")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_PLOTS_DIR, "gmm_bic_aic.png"), dpi=150)
    return res, int(res["BIC"].idxmin())


def plot_clusters_2d(X_2d: np.ndarray, labels: np.ndarray, title: str, filename: str):
    """Visualisasi hasil clustering pada ruang 2D (hasil PCA)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap="viridis", s=30, alpha=0.85, edgecolors="k", linewidths=0.3)
    ax.set(title=title, xlabel="PC1", ylabel="PC2")
    plt.colorbar(scatter, ax=ax, label="Cluster (-1 = Noise/Outlier)")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Plot disimpan ke: {save_path}")
    return fig