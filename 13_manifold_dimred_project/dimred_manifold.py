import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist, squareform
from sklearn.datasets import make_circles
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import MDS

warnings.filterwarnings("ignore")

OUTPUT_PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def load_sensor_data():
    """Membuat dataset pola non-linear (concentric circles + fitur tambahan berdimensi tinggi)."""
    np.random.seed(42)
    X_circle, y = make_circles(n_samples=400, factor=0.35, noise=0.06, random_state=42)
    noise_features = np.random.normal(0, 0.25, size=(400, 6))
    X_full = np.hstack([X_circle, noise_features])

    cols = [f"sensor_{i}" for i in range(1, X_full.shape[1] + 1)]
    return pd.DataFrame(X_full, columns=cols), pd.Series(y, name="status_mesin")


def load_branch_distance_matrix():
    """Membuat matriks jarak kemiripan antar 8 cabang toko untuk demo MDS."""
    np.random.seed(42)
    cabang = ["Jakarta", "Bandung", "Semarang", "Yogyakarta", "Surabaya", "Malang", "Medan", "Makassar"]
    profil = np.random.uniform(10, 100, size=(len(cabang), 5))
    dist_matrix = squareform(pdist(profil, metric="euclidean"))
    return cabang, pd.DataFrame(np.round(dist_matrix, 1), index=cabang, columns=cabang)


def plot_2d_comparison(projections: dict, y, filename: str = "pca_vs_kpca.png"):
    """Membandingkan hasil proyeksi 2D beberapa metode reduksi dimensi."""
    fig, axes = plt.subplots(1, len(projections), figsize=(6 * len(projections), 5))
    if len(projections) == 1:
        axes = [axes]

    for ax, (name, coords) in zip(axes, projections.items()):
        ax.scatter(coords[:, 0], coords[:, 1], c=y, cmap="coolwarm", s=25, edgecolors="k", linewidths=0.3)
        ax.set(title=name, xlabel="Component 1", ylabel="Component 2")

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Plot perbandingan disimpan ke: {save_path}")
    return fig


def plot_mds_map(coords_2d: np.ndarray, labels: list, filename: str = "mds_branch_map.png"):
    """Memvisualisasikan peta kemiripan cabang hasil MDS 2D."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(coords_2d[:, 0], coords_2d[:, 1], s=120, color="steelblue", edgecolors="k")
    for i, name in enumerate(labels):
        ax.annotate(name, (coords_2d[i, 0], coords_2d[i, 1]), textcoords="offset points", xytext=(6, 6))
    ax.set(title="Peta Kemiripan Profil Cabang (Metric MDS)", xlabel="MDS Dim 1", ylabel="MDS Dim 2")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Peta MDS disimpan ke: {save_path}")
    return fig