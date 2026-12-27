import os
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD, NMF

warnings.filterwarnings("ignore")

OUTPUT_PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def load_interaction_matrix() -> pd.DataFrame:
    """Membuat matriks non-negatif interaksi pelanggan x kategori produk (simulasi e-commerce)."""
    np.random.seed(42)
    produk = [
        "Laptop", "Mouse", "Keyboard",
        "Skincare", "Lipstick", "Parfum",
        "Sepatu_Lari", "Jersey", "Dumbbell",
    ]
    n_users = 150

    # 3 pola pembelian dasar (non-negatif)
    base_patterns = np.array([
        [8, 6, 7, 0, 0, 1, 0, 0, 0],  # Tech buyer
        [0, 1, 0, 9, 7, 8, 1, 0, 0],  # Beauty buyer
        [0, 0, 0, 1, 0, 0, 8, 7, 6],  # Sports buyer
    ])

    dominant_group = np.random.choice([0, 1, 2], size=n_users, p=[0.4, 0.35, 0.25])
    matrix = np.array([
        np.clip(base_patterns[g] + np.random.randint(0, 3, size=len(produk)), 0, None)
        for g in dominant_group
    ])

    return pd.DataFrame(matrix, columns=produk, index=[f"U{i+1:03d}" for i in range(n_users)])


def plot_factor_heatmap(components: np.ndarray, columns: list, title: str, filename: str):
    """Menampilkan heatmap bobot komponen laten terhadap tiap produk."""
    df_comp = pd.DataFrame(
        components,
        columns=columns,
        index=[f"Faktor_{i+1}" for i in range(components.shape[0])],
    )
    fig, ax = plt.subplots(figsize=(10, 3.8))
    sns.heatmap(df_comp, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Heatmap faktor disimpan ke: {save_path}")
    return df_comp