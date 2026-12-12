import os
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.model_selection import StratifiedShuffleSplit, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
)

warnings.filterwarnings("ignore")

OUTPUT_PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def load_logistics_data() -> pd.DataFrame:
    """Memuat dataset pengiriman logistik dari file lokal atau simulasi."""
    local_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_logistik.csv")
    if os.path.exists(local_file):
        print(f"[INFO] Memuat data dari file lokal: {local_file}")
        return pd.read_csv(local_file)

    print("[INFO] Membuat dataset simulasi pengiriman logistik (2000 baris)...")
    np.random.seed(42)
    n_samples = 2000

    jarak_km = np.round(np.random.uniform(2, 120, n_samples), 1)
    berat_kg = np.round(np.random.uniform(0.5, 25.0, n_samples), 1)
    jumlah_item = np.random.randint(1, 12, n_samples)
    skor_kemacetan = np.round(np.random.uniform(1, 10, n_samples), 1)
    cuaca_buruk = np.random.choice([0, 1], n_samples, p=[0.75, 0.25])
    jam_sibuk = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])

    durasi_kirim_jam = np.round(
        1.5
        + 0.18 * jarak_km
        + 0.4 * berat_kg
        + 0.9 * skor_kemacetan
        + 3.5 * cuaca_buruk
        + 2.0 * jam_sibuk
        + np.random.normal(0, 2.0, n_samples),
        2,
    )
    durasi_kirim_jam = np.clip(durasi_kirim_jam, 1.0, 45.0)
    status_pengiriman = np.where(durasi_kirim_jam > 18.0, "terlambat", "tepat_waktu")

    return pd.DataFrame({
        "jarak_km": jarak_km,
        "berat_kg": berat_kg,
        "jumlah_item": jumlah_item,
        "skor_kemacetan": skor_kemacetan,
        "cuaca_buruk": cuaca_buruk,
        "jam_sibuk": jam_sibuk,
        "durasi_kirim_jam": durasi_kirim_jam,
        "status_pengiriman": status_pengiriman,
    })


def measure_error(y_true, y_pred, label: str) -> pd.Series:
    """Menghitung metrik klasifikasi (Accuracy, Precision, Recall, F1)."""
    return pd.Series(
        {
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision": round(precision_score(y_true, y_pred), 4),
            "recall": round(recall_score(y_true, y_pred), 4),
            "f1": round(f1_score(y_true, y_pred), 4),
        },
        name=label,
    )


def plot_decision_tree_model(model, feature_names, class_names=None, title="Decision Tree", filename="tree.png"):
    """Memvisualisasikan dan menyimpan gambar Decision Tree."""
    fig = plt.figure(figsize=(18, 10))
    plot_tree(
        model,
        filled=True,
        feature_names=feature_names,
        class_names=class_names,
        rounded=True,
        fontsize=9,
    )
    plt.title(title)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Gambar pohon disimpan ke: {save_path}")
    return fig


def plot_actual_vs_predicted(y_test, y_pred, filename="actual_vs_predicted.png"):
    """Membuat scatter plot nilai aktual vs prediksi untuk regresi."""
    fig, ax = plt.subplots(figsize=(6, 6))
    df_plot = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred}).sort_values("Actual")
    ax.scatter(df_plot["Actual"], df_plot["Predicted"], alpha=0.5, edgecolors="k", s=25)
    lims = [0, max(df_plot["Actual"].max(), df_plot["Predicted"].max()) + 2]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal (y = x)")
    ax.set(xlabel="Actual (Jam)", ylabel="Predicted (Jam)", xlim=lims, ylim=lims)
    ax.set_title("Decision Tree Regressor: Actual vs Predicted")
    ax.legend()
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Plot regresi disimpan ke: {save_path}")
    return fig


if __name__ == "__main__":
    df = load_logistics_data()
    df["status_pengiriman"] = df["status_pengiriman"].replace({"tepat_waktu": 0, "terlambat": 1}).astype(int)
    feat_cols = [c for c in df.columns if c != "status_pengiriman"]

    sss = StratifiedShuffleSplit(n_splits=1, test_size=400, random_state=42)
    train_idx, test_idx = next(sss.split(df[feat_cols], df["status_pengiriman"]))

    X_tr, y_tr = df.loc[train_idx, feat_cols], df.loc[train_idx, "status_pengiriman"]
    X_te, y_te = df.loc[test_idx, feat_cols], df.loc[test_idx, "status_pengiriman"]

    dt = DecisionTreeClassifier(random_state=42).fit(X_tr, y_tr)
    print("Full Tree -> Nodes:", dt.tree_.node_count, "| Max Depth:", dt.tree_.max_depth)
    print(pd.concat([measure_error(y_tr, dt.predict(X_tr), "train"), measure_error(y_te, dt.predict(X_te), "test")], axis=1))