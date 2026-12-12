import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier

warnings.filterwarnings("ignore")

OUTPUT_PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def load_fraud_data() -> pd.DataFrame:
    """Memuat dataset log transaksi pembayaran digital."""
    local_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transaksi_fraud.csv")
    if os.path.exists(local_file):
        print(f"[INFO] Memuat data dari file lokal: {local_file}")
        return pd.read_csv(local_file)

    print("[INFO] Membuat dataset simulasi transaksi pembayaran digital (2000 baris)...")
    np.random.seed(42)
    n_samples = 2000

    nominal_ribu = np.random.exponential(scale=450, size=n_samples)
    frekuensi_per_jam = np.random.poisson(lam=2.5, size=n_samples)
    umur_akun_hari = np.random.randint(1, 1500, size=n_samples)
    jarak_ip_km = np.random.uniform(0, 1000, size=n_samples)
    skor_risiko_perangkat = np.random.uniform(0, 100, size=n_samples)

    radius = ((jarak_ip_km - 500) / 300) ** 2 + ((skor_risiko_perangkat - 60) / 25) ** 2
    is_fraud = ((radius < 0.85) | ((nominal_ribu > 1500) & (skor_risiko_perangkat > 75))).astype(int)

    return pd.DataFrame({
        "nominal_ribu": np.round(nominal_ribu, 2),
        "frekuensi_per_jam": frekuensi_per_jam,
        "umur_akun_hari": umur_akun_hari,
        "jarak_ip_km": np.round(jarak_ip_km, 2),
        "skor_risiko_perangkat": np.round(skor_risiko_perangkat, 2),
        "status": np.where(is_fraud == 1, "fraud", "normal"),
    })


def prepare_top2_features(data: pd.DataFrame):
    """Menghitung korelasi terhadap target fraud dan memilih 2 fitur teratas."""
    y = (data["status"] == "fraud").astype(int)
    fields = list(data.columns[:-1])
    correlations = data[fields].corrwith(y).sort_values()
    top2_fields = correlations.map(abs).sort_values().iloc[-2:].index

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(data[top2_fields])
    X_2d = pd.DataFrame(X_scaled, columns=[f"{col}_scaled" for col in top2_fields])
    return X_2d, y, correlations, list(top2_fields)


def plot_decision_boundary(estimator, X: pd.DataFrame, y: pd.Series, title: str, filename: str):
    """Melatih estimator dan memvisualisasikan decision boundary pada 300 sampel."""
    estimator.fit(X, y)
    X_sample = X.sample(300, random_state=45)
    y_sample = y.loc[X_sample.index]
    colors = y_sample.map(lambda r: "red" if r == 1 else "gold")

    x_axis = np.arange(0, 1.005, 0.01)
    y_axis = np.arange(0, 1.005, 0.01)
    xx, yy = np.meshgrid(x_axis, y_axis)
    X_grid = pd.DataFrame({X.columns[0]: xx.ravel(), X.columns[1]: yy.ravel()})
    y_grid_pred = estimator.predict(X_grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.contourf(xx, yy, y_grid_pred, cmap=plt.cm.autumn_r, alpha=0.35)
    ax.scatter(X_sample.iloc[:, 0], X_sample.iloc[:, 1], color=colors, edgecolors="k", s=25)
    ax.set_xlabel(X.columns[0])
    ax.set_ylabel(X.columns[1])
    ax.set_title(title)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Decision boundary disimpan ke: {save_path}")
    return fig


def benchmark_rbf_vs_nystroem(data: pd.DataFrame, multiplier: int = 5):
    """Membandingkan waktu latih SVC(kernel='rbf') vs Nystroem + SGDClassifier."""
    y = (data["status"] == "fraud").astype(int)
    fields = list(data.columns[:-1])
    X_full = MinMaxScaler().fit_transform(data[fields])

    results = []
    for label, X_mat, y_vec in [
        ("1x Data", X_full, y),
        (f"{multiplier}x Data", np.vstack([X_full] * multiplier), pd.concat([y] * multiplier, ignore_index=True)),
    ]:
        t0 = time.perf_counter()
        SVC(kernel="rbf").fit(X_mat, y_vec)
        t_svc = time.perf_counter() - t0

        t1 = time.perf_counter()
        X_trans = Nystroem(kernel="rbf", random_state=42).fit_transform(X_mat)
        SGDClassifier(random_state=42).fit(X_trans, y_vec)
        t_nys = time.perf_counter() - t1

        print(f"[{label} | shape={X_mat.shape}] SVC(rbf): {t_svc:.4f}s | Nystroem+SGD: {t_nys:.4f}s")
        results.append({"dataset": label, "rows": X_mat.shape[0], "svc_sec": round(t_svc, 4), "nystroem_sgd_sec": round(t_nys, 4)})
    return pd.DataFrame(results)


if __name__ == "__main__":
    df = load_fraud_data()
    X_2d, y, corr, top2 = prepare_top2_features(df)
    print("2 Fitur teratas:", top2)
    plot_decision_boundary(LinearSVC(), X_2d, y, "LinearSVC", "svm_linear.png")
    for g in [0.5, 2, 10]:
        plot_decision_boundary(SVC(kernel="rbf", gamma=g, C=1), X_2d, y, f"SVC RBF (gamma={g})", f"svm_rbf_g{g}.png")
    benchmark_rbf_vs_nystroem(df, multiplier=5)