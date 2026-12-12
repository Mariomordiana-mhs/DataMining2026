import os
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelBinarizer, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

warnings.filterwarnings("ignore")

OUTPUT_PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def load_credit_data() -> pd.DataFrame:
    """Memuat dataset pengajuan kredit fintech dari file lokal atau simulasi."""
    local_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kredit_fintech.csv")
    if os.path.exists(local_file):
        print(f"[INFO] Memuat data dari file lokal: {local_file}")
        return pd.read_csv(local_file)

    print("[INFO] Membuat dataset simulasi pengajuan kredit fintech (1200 baris)...")
    np.random.seed(42)
    n_samples = 1200

    penghasilan_juta = np.round(np.random.uniform(3.0, 35.0, n_samples), 2)
    jumlah_pinjaman_juta = np.round(np.random.uniform(2.0, 50.0, n_samples), 2)
    rasio_utang = np.round(
        np.clip(jumlah_pinjaman_juta / (penghasilan_juta * 3) + np.random.normal(0, 0.1, n_samples), 0.05, 0.95),
        2,
    )
    lama_bekerja_bulan = np.random.randint(3, 120, n_samples)

    punya_kartu_kredit = np.random.choice(["Ya", "Tidak"], n_samples, p=[0.55, 0.45])
    status_menikah = np.random.choice(["Ya", "Tidak"], n_samples, p=[0.6, 0.4])
    tingkat_pendidikan = np.random.choice(["SMA", "D3", "S1", "S2"], n_samples, p=[0.25, 0.2, 0.45, 0.1])
    skor_riwayat = np.random.choice(["Buruk", "Cukup", "Baik"], n_samples, p=[0.2, 0.45, 0.35])
    tujuan_pinjaman = np.random.choice(["Modal Usaha", "Pendidikan", "Renovasi", "Konsumtif"], n_samples)
    jenis_pekerjaan = np.random.choice(["Karyawan", "Wirausaha", "Freelance"], n_samples)

    risiko_score = (
        (rasio_utang > 0.55).astype(int) * 2
        + (skor_riwayat == "Buruk").astype(int) * 2
        + (lama_bekerja_bulan < 18).astype(int)
        + (tujuan_pinjaman == "Konsumtif").astype(int)
        - (penghasilan_juta > 18).astype(int)
    )
    prob_default = 1 / (1 + np.exp(-(risiko_score - 1.5)))
    gagal_bayar = (np.random.rand(n_samples) < prob_default).astype(int)

    return pd.DataFrame({
        "punya_kartu_kredit": punya_kartu_kredit,
        "status_menikah": status_menikah,
        "tingkat_pendidikan": tingkat_pendidikan,
        "skor_riwayat": skor_riwayat,
        "tujuan_pinjaman": tujuan_pinjaman,
        "jenis_pekerjaan": jenis_pekerjaan,
        "lama_bekerja_bulan": lama_bekerja_bulan,
        "penghasilan_juta": penghasilan_juta,
        "jumlah_pinjaman_juta": jumlah_pinjaman_juta,
        "rasio_utang": rasio_utang,
        "gagal_bayar": gagal_bayar,
    })


def preprocess_credit_data(df: pd.DataFrame):
    """Memisahkan tipe fitur, melakukan binning, encoding, dan MinMaxScaler."""
    df_proc = df.copy()
    df_uniques = pd.DataFrame(
        [[col, df_proc[col].nunique()] for col in df_proc.columns],
        columns=["Variable", "Unique Values"],
    ).set_index("Variable")

    binary_variables = list(df_uniques[df_uniques["Unique Values"] == 2].index)
    categorical_variables = list(
        df_uniques[(df_uniques["Unique Values"] > 2) & (df_uniques["Unique Values"] <= 6)].index
    )
    ordinal_variables = ["tingkat_pendidikan", "skor_riwayat", "lama_bekerja_bulan"]
    numeric_variables = list(
        set(df_proc.columns) - set(ordinal_variables) - set(categorical_variables) - set(binary_variables)
    )

    df_proc["lama_bekerja_bulan"] = pd.cut(df_proc["lama_bekerja_bulan"], bins=5)

    lb, le = LabelBinarizer(), LabelEncoder()
    for col in ordinal_variables:
        df_proc[col] = le.fit_transform(df_proc[col])

    for col in binary_variables:
        df_proc[col] = lb.fit_transform(df_proc[col])

    categorical_variables = list(set(categorical_variables) - set(ordinal_variables))
    df_proc = pd.get_dummies(df_proc, columns=categorical_variables, drop_first=True)

    mm = MinMaxScaler()
    cols_to_scale = ordinal_variables + numeric_variables
    df_proc[cols_to_scale] = mm.fit_transform(df_proc[cols_to_scale])

    summary = {
        "binary": binary_variables,
        "ordinal": ordinal_variables,
        "categorical": categorical_variables,
        "numeric": numeric_variables,
    }
    return df_proc, summary


def train_and_evaluate_knn(X_train, X_test, y_train, y_test, k: int = 5, weights: str = "uniform"):
    """Melatih model KNN dan mengembalikan metrik evaluasi."""
    knn = KNeighborsClassifier(n_neighbors=k, weights=weights)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    acc = round(accuracy_score(y_test, y_pred), 4)
    f1 = round(f1_score(y_test, y_pred), 4)
    print(f"=== KNN (K={k}, weights='{weights}') ===")
    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {acc} | F1 Score: {f1}\n")
    return knn, y_pred, {"accuracy": acc, "f1_score": f1}


def plot_confusion_matrix(y_test, y_pred, title="Confusion Matrix KNN", filename="confusion_matrix.png"):
    """Menyimpan dan menampilkan heatmap confusion matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Ground Truth")
    ax.set_ylabel("Prediction")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Plot disimpan ke: {save_path}")
    return fig


def tune_knn_k(X_train, X_test, y_train, y_test, max_k: int = 40):
    """Mencari nilai K optimal berdasarkan F1-Score dan Error Rate."""
    f1_scores, error_rates = [], []
    for k in range(1, max_k):
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance")
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        f1_scores.append((k, round(f1_score(y_test, y_pred), 4)))
        error_rates.append((k, round(1 - accuracy_score(y_test, y_pred), 4)))

    f1_df = pd.DataFrame(f1_scores, columns=["K", "F1 Score"]).set_index("K")
    err_df = pd.DataFrame(error_rates, columns=["K", "Error Rate"]).set_index("K")
    best_k = int(f1_df["F1 Score"].idxmax())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    f1_df.plot(ax=axes[0], linewidth=2, legend=False, title="KNN F1 Score")
    axes[0].set_ylabel("F1 Score")
    err_df.plot(ax=axes[1], linewidth=2, color="crimson", legend=False, title="KNN Elbow Curve (Error Rate)")
    axes[1].set_ylabel("Error Rate")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, "knn_tuning_f1_error.png")
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Nilai K optimal: {best_k} (F1={f1_df.loc[best_k, 'F1 Score']})")
    print(f"[INFO] Plot tuning disimpan ke: {save_path}")
    return f1_df, err_df, best_k


if __name__ == "__main__":
    raw_df = load_credit_data()
    proc_df, _ = preprocess_credit_data(raw_df)
    y = proc_df["gagal_bayar"]
    X = proc_df.drop(columns="gagal_bayar")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
    train_and_evaluate_knn(X_train, X_test, y_train, y_test, k=3, weights="uniform")
    _, y_pred5, _ = train_and_evaluate_knn(X_train, X_test, y_train, y_test, k=5, weights="distance")
    plot_confusion_matrix(y_test, y_pred5)
    tune_knn_k(X_train, X_test, y_train, y_test, max_k=40)