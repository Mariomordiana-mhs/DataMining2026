import os
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import StackingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

OUTPUT_PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def load_isp_data() -> pd.DataFrame:
    """Memuat dataset pelanggan ISP dari file lokal atau simulasi."""
    local_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_isp.csv")
    if os.path.exists(local_file):
        print(f"[INFO] Memuat data dari file lokal: {local_file}")
        return pd.read_csv(local_file)

    print("[INFO] Membuat dataset simulasi pelanggan ISP (600 baris)...")
    np.random.seed(42)
    n_samples = 600

    jenis_pelanggan = np.random.choice(["Rumahan", "Bisnis_Kecil"], n_samples, p=[0.75, 0.25])
    area_tinggal = np.random.choice(["Pinggiran", "Perkotaan", "Pusat_Kota"], n_samples, p=[0.3, 0.45, 0.25])
    tipe_perangkat = np.random.choice(["Mobile", "Mixed", "PC_Gaming"], n_samples, p=[0.4, 0.4, 0.2])

    kuota_bulanan_gb = np.round(np.random.uniform(50, 1200, n_samples), 1)
    jumlah_perangkat = np.random.randint(1, 15, n_samples)
    jam_online_harian = np.round(np.random.uniform(1.5, 16.0, n_samples), 1)
    rata_rata_ping_ms = np.round(np.random.uniform(5, 80, n_samples), 1)
    skor_streaming = np.round(np.random.uniform(1, 10, n_samples), 1)

    # Aturan penentuan paket (4 kelas)
    skor_kebutuhan = (
        (kuota_bulanan_gb / 300)
        + (jumlah_perangkat / 4)
        + (jam_online_harian / 5)
        + (skor_streaming / 4)
        + np.where(jenis_pelanggan == "Bisnis_Kecil", 1.2, 0.0)
        + np.random.normal(0, 0.4, n_samples)
    )

    paket = np.where(
        (tipe_perangkat == "PC_Gaming") & (rata_rata_ping_ms < 30) & (kuota_bulanan_gb > 500),
        "Gamer",
        np.where(
            skor_kebutuhan < 4.5,
            "Basic",
            np.where(skor_kebutuhan < 7.2, "Standard", "Premium"),
        ),
    )

    return pd.DataFrame({
        "jenis_pelanggan": jenis_pelanggan,
        "area_tinggal": area_tinggal,
        "tipe_perangkat": tipe_perangkat,
        "kuota_bulanan_gb": kuota_bulanan_gb,
        "jumlah_perangkat": jumlah_perangkat,
        "jam_online_harian": jam_online_harian,
        "rata_rata_ping_ms": rata_rata_ping_ms,
        "skor_streaming": skor_streaming,
        "paket": paket,
    })


def encode_categorical_features(df: pd.DataFrame):
    """Mengubah kolom kategorikal menjadi numerik menggunakan LabelEncoder."""
    df_enc = df.copy()
    encoders = {}
    cat_cols = ["jenis_pelanggan", "area_tinggal", "tipe_perangkat"]

    for col in cat_cols:
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col])
        encoders[col] = le

    return df_enc, encoders


def get_accuracy(X_train, X_test, y_train, y_test, model) -> dict:
    """Menghitung akurasi data latih dan uji untuk memantau overfitting."""
    return {
        "test Accuracy": round(accuracy_score(y_test, model.predict(X_test)), 4),
        "train Accuracy": round(accuracy_score(y_train, model.predict(X_train)), 4),
    }


def build_stacking_model(meta_estimator=None) -> StackingClassifier:
    """Membangun StackingClassifier dengan base learners SVM, KNN, dan Decision Tree."""
    estimators = [
        ("SVM", SVC(random_state=42)),
        ("knn", KNeighborsClassifier()),
        ("dt", DecisionTreeClassifier(random_state=42)),
    ]
    if meta_estimator is None:
        meta_estimator = LogisticRegression(max_iter=1000)

    return StackingClassifier(
        estimators=estimators,
        final_estimator=meta_estimator,
    )


def plot_correlation_heatmap(df_enc: pd.DataFrame, filename: str = "correlation_heatmap.png"):
    """Membuat heatmap korelasi Pearson antar fitur."""
    temp_df = df_enc.copy()
    if not pd.api.types.is_numeric_dtype(temp_df["paket"]):
        temp_df["paket"] = LabelEncoder().fit_transform(temp_df["paket"].astype(str))

    fig = plt.figure(figsize=(10, 8))
    plt.title("Pearson Correlation of ISP Features", y=1.02, size=14)
    sns.heatmap(
        temp_df.astype(float).corr(),
        linewidths=0.1,
        vmax=1.0,
        square=True,
        cmap=plt.cm.RdBu,
        linecolor="white",
        annot=True,
        fmt=".2f",
    )
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Heatmap disimpan ke: {save_path}")
    return fig


def plot_confusion_matrix(y_test, y_pred, labels, title: str, filename: str):
    """Memvisualisasikan dan menyimpan Confusion Matrix."""
    fig, ax = plt.subplots(figsize=(7, 5))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Ground Truth")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Confusion matrix disimpan ke: {save_path}")
    return fig


if __name__ == "__main__":
    raw_df = load_isp_data()
    enc_df, _ = encode_categorical_features(raw_df)
    X = enc_df.drop(columns="paket").values
    y = enc_df["paket"]

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = build_stacking_model()
    clf.fit(X_train_s, y_train)
    print("Akurasi Stacking (Meta=LogisticRegression):", get_accuracy(X_train_s, X_test_s, y_train, y_test, clf))
    print("\nClassification Report:\n", classification_report(y_test, clf.predict(X_test_s)))