import os
import warnings
import random
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.utils import resample
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier

warnings.filterwarnings("ignore")

OUTPUT_PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def load_attrition_data() -> pd.DataFrame:
    """Memuat dataset employee attrition dari file lokal atau simulasi."""
    local_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "employee_attrition.csv")
    if os.path.exists(local_file):
        print(f"[INFO] Memuat data dari file lokal: {local_file}")
        return pd.read_csv(local_file)

    print("[INFO] Membuat dataset simulasi karyawan perusahaan (1000 baris)...")
    np.random.seed(42)
    n_samples = 1000

    usia = np.random.randint(22, 58, n_samples)
    masa_kerja_thn = np.clip(np.random.randint(0, 20, n_samples), 0, usia - 20)
    gaji_juta = np.round(np.clip(5 + 0.8 * masa_kerja_thn + np.random.normal(0, 2.5, n_samples), 4.0, 35.0), 1)
    jam_lembur_bln = np.random.randint(0, 45, n_samples)
    jarak_kantor_km = np.round(np.random.uniform(1.0, 40.0, n_samples), 1)
    skor_kepuasan = np.random.randint(1, 5, n_samples)  # 1 = sangat rendah, 4 = sangat tinggi
    promosi_terakhir_thn = np.random.randint(0, 8, n_samples)
    departemen = np.random.choice(["Engineering", "Sales", "Operations", "HR"], n_samples, p=[0.4, 0.25, 0.25, 0.1])

    skor_resign = (
        (jam_lembur_bln > 25).astype(int) * 1.8
        + (skor_kepuasan <= 2).astype(int) * 1.8
        + (jarak_kantor_km > 25).astype(int) * 1.0
        + (promosi_terakhir_thn >= 4).astype(int) * 1.0
        - (gaji_juta > 16).astype(int) * 1.2
        - (masa_kerja_thn >= 8).astype(int) * 0.8
        + np.random.normal(0, 0.8, n_samples)
    )
    prob_resign = 1 / (1 + np.exp(-(skor_resign - 1.2)))
    resign = (np.random.rand(n_samples) < prob_resign).astype(int)

    return pd.DataFrame({
        "usia": usia,
        "masa_kerja_thn": masa_kerja_thn,
        "gaji_juta": gaji_juta,
        "jam_lembur_bln": jam_lembur_bln,
        "jarak_kantor_km": jarak_kantor_km,
        "skor_kepuasan": skor_kepuasan,
        "promosi_terakhir_thn": promosi_terakhir_thn,
        "departemen": departemen,
        "resign": resign,
    })


def encode_features(df: pd.DataFrame):
    """Mengubah kolom non-numerik menjadi numerik menggunakan LabelEncoder."""
    df_enc = df.copy()
    encoders = {}
    for col in df_enc.columns:
        if col != "resign" and not pd.api.types.is_numeric_dtype(df_enc[col]):
            le = LabelEncoder()
            df_enc[col] = le.fit_transform(df_enc[col].astype(str))
            encoders[col] = le
    return df_enc, encoders


def get_accuracy(X_train, X_test, y_train, y_test, model) -> dict:
    """Menghitung akurasi data latih dan uji."""
    return {
        "test Accuracy": round(accuracy_score(y_test, model.predict(X_test)), 4),
        "train Accuracy": round(accuracy_score(y_train, model.predict(X_train)), 4),
    }


def get_predictor_correlation(X_test, y_test, ensemble_model, title: str, filename: str):
    """Menghitung rata-rata korelasi antar pohon/estimator dalam ensemble."""
    n_estimators = len(ensemble_model.estimators_)
    X_arr = np.asarray(X_test)

    preds = {}
    for i, est in enumerate(ensemble_model.estimators_, start=1):
        preds[f"T{i}"] = est.predict(X_arr)

    corr = pd.DataFrame(preds).corr()
    avg_corr = float(corr.to_numpy().mean() - (1.0 / n_estimators))
    print(f"[{title}] Rata-rata korelasi antar estimator: {avg_corr:.4f}")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title(f"{title}\n(Avg Corr: {avg_corr:.4f})")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Plot korelasi disimpan ke: {save_path}")
    return corr, avg_corr


def demo_bootstrap_and_random_features(X: pd.DataFrame, m: int = 3, n_samples_demo: int = 3):
    """Mendemonstrasikan bootstrap sampling dan pemilihan acak m fitur."""
    feature_index = list(range(X.shape[1]))
    random.seed(42)
    for n in range(1, n_samples_demo + 1):
        chosen_idx = random.sample(feature_index, m)
        print(f"\n--- Bootstrap Sample {n} (fitur acak: {list(X.columns[chosen_idx])}) ---")
        print(resample(X.iloc[:5], random_state=n).iloc[:, chosen_idx])


def plot_feature_importance(model, feature_names, filename: str = "feature_importance.png"):
    """Menampilkan dan menyimpan grafik tingkat kepentingan fitur."""
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot(kind="barh", color="steelblue", ax=ax)
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Feature importance disimpan ke: {save_path}")
    return fig


def plot_confusion_matrix(y_test, y_pred, title: str, filename: str):
    """Menampilkan dan menyimpan Confusion Matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Bertahan (0)", "Resign (1)"],
        yticklabels=["Bertahan (0)", "Resign (1)"],
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Ground Truth")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Confusion matrix disimpan ke: {save_path}")
    return fig


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split

    raw_df = load_attrition_data()
    enc_df, _ = encode_features(raw_df)
    X = enc_df.drop(columns="resign")
    y = enc_df["resign"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    bag = BaggingClassifier(
        estimator=DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=2),
        n_estimators=20,
        random_state=0,
        bootstrap=True,
    ).fit(X_train, y_train)
    rf = RandomForestClassifier(n_estimators=20, max_features="sqrt", random_state=0).fit(X_train, y_train)

    print("Bagging:", get_accuracy(X_train, X_test, y_train, y_test, bag))
    print("Random Forest:", get_accuracy(X_train, X_test, y_train, y_test, rf))