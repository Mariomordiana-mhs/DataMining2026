import os
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")

OUTPUT_PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def load_hotel_data() -> pd.DataFrame:
    """Memuat dataset reservasi hotel dari file lokal atau simulasi."""
    local_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hotel_bookings.csv")
    if os.path.exists(local_file):
        print(f"[INFO] Memuat data dari file lokal: {local_file}")
        return pd.read_csv(local_file)

    print("[INFO] Membuat dataset simulasi reservasi hotel (2500 baris, ~18% batal)...")
    np.random.seed(42)
    n_samples = 2500

    lead_time_hari = np.random.randint(1, 180, n_samples)
    lama_inap_malam = np.random.randint(1, 10, n_samples)
    jumlah_tamu = np.random.randint(1, 6, n_samples)
    harga_per_malam = np.round(np.random.uniform(350, 2200, n_samples), 0)  # ribu rupiah
    deposit_dibayar = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    permintaan_khusus = np.random.randint(0, 4, n_samples)
    riwayat_batal = np.random.choice([0, 1, 2], n_samples, p=[0.8, 0.15, 0.05])
    segmen_pasar = np.random.choice(["Online_TA", "Direct", "Corporate"], n_samples, p=[0.6, 0.25, 0.15])

    skor_batal = (
        (lead_time_hari > 90).astype(int) * 1.4
        + (deposit_dibayar == 0).astype(int) * 1.3
        + (riwayat_batal >= 1).astype(int) * 2.0
        + (segmen_pasar == "Online_TA").astype(int) * 0.7
        - (permintaan_khusus >= 2).astype(int) * 1.2
        + (harga_per_malam > 1500).astype(int) * 0.5
        + np.random.normal(0, 0.9, n_samples)
    )
    prob_batal = 1 / (1 + np.exp(-(skor_batal - 3.2)))
    canceled = (np.random.rand(n_samples) < prob_batal).astype(int)

    return pd.DataFrame({
        "lead_time_hari": lead_time_hari,
        "lama_inap_malam": lama_inap_malam,
        "jumlah_tamu": jumlah_tamu,
        "harga_per_malam": harga_per_malam,
        "deposit_dibayar": deposit_dibayar,
        "permintaan_khusus": permintaan_khusus,
        "riwayat_batal": riwayat_batal,
        "segmen_pasar": segmen_pasar,
        "canceled": canceled,
    })


def encode_features(df: pd.DataFrame):
    """Mengubah kolom non-numerik menjadi numerik dengan LabelEncoder."""
    df_enc = df.copy()
    encoders = {}
    for col in df_enc.columns:
        if col != "canceled" and not pd.api.types.is_numeric_dtype(df_enc[col]):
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


def compute_oob_errors(X_train, y_train, tree_counts=None) -> pd.DataFrame:
    """Menghitung Out-of-Bag (OOB) error untuk RandomForest dan ExtraTrees."""
    if tree_counts is None:
        tree_counts = [15, 25, 40, 60, 100, 150, 200]

    rf = RandomForestClassifier(oob_score=True, random_state=42, warm_start=True, n_jobs=-1)
    et = ExtraTreesClassifier(oob_score=True, random_state=42, warm_start=True, bootstrap=True, n_jobs=-1)

    rf_oob, et_oob = [], []
    for n in tree_counts:
        rf.set_params(n_estimators=n).fit(X_train, y_train)
        et.set_params(n_estimators=n).fit(X_train, y_train)
        rf_oob.append(1 - rf.oob_score_)
        et_oob.append(1 - et.oob_score_)

    return pd.DataFrame({"RandomForest": rf_oob, "ExtraTrees": et_oob}, index=tree_counts)


def evaluate_imbalanced_metrics(y_test, y_pred, y_prob) -> pd.DataFrame:
    """Mengembalikan tabel metrik lengkap untuk data tidak seimbang."""
    return pd.DataFrame(
        {
            "accuracy": [round(accuracy_score(y_test, y_pred), 4)],
            "precision": [round(precision_score(y_test, y_pred), 4)],
            "recall": [round(recall_score(y_test, y_pred), 4)],
            "f1": [round(f1_score(y_test, y_pred), 4)],
            "roc_auc": [round(roc_auc_score(y_test, y_prob), 4)],
        },
        index=["score"],
    )


def plot_roc_and_pr_curves(y_test, y_prob, filename: str = "roc_pr_curves.png"):
    """Membuat grafik ROC-AUC dan Precision-Recall berdampingan."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    axes[0].plot(fpr, tpr, linewidth=2.5, label=f"ROC (AUC = {auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
    axes[0].legend(loc="lower right")

    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    axes[1].plot(rec, prec, linewidth=2.5, color="darkorange")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Kurva ROC & PR disimpan ke: {save_path}")
    return fig


def plot_normalized_cm(y_test, y_pred, classes, title: str, filename: str):
    """Menampilkan dan menyimpan Confusion Matrix ternormalisasi."""
    cm = confusion_matrix(y_test, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", values_format=".2f")
    ax.set_title(title)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Confusion matrix disimpan ke: {save_path}")
    return fig


def plot_feature_importance(model, feature_names, filename: str = "hotel_feature_importance.png"):
    """Menampilkan dan menyimpan grafik Feature Importance."""
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot(kind="barh", color="teal", ax=ax)
    ax.set_title("Feature Importance - Prediksi Pembatalan Hotel")
    ax.set_xlabel("Relative Importance")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Feature importance disimpan ke: {save_path}")
    return fig


if __name__ == "__main__":
    from sklearn.model_selection import StratifiedShuffleSplit

    raw_df = load_hotel_data()
    enc_df, _ = encode_features(raw_df)
    feat_cols = [c for c in enc_df.columns if c != "canceled"]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx, te_idx = next(sss.split(enc_df[feat_cols], enc_df["canceled"]))

    X_tr, y_tr = enc_df.loc[tr_idx, feat_cols], enc_df.loc[tr_idx, "canceled"]
    X_te, y_te = enc_df.loc[te_idx, feat_cols], enc_df.loc[te_idx, "canceled"]

    rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42).fit(X_tr, y_tr)
    print("RF Accuracy:", get_accuracy(X_tr, X_te, y_tr, y_te, rf))