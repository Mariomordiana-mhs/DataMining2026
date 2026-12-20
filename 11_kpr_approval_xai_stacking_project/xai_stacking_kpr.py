import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import StackingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import accuracy_score, roc_auc_score

warnings.filterwarnings("ignore")

OUTPUT_PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def load_kpr_data() -> pd.DataFrame:
    """Memuat dataset pengajuan KPR dari file lokal atau simulasi."""
    local_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kpr_data.csv")
    if os.path.exists(local_file):
        print(f"[INFO] Memuat data dari file lokal: {local_file}")
        return pd.read_csv(local_file)

    print("[INFO] Membuat dataset simulasi pengajuan KPR (1200 baris)...")
    np.random.seed(42)
    n_samples = 1200

    penghasilan_juta = np.round(np.random.uniform(5.0, 40.0, n_samples), 1)
    cicilan_lain_juta = np.round(np.random.uniform(0.0, 12.0, n_samples), 1)
    dp_persen = np.round(np.random.uniform(10.0, 45.0, n_samples), 1)
    tenor_tahun = np.random.choice([10, 15, 20, 25], n_samples)
    skor_kredit = np.random.randint(450, 850, n_samples)
    masa_kerja_tahun = np.round(np.random.uniform(0.5, 20.0, n_samples), 1)
    jumlah_tanggungan = np.random.randint(0, 5, n_samples)
    rasio_cicilan = np.round(np.clip(cicilan_lain_juta / penghasilan_juta, 0.0, 0.9), 2)

    skor_layak = (
        (skor_kredit >= 650).astype(int) * 2.0
        + (dp_persen >= 20).astype(int) * 1.2
        + (penghasilan_juta >= 15).astype(int) * 1.0
        + (masa_kerja_tahun >= 3).astype(int) * 0.8
        - (rasio_cicilan > 0.35).astype(int) * 2.0
        - (jumlah_tanggungan >= 3).astype(int) * 0.7
        + np.random.normal(0, 0.7, n_samples)
    )
    prob_approve = 1 / (1 + np.exp(-(skor_layak - 1.5)))
    approved = (np.random.rand(n_samples) < prob_approve).astype(int)

    return pd.DataFrame({
        "penghasilan_juta": penghasilan_juta,
        "cicilan_lain_juta": cicilan_lain_juta,
        "dp_persen": dp_persen,
        "tenor_tahun": tenor_tahun,
        "skor_kredit": skor_kredit,
        "masa_kerja_tahun": masa_kerja_tahun,
        "jumlah_tanggungan": jumlah_tanggungan,
        "rasio_cicilan": rasio_cicilan,
        "approved": approved,
    })


def build_blackbox_stacking() -> StackingClassifier:
    """Membangun model black-box StackingClassifier (SVM + KNN + DT -> LogisticRegression)."""
    estimators = [
        ("SVM", SVC(probability=True, random_state=42)),
        ("knn", KNeighborsClassifier(n_neighbors=7)),
        ("dt", DecisionTreeClassifier(max_depth=6, random_state=42)),
    ]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000, random_state=42),
    )


def visualize_permutation_importance(model, X_train, y_train, n_repeats=10, filename="perm_importance.png"):
    """Menghitung dan menampilkan boxplot Permutation Feature Importance."""
    perm = permutation_importance(
        estimator=model,
        X=X_train,
        y=y_train,
        n_repeats=n_repeats,
        random_state=123,
        n_jobs=-1,
    )
    sorted_idx = perm.importances_mean.argsort()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot(perm.importances[sorted_idx].T, vert=False)
    ax.set_yticklabels(X_train.columns[sorted_idx])
    ax.set_title(f"Permutation Feature Importances (n_repeats={n_repeats})")
    ax.set_xlabel("Penurunan Skor Akurasi saat Fitur Diacak")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Plot permutation importance disimpan ke: {save_path}")
    return perm, fig


def plot_pdp(model, X_train, features, filename="pdp_plot.png"):
    """Membuat Partial Dependence Plot (PDP) untuk fitur-fitur terpenting."""
    X_float = X_train.astype(float)
    fig, ax = plt.subplots(figsize=(12, 4))
    PartialDependenceDisplay.from_estimator(
        estimator=model,
        X=X_float,
        features=features,
        random_state=123,
        ax=ax,
    )
    plt.suptitle("Partial Dependence Plot (PDP) - Efek Fitur terhadap Persetujuan KPR", y=1.03)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[INFO] PDP disimpan ke: {save_path}")
    return fig

def get_feature_coefs(regression_model, feature_names) -> dict:
    """Mengambil dan mengurutkan koefisien LogisticRegression surrogate."""
    coef_dict = {}
    for coef, feat in zip(regression_model.coef_[0, :], feature_names):
        if abs(coef) >= 0.01:
            coef_dict[feat] = round(float(coef), 4)
    return dict(sorted(coef_dict.items(), key=lambda item: item[1]))


def visualize_coefs(coef_dict: dict, filename="surrogate_lr_coefs.png"):
    """Menampilkan bar chart koefisien model surrogate LogisticRegression."""
    features = list(coef_dict.keys())
    values = list(coef_dict.values())
    colors = ["crimson" if v <= 0 else "seagreen" for v in values]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(features, values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Koefisien (Merah = Menurunkan Peluang, Hijau = Meningkatkan Peluang)")
    ax.set_title("Global Surrogate Model: Koefisien Logistic Regression (L1)")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Plot koefisien surrogate disimpan ke: {save_path}")
    return fig


def explain_with_lime(model, X_test: pd.DataFrame, instance_idx: int = 0, filename="lime_explanation.png"):
    """Menjelaskan prediksi 1 nasabah menggunakan LIME (dengan fallback aman jika paket belum ada)."""
    try:
        import lime.lime_tabular
    except ImportError:
        print("[PERINGATAN] Paket 'lime' belum terpasang di Python Anda.")
        print("Jalankan di terminal: pip install lime")
        print("\nBerikut profil nasabah yang dipilih:")
        print(X_test.iloc[[instance_idx]].T)
        prob = model.predict_proba(X_test.iloc[[instance_idx]])[0]
        print(f"\nProbabilitas Ditolak: {prob[0]:.2%} | Disetujui: {prob[1]:.2%}")
        return None

    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_test.values,
        mode="classification",
        class_names=["Ditolak (0)", "Disetujui (1)"],
        feature_names=list(X_test.columns),
        random_state=123,
    )
    instance_vals = X_test.iloc[instance_idx].values
    exp = explainer.explain_instance(
        instance_vals,
        model.predict_proba,
        num_features=len(X_test.columns),
    )
    fig = exp.as_pyplot_figure()
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[INFO] Plot LIME disimpan ke: {save_path}")
    return exp