import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

warnings.filterwarnings("ignore", category=DeprecationWarning)

OUTPUT_PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)


def load_coffee_data(rs: int = 123) -> pd.DataFrame:
    """Memuat dataset penilaian kualitas kopi spesialti (skala 1-10)."""
    local_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kopi_spesialti.csv")
    if os.path.exists(local_file):
        print(f"[INFO] Memuat data dari file lokal: {local_file}")
        return pd.read_csv(local_file)

    print("[INFO] Membuat dataset simulasi penilaian kopi spesialti (800 sampel)...")
    np.random.seed(rs)
    n_samples = 800
    n_local = int(n_samples * 0.65)
    n_export = n_samples - n_local

    atribut = ["aroma", "flavor", "aftertaste", "acidity", "body", "balance", "uniformity", "clean_cup"]
    local_data = np.clip(np.random.normal(loc=5.2, scale=1.4, size=(n_local, len(atribut))), 1, 10)
    export_data = np.clip(np.random.normal(loc=8.2, scale=1.0, size=(n_export, len(atribut))), 1, 10)

    X_raw = np.round(np.vstack([local_data, export_data]), 1)
    y_raw = np.array([0] * n_local + [1] * n_export)

    df = pd.DataFrame(X_raw, columns=atribut)
    df["Class"] = y_raw
    return df.sample(frac=1, random_state=rs).reset_index(drop=True)


def evaluate_metrics(yt, yp) -> dict:
    """Menghitung metrik Accuracy, Recall, Precision, dan F1-Score."""
    precision, recall, f_beta, _ = precision_recall_fscore_support(yt, yp, average="binary")
    return {
        "accuracy": round(accuracy_score(yt, yp), 4),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1score": round(f_beta, 4),
    }


def train_knn_coffee(X_train, X_test, y_train, y_test, k: int = 5):
    """Melatih KNN classifier untuk klasifikasi kelayakan ekspor kopi."""
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train.values.ravel())
    preds = model.predict(X_test)
    metrics = evaluate_metrics(y_test, preds)
    print(f"Hasil KNN (K={k}): {metrics}")
    return model, preds, metrics


def tune_coffee_k(X_train, X_test, y_train, y_test, max_k: int = 50):
    """Mencari nilai K optimal (1 s/d max_k) berdasarkan F1-Score."""
    f1_scores = []
    for k in range(1, max_k + 1):
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train.values.ravel())
        preds = knn.predict(X_test)
        f1_scores.append((k, round(f1_score(y_test, preds), 4)))

    f1_results = pd.DataFrame(f1_scores, columns=["K", "F1 Score"]).set_index("K")
    best_k = int(f1_results["F1 Score"].idxmax())

    fig, ax = plt.subplots(figsize=(10, 5))
    f1_results.plot(ax=ax, legend=False, marker="o", markersize=4)
    ax.set(xlabel="Num of Neighbors (K)", ylabel="F1 Score", title="KNN F1 Score - Kelayakan Ekspor Kopi")
    ax.set_xticks(range(1, max_k + 1, 2))
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOTS_DIR, "knn_kopi_f1_tuning.png")
    plt.savefig(save_path, dpi=150)
    print(f"[INFO] Nilai K terbaik: K={best_k} (F1 Score = {f1_results.loc[best_k, 'F1 Score']})")
    print(f"[INFO] Plot disimpan ke: {save_path}")
    return f1_results, best_k


if __name__ == "__main__":
    df = load_coffee_data()
    X, y = df.iloc[:, :-1], df.iloc[:, -1:]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=123)
    train_knn_coffee(X_train, X_test, y_train, y_test, k=2)
    train_knn_coffee(X_train, X_test, y_train, y_test, k=5)
    tune_coffee_k(X_train, X_test, y_train, y_test, max_k=50)