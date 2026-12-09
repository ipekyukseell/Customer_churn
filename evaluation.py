import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_proba, threshold=0.5):
    """Dengesiz sınıf problemine uygun metrikleri hesaplar.

    PR-AUC (average precision) ve ROC-AUC eşikten bağımsızdır;
    accuracy, precision, recall ve F1 verilen eşiğe göre hesaplanır.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_proba = np.asarray(y_proba).astype(float).ravel()
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def metrics_table(results):
    """{model_adı: metrik_sözlüğü} -> okunaklı tablo."""
    columns = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    return pd.DataFrame(results).T[columns].astype(float).round(4)
