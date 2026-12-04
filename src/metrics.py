"""Métricas de risco de crédito."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def ks(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def summary(y, p) -> dict:
    """p = PD (probabilidade de mau)."""
    auc = roc_auc_score(y, p)
    return {k: float(v) for k, v in {
        "auc": auc, "gini": 2 * auc - 1, "ks": ks(y, p), "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p), "pd_media": np.mean(p), "taxa_mau": np.mean(y)}.items()}


def psi(esperado, atual, bins: int = 10) -> float:
    """Population Stability Index com faixas pelos decis da base de referência (esperado)."""
    esperado, atual = np.asarray(esperado, float), np.asarray(atual, float)
    esperado, atual = esperado[~np.isnan(esperado)], atual[~np.isnan(atual)]
    cortes = np.unique(np.quantile(esperado, np.linspace(0, 1, bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(cortes, esperado, side="right"), minlength=len(cortes) + 1) / len(esperado)
    a = np.bincount(np.searchsorted(cortes, atual, side="right"), minlength=len(cortes) + 1) / len(atual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
