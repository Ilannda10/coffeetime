"""Métricas de desempeño y detección de drift."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import CAT_FEATURES, NUM_FEATURES


def metricas(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 3),
        "sesgo": round(float(np.mean(y_pred - y_true)), 3),  # >0 sobreestima, <0 subestima
    }


def perfil_referencia(df: pd.DataFrame) -> dict:
    """Distribución de cada variable en el entrenamiento (sin guardar registros individuales)."""
    ref = {}
    for col in NUM_FEATURES:
        cortes = np.unique(np.quantile(df[col], np.linspace(0, 1, 11)))
        cortes[0], cortes[-1] = -np.inf, np.inf
        props = np.histogram(df[col], bins=cortes)[0] / len(df)
        ref[col] = {"tipo": "num", "cortes": [float(c) if np.isfinite(c) else None for c in cortes],
                    "proporciones": props.tolist()}
    for col in CAT_FEATURES:
        props = df[col].astype(str).value_counts(normalize=True)
        ref[col] = {"tipo": "cat", "proporciones": props.to_dict()}
    return ref


def _psi(esperado, actual, eps=1e-4) -> float:
    e = np.clip(np.asarray(esperado, float), eps, None)
    a = np.clip(np.asarray(actual, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_por_variable(df: pd.DataFrame, referencia: dict) -> dict:
    """Population Stability Index de cada variable vs. entrenamiento (>0.2 = cambio importante)."""
    res = {}
    for col, ref in referencia.items():
        if ref["tipo"] == "num":
            cortes = np.array([-np.inf if c is None and i == 0 else np.inf if c is None else c
                               for i, c in enumerate(ref["cortes"])], dtype=float)
            actual = np.histogram(df[col], bins=cortes)[0] / len(df)
            res[col] = round(_psi(ref["proporciones"], actual), 4)
        else:
            cats = sorted(set(ref["proporciones"]) | set(df[col].astype(str)))
            act = df[col].astype(str).value_counts(normalize=True)
            res[col] = round(_psi([ref["proporciones"].get(c, 0) for c in cats],
                                  [act.get(c, 0) for c in cats]), 4)
    return res
