"""Entrena el Random Forest y guarda el pipeline completo (preprocesamiento + modelo).

Uso:  python -m src.train
Si tu grupo ya tiene un modelo entrenado, reemplaza `cargar_datos_entrenamiento` por la
lectura de su dataset o guarda su pipeline en models/modelo_ticket.joblib con el mismo esquema.
"""
from datetime import date, datetime, timedelta
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import CAT_FEATURES, FEATURES, METADATA_PATH, MODEL_PATH, NUM_FEATURES, TARGET, TZ
from .datos import extraer_clientes, ticket_real
from .monitoreo import metricas, perfil_referencia
from .validacion import validar

VERSION = "rf-v1.0.0"


def cargar_datos_entrenamiento() -> pd.DataFrame:
    """Histórico de compras previo a producción (12 días × 4,000 clientes)."""
    partes = []
    for k in range(12):
        f = date(2026, 6, 1) + timedelta(days=k)
        df = extraer_clientes(f, n=4000, dia_relativo=0)
        df[TARGET] = ticket_real(df, f, dia_relativo=0)
        limpio, _, _ = validar(df)          # mismas reglas de calidad que en producción
        partes.append(limpio)
    return pd.concat(partes, ignore_index=True)


def construir_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", "passthrough", NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ])
    rf = RandomForestRegressor(n_estimators=120, max_depth=10, min_samples_leaf=20,
                               random_state=42, n_jobs=-1)
    return Pipeline([("preprocesamiento", pre), ("modelo", rf)])


def main():
    df = cargar_datos_entrenamiento()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    pipe = construir_pipeline().fit(X_tr, y_tr)
    m = metricas(y_te, pipe.predict(X_te))
    print("Métricas en test:", m)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH, compress=3)
    metadata = {
        "version": VERSION,
        "algoritmo": "RandomForestRegressor",
        "fecha_entrenamiento": datetime.now(TZ).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "target": TARGET,
        "n_entrenamiento": len(X_tr),
        "metricas_test": m,
        "referencia": perfil_referencia(X_tr),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"Modelo guardado en {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
