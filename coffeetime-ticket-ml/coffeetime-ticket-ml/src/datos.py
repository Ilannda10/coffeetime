"""Fuente de datos (simulada) y anonimización.

En producción, `extraer_clientes` se reemplaza por una consulta al data warehouse
(POS + CRM + programa de fidelidad). Aquí los datos son sintéticos pero deterministas:
la misma fecha siempre genera los mismos clientes, lo que permite "recuperar" al día
siguiente las ventas reales y medir el error del modelo.
"""
from datetime import date
import hashlib

import numpy as np
import pandas as pd

from .config import CANALES, PII_COLUMNS, SALT, VOLUMEN_ESPERADO

FECHA_INICIO_PROD = date(2026, 10, 1)  # referencia para simular cambios graduales del negocio


def _rng(fecha: date, extra: int = 0) -> np.random.Generator:
    return np.random.default_rng(int(fecha.strftime("%Y%m%d")) + extra)


def _dia(fecha: date, dia_relativo: int | None) -> int:
    t = (fecha - FECHA_INICIO_PROD).days if dia_relativo is None else dia_relativo
    return max(t, 0)


def extraer_clientes(fecha: date, n: int = VOLUMEN_ESPERADO, dia_relativo: int | None = None) -> pd.DataFrame:
    """Clientes a puntuar en `fecha`, tal como llegan de la fuente (incluye datos personales)."""
    rng = _rng(fecha)
    t = _dia(fecha, dia_relativo)

    # Cambio gradual en el negocio: una campaña hace crecer el canal app y hay leve inflación
    p_app = min(0.30 + 0.004 * t, 0.50)
    p_delivery = 0.20
    probs = [1 - p_app - p_delivery, p_app, p_delivery]

    ids = rng.choice(60_000, size=n, replace=False)
    df = pd.DataFrame({
        "id_cliente": [f"CLI-{i:06d}" for i in ids],
        "nombre": [f"Cliente {i}" for i in ids],
        "dni": [f"{40000000 + i:08d}" for i in ids],
        "telefono": [f"9{(i * 7919) % 100000000:08d}" for i in ids],
        "edad": rng.integers(18, 71, n),
        "visitas_ultimos_90_dias": rng.poisson(9, n),
        "gasto_promedio_historico": np.round(rng.lognormal(2.9, 0.55, n) * (1 + 0.0015 * t), 2),
        "canal_compra": rng.choice(CANALES, size=n, p=probs),
        "usa_programa_fidelidad": rng.random(n) < 0.45,
        "descuentos_utilizados": rng.poisson(2, n),
    })
    # Errores típicos de la fuente (~0.3 %): edades vacías o imposibles y gastos negativos
    if n >= 1000:
        df["edad"] = df["edad"].astype(float)
        df.loc[rng.choice(n, n // 500, replace=False), "edad"] = np.nan
        df.loc[rng.choice(n, n // 2000, replace=False), "edad"] = 0
        df.loc[rng.choice(n, n // 2000, replace=False), "gasto_promedio_historico"] = -1.0
    return df


def ticket_real(df: pd.DataFrame, fecha: date, dia_relativo: int | None = None) -> np.ndarray:
    """Monto realmente gastado por cada cliente (se conoce al cierre del día)."""
    rng = _rng(fecha, extra=7)
    t = _dia(fecha, dia_relativo)
    canal = df["canal_compra"].to_numpy()
    y = (
        2.0
        + 0.85 * df["gasto_promedio_historico"].to_numpy()
        + np.where(canal == "delivery", 4.0, 0.0)
        + np.where(canal == "app", 1.5 + 0.03 * t, 0.0)   # efecto de la campaña que el modelo no vio
        + 2.0 * df["usa_programa_fidelidad"].to_numpy()
        - 0.6 * df["descuentos_utilizados"].to_numpy()
        + 0.10 * df["visitas_ultimos_90_dias"].to_numpy()
        + np.where(df["edad"].between(25, 40), 1.5, 0.0)
        + rng.normal(0, 5.6, len(df))
    )
    return np.round(np.clip(y, 3.0, None), 2)


def seudonimizar(id_cliente: pd.Series) -> pd.Series:
    """Hash irreversible del ID (SHA-256 con sal): permite unir predicción y venta sin exponer al cliente."""
    return id_cliente.map(lambda x: hashlib.sha256(f"{SALT}{x}".encode()).hexdigest()[:16])


def anonimizar(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina datos personales innecesarios y reemplaza el ID por un seudónimo."""
    out = df.drop(columns=[c for c in PII_COLUMNS if c in df.columns]).copy()
    out["id_cliente"] = seudonimizar(out["id_cliente"])
    return out
