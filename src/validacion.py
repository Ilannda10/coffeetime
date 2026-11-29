"""Validación de datos de entrada antes de predecir."""
import pandas as pd

from .config import CANALES, FEATURES, RANGOS


def validar(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Devuelve (registros válidos, registros rechazados con motivo, reporte)."""
    faltantes = [c for c in FEATURES + ["id_cliente"] if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias: {faltantes}")

    motivo = pd.Series("", index=df.index)
    nulos = df[FEATURES].isna().any(axis=1)
    motivo[nulos] += "nulos;"
    for col, (lo, hi) in RANGOS.items():
        fuera = ~pd.to_numeric(df[col], errors="coerce").between(lo, hi)
        motivo[fuera & ~nulos] += f"{col}_fuera_de_rango;"
    cat_nueva = ~df["canal_compra"].isin(CANALES)
    motivo[cat_nueva] += "canal_desconocido;"
    duplicado = df["id_cliente"].duplicated()
    motivo[duplicado] += "duplicado;"

    malos = motivo != ""
    rechazados = df.loc[malos, ["id_cliente"]].assign(motivo=motivo[malos])
    validos = df.loc[~malos].copy()
    validos["usa_programa_fidelidad"] = validos["usa_programa_fidelidad"].astype(bool)
    reporte = {
        "registros_entrada": len(df),
        "registros_validos": len(validos),
        "registros_rechazados": int(malos.sum()),
        "pct_rechazados": round(100 * malos.mean(), 2) if len(df) else 0.0,
        "categorias_nuevas": sorted(set(df.loc[cat_nueva, "canal_compra"].astype(str))),
    }
    return validos, rechazados, reporte
