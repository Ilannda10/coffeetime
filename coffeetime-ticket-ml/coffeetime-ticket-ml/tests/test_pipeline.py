"""Pruebas mínimas que corren antes de cada ejecución del batch (CI)."""
from datetime import date

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src.datos import anonimizar, extraer_clientes
from src.monitoreo import psi_por_variable
from src.validacion import validar

FECHA = date(2026, 11, 1)


def test_anonimizacion_elimina_datos_personales():
    df = anonimizar(extraer_clientes(FECHA, n=200))
    assert not set(C.PII_COLUMNS) & set(df.columns)
    assert df["id_cliente"].str.fullmatch(r"[0-9a-f]{16}").all()


def test_validacion_rechaza_registros_invalidos():
    df = anonimizar(extraer_clientes(FECHA, n=50))
    df.loc[0, "edad"] = np.nan
    df.loc[1, "gasto_promedio_historico"] = -5
    df.loc[2, "canal_compra"] = "kiosko"
    validos, rechazados, rep = validar(df)
    assert rep["registros_rechazados"] == 3
    assert len(validos) == 47
    assert rep["categorias_nuevas"] == ["kiosko"]


def test_modelo_predice_montos_validos():
    modelo = joblib.load(C.MODEL_PATH)
    df, _, _ = validar(anonimizar(extraer_clientes(FECHA, n=500)))
    pred = modelo.predict(df[C.FEATURES])
    assert len(pred) == len(df)
    assert np.isfinite(pred).all() and (pred > 0).all()


def test_modelo_tolera_categoria_desconocida():
    modelo = joblib.load(C.MODEL_PATH)
    x = pd.DataFrame([{"edad": 30, "visitas_ultimos_90_dias": 5, "gasto_promedio_historico": 20,
                       "descuentos_utilizados": 1, "canal_compra": "kiosko",
                       "usa_programa_fidelidad": True}])[C.FEATURES]
    assert modelo.predict(x)[0] > 0


def test_psi_es_bajo_con_datos_del_entrenamiento():
    import json
    meta = json.loads(C.METADATA_PATH.read_text())
    df, _, _ = validar(extraer_clientes(date(2026, 6, 3), n=4000, dia_relativo=0))
    psi = psi_por_variable(df, meta["referencia"])
    assert max(psi.values()) < C.UMBRAL_PSI_AVISO
