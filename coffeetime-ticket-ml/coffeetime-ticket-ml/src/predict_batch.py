"""Job batch diario (6:00 a. m., hora de Lima).

Pasos: extraer → anonimizar → validar → predecir → guardar histórico →
medir drift → evaluar las predicciones de ayer con las ventas reales → registrar la ejecución.

Uso:
    python -m src.predict_batch                 # fecha de hoy (Lima)
    python -m src.predict_batch --fecha 2026-11-28
Sale con código 1 si hay error (GitHub Actions marca el job como fallido y avisa por correo).
"""
from datetime import date, datetime, timedelta
import argparse
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .datos import anonimizar, extraer_clientes, ticket_real
from .monitoreo import metricas, psi_por_variable
from .validacion import validar


def _append(path, filas: list[dict], clave: list[str]):
    """Agrega filas a un CSV del histórico; si la fecha ya existía, la reemplaza (re-ejecución idempotente)."""
    nuevo = pd.DataFrame(filas)
    if path.exists():
        viejo = pd.read_csv(path, dtype={"fecha": str})
        viejo = viejo.merge(nuevo[clave].drop_duplicates(), on=clave, how="left", indicator=True)
        viejo = viejo[viejo["_merge"] == "left_only"].drop(columns="_merge")
        nuevo = pd.concat([viejo, nuevo], ignore_index=True)
    nuevo.sort_values(clave).to_csv(path, index=False)


def cargar_modelo():
    modelo = joblib.load(C.MODEL_PATH)
    meta = json.loads(C.METADATA_PATH.read_text())
    return modelo, meta


def evaluar_dia_anterior(fecha: date) -> dict | None:
    """Une las predicciones de ayer con las ventas reales de ayer (feedback del POS)."""
    ayer = fecha - timedelta(days=1)
    archivo = C.PRED_DIR / f"{ayer.isoformat()}.csv.gz"
    if not archivo.exists():
        return None
    pred = pd.read_csv(archivo)
    origen = extraer_clientes(ayer)                    # en producción: ventas cerradas del POS
    reales = pd.DataFrame({"id_cliente": anonimizar(origen)["id_cliente"],
                           "ticket_real": ticket_real(origen, ayer),
                           "canal_compra": origen["canal_compra"]})
    df = pred.merge(reales[["id_cliente", "ticket_real"]], on="id_cliente", how="inner")
    if len(df) < 100:  # p. ej., si cambió la sal y los seudónimos ya no coinciden
        return None
    m = metricas(df["ticket_real"], df["ticket_estimado"])
    filas = [{"fecha": ayer.isoformat(), "segmento": "total", "n": len(df), **m}]
    for canal, g in df.groupby("canal_compra"):
        filas.append({"fecha": ayer.isoformat(), "segmento": canal, "n": len(g),
                      **metricas(g["ticket_real"], g["ticket_estimado"])})
    _append(C.METRICS_PATH, filas, ["fecha", "segmento"])
    return m


def ejecutar(fecha: date, hora_inicio: datetime | None = None) -> dict:
    t0 = time.perf_counter()
    inicio = hora_inicio or datetime.now(C.TZ)
    registro = {"fecha": fecha.isoformat(), "inicio": inicio.strftime("%Y-%m-%d %H:%M:%S"),
                "estado": "OK", "mensaje": ""}
    alertas = []
    try:
        modelo, meta = cargar_modelo()
        registro["version_modelo"] = meta["version"]

        # 1) Extracción y 2) anonimización: ningún dato personal pasa de este punto
        datos = anonimizar(extraer_clientes(fecha))

        # 3) Validación
        validos, rechazados, rep = validar(datos)
        registro.update({k: rep[k] for k in ("registros_entrada", "registros_validos",
                                             "registros_rechazados", "pct_rechazados")})
        lo, hi = C.VOLUMEN_ESPERADO * (1 - C.TOLERANCIA_VOLUMEN), C.VOLUMEN_ESPERADO * (1 + C.TOLERANCIA_VOLUMEN)
        if not lo <= rep["registros_validos"] <= hi:
            alertas.append(f"volumen fuera de rango ({rep['registros_validos']})")
        if rep["categorias_nuevas"]:
            alertas.append(f"categorías nuevas: {rep['categorias_nuevas']}")

        # 4) Predicción
        pred = np.clip(modelo.predict(validos[C.FEATURES]), 0, None).round(2)

        # 5) Histórico de predicciones (solo seudónimo + segmentos + predicción)
        C.PRED_DIR.mkdir(parents=True, exist_ok=True)
        salida = pd.DataFrame({
            "id_cliente": validos["id_cliente"].to_numpy(),
            "fecha": fecha.isoformat(),
            "canal_compra": validos["canal_compra"].to_numpy(),
            "usa_programa_fidelidad": validos["usa_programa_fidelidad"].to_numpy(),
            "ticket_estimado": pred,
            "version_modelo": meta["version"],
        })
        salida.to_csv(C.PRED_DIR / f"{fecha.isoformat()}.csv.gz", index=False, compression="gzip")
        registro["ticket_promedio_estimado"] = round(float(pred.mean()), 2)
        registro["venta_estimada_total"] = round(float(pred.sum()), 2)

        # 6) Drift de datos (PSI) y de predicciones
        psi = psi_por_variable(validos, meta["referencia"])
        _append(C.DRIFT_PATH, [{"fecha": fecha.isoformat(), "variable": k, "psi": v} for k, v in psi.items()],
                ["fecha", "variable"])
        con_drift = [k for k, v in psi.items() if v > C.UMBRAL_PSI_ALERTA]
        if con_drift:
            alertas.append(f"drift en {con_drift}")

        # 7) Evaluación de ayer contra ventas reales
        m = evaluar_dia_anterior(fecha)
        if m:
            registro["mae_ayer"] = m["MAE"]
            if m["MAE"] > C.UMBRAL_MAE or m["R2"] < C.UMBRAL_R2:
                alertas.append(f"desempeño bajo (MAE {m['MAE']}, R² {m['R2']})")

        if alertas:
            registro["estado"] = "ALERTA"
            registro["mensaje"] = " | ".join(alertas)
    except Exception as e:  # noqa: BLE001
        registro["estado"] = "ERROR"
        registro["mensaje"] = f"{type(e).__name__}: {e}"

    duracion = time.perf_counter() - t0
    registro["duracion_s"] = round(duracion, 1)
    registro["fin"] = (inicio + timedelta(seconds=duracion)).strftime("%Y-%m-%d %H:%M:%S")
    registro["a_tiempo"] = (inicio + timedelta(seconds=duracion)).strftime("%H:%M") <= C.HORA_LIMITE
    C.HIST_DIR.mkdir(parents=True, exist_ok=True)
    _append(C.RUNS_PATH, [registro], ["fecha"])
    return registro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fecha", help="AAAA-MM-DD (por defecto, hoy en Lima)")
    args = ap.parse_args()
    fecha = date.fromisoformat(args.fecha) if args.fecha else datetime.now(C.TZ).date()
    r = ejecutar(fecha)
    print(json.dumps(r, indent=2, ensure_ascii=False, default=str))
    if r["estado"] == "ERROR":
        sys.exit(1)


if __name__ == "__main__":
    main()
