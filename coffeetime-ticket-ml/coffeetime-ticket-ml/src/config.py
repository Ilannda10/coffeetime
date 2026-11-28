"""Configuración central del proyecto CoffeeTime – predicción del ticket promedio."""
import os
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo("America/Lima")

# Rutas
MODEL_PATH = ROOT / "models" / "modelo_ticket.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"
HIST_DIR = ROOT / "data" / "historico"
PRED_DIR = HIST_DIR / "predicciones"          # un archivo por día (histórico de predicciones)
RUNS_PATH = HIST_DIR / "ejecuciones.csv"       # log operativo de cada ejecución batch
METRICS_PATH = HIST_DIR / "metricas.csv"       # MAE/RMSE/R² diarios contra ventas reales
DRIFT_PATH = HIST_DIR / "drift.csv"            # PSI diario por variable

# Variables del modelo (ficha técnica)
NUM_FEATURES = ["edad", "visitas_ultimos_90_dias", "gasto_promedio_historico", "descuentos_utilizados"]
CAT_FEATURES = ["canal_compra", "usa_programa_fidelidad"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "ticket_promedio"
CANALES = ["tienda", "app", "delivery"]

# Columnas con información personal que NUNCA se guardan
PII_COLUMNS = ["nombre", "dni", "telefono", "email"]

# Reglas de validación de datos
RANGOS = {
    "edad": (16, 90),
    "visitas_ultimos_90_dias": (0, 90),
    "gasto_promedio_historico": (0, 300),
    "descuentos_utilizados": (0, 50),
}

# Línea base (ficha técnica) y umbrales de alerta
BASELINE = {"MAE": 4.50, "RMSE": 6.20, "R2": 0.78}
UMBRAL_MAE = 5.50          # alerta si el MAE diario supera este valor
UMBRAL_R2 = 0.70
UMBRAL_PSI_AVISO = 0.10
UMBRAL_PSI_ALERTA = 0.20
VOLUMEN_ESPERADO = 10_000
TOLERANCIA_VOLUMEN = 0.10  # ±10 %
HORA_LIMITE = "06:45"      # el job debe terminar antes de esta hora (reporte listo a las 7:00)

# Sal para seudonimizar IDs. En producción se define como secreto (GitHub Secrets).
SALT = os.getenv("COFFEETIME_SALT", "salt-de-demostracion")
