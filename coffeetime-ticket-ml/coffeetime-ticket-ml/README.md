# ☕ CoffeeTime Café – Predicción del ticket promedio

Despliegue del modelo **Random Forest Regressor** que estima cuánto gastará cada cliente en su próxima compra.
Actividad 1 – S13 – MDS – **Grupo 05** (Opción B).

## Arquitectura

```
GitHub Actions (6:00 a. m. Lima)                         Streamlit Community Cloud
┌──────────────────────────────────────────────┐         ┌──────────────────────────────┐
│ 1. Extraer clientes (fuente POS/CRM)         │         │ Reporte diario               │
│ 2. Anonimizar (sin nombre/DNI/teléfono)      │  push   │ Monitoreo (MAE, PSI, job)    │
│ 3. Validar datos (nulos, rangos, categorías) │ ──────▶ │ Simulador de un cliente      │
│ 4. Predecir con models/modelo_ticket.joblib  │  repo   │ Ficha del modelo             │
│ 5. Guardar histórico de predicciones         │         └──────────────────────────────┘
│ 6. Calcular drift y error del día anterior   │                 ▲
│ 7. Registrar la ejecución                    │                 │ Área Comercial y Gerencia
└──────────────────────────────────────────────┘
```

- **Batch:** `.github/workflows/batch_diario.yml` corre `src/predict_batch.py` todos los días a las 6:00 a. m. (hora de Lima) y guarda los resultados en `data/historico/`.
- **Aplicación:** `app.py` (Streamlit) lee ese histórico y muestra el reporte. Streamlit Cloud se actualiza solo con cada commit del batch.

## Estructura

```
├── app.py                      # Aplicación Streamlit
├── src/
│   ├── config.py               # Rutas, variables, umbrales de alerta
│   ├── datos.py                # Fuente de datos (simulada) y anonimización
│   ├── validacion.py           # Reglas de calidad de datos
│   ├── monitoreo.py            # MAE/RMSE/R², PSI (drift)
│   ├── train.py                # Entrenamiento y guardado del pipeline
│   ├── predict_batch.py        # Job diario
│   └── backfill.py             # Genera histórico de N días
├── models/                     # modelo_ticket.joblib + metadata.json
├── data/historico/             # predicciones por día, métricas, drift, ejecuciones
├── tests/                      # Pruebas que corren antes de cada batch
├── .github/workflows/          # Programación del batch
└── .streamlit/config.toml      # Tema de la aplicación
```

## Ejecutar en local

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest -q                          # pruebas
python -m src.predict_batch        # corre el batch de hoy
streamlit run app.py               # abre http://localhost:8501
```

## Despliegue paso a paso

### 1. Subir el código a GitHub
1. Crear un repositorio **público** en GitHub, por ejemplo `coffeetime-ticket-ml` (sin README).
2. Desde la carpeta del proyecto:
   ```bash
   git init
   git add .
   git commit -m "Despliegue inicial del modelo de ticket promedio"
   git branch -M main
   git remote add origin https://github.com/USUARIO/coffeetime-ticket-ml.git
   git push -u origin main
   ```

### 2. Activar el batch diario (GitHub Actions)
1. En el repositorio: **Settings → Actions → General → Workflow permissions** → marcar **Read and write permissions** → *Save*.
2. (Opcional) **Settings → Secrets and variables → Actions → New repository secret**: nombre `COFFEETIME_SALT`, valor: una frase secreta cualquiera. Si lo creas, ve a **Actions → Batch diario de predicciones → Run workflow** y pon `30` en *dias_backfill* para regenerar el histórico con la nueva sal.
3. Para probar: **Actions → Batch diario de predicciones → Run workflow**. Debe terminar en verde y crear un commit `Batch AAAA-MM-DD`.

### 3. Publicar la aplicación (Streamlit Community Cloud)
1. Entrar a <https://share.streamlit.io> e iniciar sesión con GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Repository: `USUARIO/coffeetime-ticket-ml` · Branch: `main` · Main file path: `app.py`.
4. En **Advanced settings**, elegir **Python 3.12**.
5. Opcional: personalizar la URL (por ejemplo `coffeetime-grupo05`) y pulsar **Deploy**.

La aplicación queda en `https://<nombre>.streamlit.app`. Cada vez que el batch hace commit, la app muestra los datos nuevos.

## Monitoreo y alertas

| Qué se vigila | Dónde | Alerta |
|---|---|---|
| MAE, RMSE, R², sesgo (vs. ventas reales del día anterior) | `metricas.csv`, pestaña Monitoreo | MAE > S/ 5.50 o R² < 0.70 |
| Error por canal | `metricas.csv` | Visual (segmento que empeora) |
| Drift de datos (PSI por variable) | `drift.csv` | PSI > 0.20 |
| Volumen, rechazados, duración, hora de fin | `ejecuciones.csv` | Volumen fuera de ±10 %, fin después de 6:45 |
| Fallo del job | GitHub Actions | GitHub envía un correo cuando el workflow falla |

## Privacidad
- Nombres, DNI y teléfonos se eliminan antes de predecir y nunca se guardan.
- El ID del cliente se reemplaza por un hash SHA-256 con sal secreta.
- El histórico conserva solo: seudónimo, fecha, canal, uso del programa de fidelidad, monto estimado y versión del modelo.

## Usar el modelo propio del grupo
Los datos de este repositorio son **sintéticos** (simulan la fuente de CoffeeTime). Para usar su modelo:
1. Guarden su pipeline entrenado (preprocesamiento + Random Forest) con `joblib.dump(pipe, "models/modelo_ticket.joblib")`. Debe recibir las columnas `edad, visitas_ultimos_90_dias, gasto_promedio_historico, descuentos_utilizados, canal_compra, usa_programa_fidelidad`.
2. O bien, reemplacen `cargar_datos_entrenamiento()` en `src/train.py` por la lectura de su dataset y ejecuten `python -m src.train`.
3. Usen la misma versión de scikit-learn que está en `requirements.txt` (1.9.1), o cambien esa versión por la que usaron al entrenar.

## Limitaciones de esta demo
- La fuente de datos es simulada; en producción `extraer_clientes()` se conecta al data warehouse.
- El histórico se guarda en el repositorio para simplificar; en producción iría en una base de datos o en un bucket.
- El horario de GitHub Actions puede retrasarse algunos minutos en momentos de alta demanda; por eso se registra la hora real de finalización.
