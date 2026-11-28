"""CoffeeTime Café – Reporte diario del ticket estimado y monitoreo del modelo (Streamlit)."""
from datetime import date
import json

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from src import config as C

st.set_page_config(page_title="CoffeeTime | Ticket estimado", page_icon="☕", layout="wide")

VERDE, CAFE, ROJO, GRIS = "#2E6B57", "#8A5A3C", "#B5402F", "#8C9692"
COLORES_CANAL = alt.Scale(domain=C.CANALES, range=[VERDE, CAFE, "#C9A227"])
ESTADOS = {"OK": "🟢", "ALERTA": "🟠", "ERROR": "🔴"}


# ---------- Carga de datos ----------
@st.cache_resource
def cargar_modelo():
    return joblib.load(C.MODEL_PATH), json.loads(C.METADATA_PATH.read_text())


@st.cache_data(ttl=600)
def leer_csv(ruta: str) -> pd.DataFrame:
    try:
        return pd.read_csv(ruta, dtype={"fecha": str})
    except FileNotFoundError:
        return pd.DataFrame()


@st.cache_data(ttl=600)
def predicciones(fecha: str) -> pd.DataFrame:
    return pd.read_csv(C.PRED_DIR / f"{fecha}.csv.gz")


def soles(x: float) -> str:
    return f"S/ {x:,.2f}"


def fecha_larga(f: str) -> str:
    meses = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
    d = date.fromisoformat(f)
    return f"{d.day} {meses[d.month - 1]} {d.year}"


modelo, meta = cargar_modelo()
runs = leer_csv(str(C.RUNS_PATH))
mets = leer_csv(str(C.METRICS_PATH))
drift = leer_csv(str(C.DRIFT_PATH))
fechas = sorted([p.name[:10] for p in C.PRED_DIR.glob("*.csv.gz")], reverse=True)

# ---------- Encabezado ----------
st.title("☕ Ticket estimado por cliente")
if not runs.empty:
    u = runs.sort_values("fecha").iloc[-1]
    st.caption(
        f"{ESTADOS.get(u['estado'], '')} Última ejecución: {fecha_larga(u['fecha'])}, "
        f"terminó a las {str(u['fin'])[11:16]}  |  Modelo {meta['version']}"
    )

tab_rep, tab_mon, tab_sim, tab_mod = st.tabs(["Reporte diario", "Monitoreo", "Simulador", "Modelo"])

# ---------- Reporte diario ----------
with tab_rep:
    if not fechas:
        st.info("Aún no hay predicciones. Ejecuta `python -m src.predict_batch` para generar el primer reporte.")
    else:
        f_sel = st.selectbox("Fecha del reporte", fechas, format_func=fecha_larga)
        df = predicciones(f_sel)
        run_dia = runs[runs["fecha"] == f_sel].iloc[0] if (runs["fecha"] == f_sel).any() else None
        idx = fechas.index(f_sel)
        previo = predicciones(fechas[idx + 1]) if idx + 1 < len(fechas) else None

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clientes con predicción", f"{len(df):,}")
        delta = None if previo is None else f"{df['ticket_estimado'].mean() - previo['ticket_estimado'].mean():+.2f} vs. día anterior"
        c2.metric("Ticket promedio estimado", soles(df["ticket_estimado"].mean()), delta)
        c3.metric("Venta estimada del día", soles(df["ticket_estimado"].sum()))
        if run_dia is not None:
            c4.metric("Registros rechazados", f"{int(run_dia['registros_rechazados'])}",
                      f"{run_dia['pct_rechazados']}% de la fuente", delta_color="off")

        izq, der = st.columns(2)
        with izq:
            st.subheader("Ticket promedio por canal")
            por_canal = df.groupby("canal_compra", as_index=False).agg(
                ticket=("ticket_estimado", "mean"), clientes=("ticket_estimado", "size"))
            st.altair_chart(
                alt.Chart(por_canal).mark_bar(cornerRadiusEnd=3).encode(
                    x=alt.X("ticket:Q", title="Soles"),
                    y=alt.Y("canal_compra:N", title=None, sort="-x"),
                    color=alt.Color("canal_compra:N", scale=COLORES_CANAL, legend=None),
                    tooltip=[alt.Tooltip("canal_compra", title="Canal"),
                             alt.Tooltip("ticket:Q", title="Ticket (S/)", format=".2f"),
                             alt.Tooltip("clientes:Q", title="Clientes", format=",")],
                ).properties(height=220),
                width="stretch",
            )
        with der:
            st.subheader("Distribución de montos estimados")
            st.altair_chart(
                alt.Chart(df).mark_bar(color=VERDE, opacity=0.85).encode(
                    x=alt.X("ticket_estimado:Q", bin=alt.Bin(maxbins=40), title="Soles"),
                    y=alt.Y("count():Q", title="Clientes"),
                ).properties(height=220),
                width="stretch",
            )

        st.subheader("Resumen para planificación")
        resumen = (
            df.assign(fidelidad=df["usa_programa_fidelidad"].map({True: "Sí", False: "No"}))
            .groupby(["canal_compra", "fidelidad"], as_index=False)
            .agg(clientes=("ticket_estimado", "size"), ticket_promedio=("ticket_estimado", "mean"),
                 venta_estimada=("ticket_estimado", "sum"))
        )
        resumen["participación"] = 100 * resumen["venta_estimada"] / resumen["venta_estimada"].sum()
        st.dataframe(
            resumen, hide_index=True, width="stretch",
            column_config={
                "canal_compra": "Canal", "fidelidad": "Programa de fidelidad", "clientes": "Clientes",
                "ticket_promedio": st.column_config.NumberColumn("Ticket promedio", format="S/ %.2f"),
                "venta_estimada": st.column_config.NumberColumn("Venta estimada", format="S/ %.0f"),
                "participación": st.column_config.ProgressColumn("Participación", format="%.1f%%",
                                                                 min_value=0, max_value=100),
            },
        )

        if not runs.empty:
            st.subheader("Venta estimada por día")
            tendencia = runs.dropna(subset=["venta_estimada_total"])
            st.altair_chart(
                alt.Chart(tendencia).mark_line(point=alt.OverlayMarkDef(color=CAFE), color=CAFE).encode(
                    x=alt.X("fecha:T", title=None, axis=alt.Axis(format="%d/%m")),
                    y=alt.Y("venta_estimada_total:Q", title="Soles", scale=alt.Scale(zero=False)),
                    tooltip=[alt.Tooltip("fecha:T", title="Fecha"),
                             alt.Tooltip("venta_estimada_total:Q", title="Venta (S/)", format=",.0f")],
                ).properties(height=220),
                width="stretch",
            )

        st.download_button(
            "Descargar predicciones del día (CSV)", df.to_csv(index=False).encode("utf-8"),
            file_name=f"predicciones_{f_sel}.csv", mime="text/csv",
        )
        st.caption("Los clientes aparecen con un código seudonimizado. El archivo no contiene nombres, DNI ni teléfonos.")

# ---------- Monitoreo ----------
with tab_mon:
    if runs.empty:
        st.info("El monitoreo aparecerá después de la primera ejecución del batch.")
    else:
        u = runs.sort_values("fecha").iloc[-1]
        texto = f"Ejecución del {fecha_larga(u['fecha'])}: {u['estado']}"
        if u["estado"] == "OK":
            st.success(texto + ". Sin alertas.")
        elif u["estado"] == "ALERTA":
            st.warning(f"{texto}. {u['mensaje']}")
        else:
            st.error(f"{texto}. {u['mensaje']}")

        st.subheader("Desempeño frente a ventas reales")
        if mets.empty:
            st.info("El error se calcula al día siguiente, cuando llegan las ventas reales.")
        else:
            total = mets[mets["segmento"] == "total"].sort_values("fecha")
            ult = total.iloc[-1]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("MAE (último día)", soles(ult["MAE"]), f"{ult['MAE'] - C.BASELINE['MAE']:+.2f} vs. línea base",
                      delta_color="inverse")
            m2.metric("RMSE", soles(ult["RMSE"]), f"{ult['RMSE'] - C.BASELINE['RMSE']:+.2f} vs. línea base",
                      delta_color="inverse")
            m3.metric("R²", f"{ult['R2']:.3f}", f"{ult['R2'] - C.BASELINE['R2']:+.3f} vs. línea base")
            m4.metric("Sesgo medio (predicción − real)", soles(ult["sesgo"]),
                      help="Negativo: el modelo subestima. Positivo: sobreestima.")

            reglas = pd.DataFrame({"valor": [C.BASELINE["MAE"], C.UMBRAL_MAE],
                                   "tipo": ["Línea base (S/ 4.50)", "Umbral de alerta (S/ 5.50)"]})
            linea = alt.Chart(total).mark_line(point=alt.OverlayMarkDef(color=VERDE), color=VERDE).encode(
                x=alt.X("fecha:T", title=None, axis=alt.Axis(format="%d/%m")), y=alt.Y("MAE:Q", title="MAE (S/)", scale=alt.Scale(domain=[3.5, 6.5])),
                tooltip=[alt.Tooltip("fecha:T", title="Fecha"), "MAE", "RMSE", "R2"])
            rules = alt.Chart(reglas).mark_rule(strokeDash=[5, 4]).encode(
                y="valor:Q", color=alt.Color("tipo:N", scale=alt.Scale(range=[GRIS, ROJO]), title=None))
            st.altair_chart((linea + rules).properties(height=260), width="stretch")

            st.markdown("**Error por canal** (detecta segmentos donde el modelo empeora)")
            seg = mets[mets["segmento"] != "total"]
            st.altair_chart(
                alt.Chart(seg).mark_line().encode(
                    x=alt.X("fecha:T", title=None, axis=alt.Axis(format="%d/%m")), y=alt.Y("MAE:Q", title="MAE (S/)", scale=alt.Scale(zero=False)),
                    color=alt.Color("segmento:N", scale=COLORES_CANAL, title="Canal"),
                    tooltip=["fecha", "segmento", "MAE", "sesgo"],
                ).properties(height=220),
                width="stretch",
            )

        st.subheader("Cambios en los datos de entrada (PSI)")
        if not drift.empty:
            ult_f = drift["fecha"].max()
            d_ult = drift[drift["fecha"] == ult_f].copy()
            d_ult["nivel"] = pd.cut(d_ult["psi"], [-1, C.UMBRAL_PSI_AVISO, C.UMBRAL_PSI_ALERTA, 99],
                                    labels=["Estable", "Vigilar", "Cambio importante"])
            izq, der = st.columns([2, 3])
            with izq:
                st.altair_chart(
                    alt.Chart(d_ult).mark_bar().encode(
                        x=alt.X("psi:Q", title=f"PSI al {fecha_larga(ult_f)}"),
                        y=alt.Y("variable:N", title=None, sort="-x"),
                        color=alt.Color("nivel:N", title=None,
                                        scale=alt.Scale(domain=["Estable", "Vigilar", "Cambio importante"],
                                                        range=[VERDE, "#C9A227", ROJO])),
                        tooltip=["variable", "psi", "nivel"],
                    ).properties(height=240),
                    width="stretch",
                )
            with der:
                var = st.selectbox("Evolución de la variable", sorted(drift["variable"].unique()),
                                   index=sorted(drift["variable"].unique()).index("canal_compra"))
                serie = drift[drift["variable"] == var]
                base = alt.Chart(serie).mark_area(line={"color": CAFE}, color=CAFE, opacity=0.2).encode(
                    x=alt.X("fecha:T", title=None, axis=alt.Axis(format="%d/%m")), y=alt.Y("psi:Q", title="PSI"))
                umbral = alt.Chart(pd.DataFrame({"y": [C.UMBRAL_PSI_ALERTA]})).mark_rule(
                    color=ROJO, strokeDash=[5, 4]).encode(y="y:Q")
                st.altair_chart((base + umbral).properties(height=200), width="stretch")
            st.caption("PSI < 0.10: estable. Entre 0.10 y 0.20: vigilar. Mayor a 0.20: cambio importante; revisar si conviene reentrenar.")

        st.subheader("Operación del job diario")
        tabla = runs.sort_values("fecha", ascending=False).head(14).copy()
        tabla["estado"] = tabla["estado"].map(lambda e: f"{ESTADOS.get(e, '')} {e}")
        tabla["hora_fin"] = tabla["fin"].astype(str).str[11:16]
        st.dataframe(
            tabla[["fecha", "estado", "hora_fin", "a_tiempo", "duracion_s", "registros_validos",
                   "registros_rechazados", "mae_ayer", "mensaje"]],
            hide_index=True, width="stretch",
            column_config={
                "fecha": "Fecha", "estado": "Estado", "hora_fin": "Terminó",
                "a_tiempo": st.column_config.CheckboxColumn(f"Antes de {C.HORA_LIMITE}"),
                "duracion_s": st.column_config.NumberColumn("Duración (s)", format="%.1f"),
                "registros_validos": st.column_config.NumberColumn("Válidos", format="%d"),
                "registros_rechazados": "Rechazados",
                "mae_ayer": st.column_config.NumberColumn("MAE de ayer", format="S/ %.2f"),
                "mensaje": "Detalle",
            },
        )

# ---------- Simulador ----------
with tab_sim:
    st.write("Estima el ticket de un perfil de cliente. Los datos ingresados no se guardan.")
    with st.form("simulador"):
        a, b = st.columns(2)
        edad = a.number_input("Edad", 16, 90, 32)
        visitas = a.number_input("Visitas en los últimos 90 días", 0, 90, 8)
        gasto = a.number_input("Gasto promedio histórico (S/)", 0.0, 300.0, 20.0, step=0.5)
        canal = b.selectbox("Canal de compra", C.CANALES)
        fidel = b.radio("¿Usa el programa de fidelidad?", ["Sí", "No"], horizontal=True)
        desc = b.number_input("Descuentos utilizados", 0, 50, 2)
        enviado = st.form_submit_button("Estimar ticket", type="primary")
    if enviado:
        x = pd.DataFrame([{
            "edad": edad, "visitas_ultimos_90_dias": visitas, "gasto_promedio_historico": gasto,
            "descuentos_utilizados": desc, "canal_compra": canal, "usa_programa_fidelidad": fidel == "Sí",
        }])[C.FEATURES]
        y = max(float(modelo.predict(x)[0]), 0.0)
        mae = meta["metricas_test"]["MAE"]
        st.metric("Ticket estimado", soles(y))
        st.caption(f"Error medio esperado: ± {soles(mae)} (MAE en datos de prueba).")

# ---------- Modelo ----------
with tab_mod:
    izq, der = st.columns(2)
    with izq:
        st.subheader("Ficha del modelo")
        st.markdown(
            f"- **Versión:** {meta['version']}\n"
            f"- **Algoritmo:** {meta['algoritmo']}\n"
            f"- **Entrenado:** {meta['fecha_entrenamiento'][:10]} con {meta['n_entrenamiento']:,} registros\n"
            f"- **Variable objetivo:** {meta['target']}\n"
            f"- **Ejecución:** batch diario a las 6:00 a. m. (hora de Lima)"
        )
        comp = pd.DataFrame({
            "Métrica": ["MAE", "RMSE", "R²"],
            "Ficha técnica": [C.BASELINE["MAE"], C.BASELINE["RMSE"], C.BASELINE["R2"]],
            "Prueba de esta versión": [meta["metricas_test"][k] for k in ("MAE", "RMSE", "R2")],
        })
        st.dataframe(comp, hide_index=True, width="stretch")
    with der:
        st.subheader("Importancia de variables")
        nombres = modelo.named_steps["preprocesamiento"].get_feature_names_out()
        imp = pd.DataFrame({"variable": [n.split("__", 1)[1] for n in nombres],
                            "importancia": modelo.named_steps["modelo"].feature_importances_})
        st.altair_chart(
            alt.Chart(imp).mark_bar(color=VERDE).encode(
                x=alt.X("importancia:Q", title="Importancia", axis=alt.Axis(format="%")),
                y=alt.Y("variable:N", title=None, sort="-x"),
            ).properties(height=280),
            width="stretch",
        )
    st.subheader("Privacidad")
    st.write(
        "Los nombres, DNI y teléfonos se eliminan antes de predecir. El ID de cada cliente se reemplaza por un "
        "código irreversible (SHA-256 con sal secreta), que solo sirve para comparar la predicción con la venta real. "
        "El histórico guarda únicamente ese código, el canal, el uso del programa de fidelidad, el monto estimado y la "
        "versión del modelo."
    )
