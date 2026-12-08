import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Simulador de carreras de MotoGP",
    layout="wide",
)


@st.cache_resource
def cargar_artefactos():
    return joblib.load("models/motogp_artefactos.joblib")


art = cargar_artefactos()

st.title("Simulador de carreras de MotoGP")
st.caption(
    "Modelos Random Forest entrenados con temporadas oficiales de MotoGP (2022–2026) "
    "y clima horario real de Open-Meteo."
)

# --- Controles del escenario ---
st.sidebar.header("Condiciones del Gran Premio")

gp_default = art["lista_gps"].index("SPA") if "SPA" in art["lista_gps"] else 0
gp_sel = st.sidebar.selectbox("Gran Premio (Circuito)", art["lista_gps"], index=gp_default)

temp_c = st.sidebar.slider("Temperatura (°C)", min_value=5.0, max_value=45.0, value=28.0, step=0.5)
humedad_pct = st.sidebar.slider("Humedad relativa (%)", min_value=10.0, max_value=100.0, value=50.0, step=1.0)
lluvia_mm = st.sidebar.slider("Lluvia en hora de carrera (mm)", min_value=0.0, max_value=20.0, value=0.0, step=0.5)
viento_kmh = st.sidebar.slider("Velocidad del viento (km/h)", min_value=0.0, max_value=50.0, value=14.0, step=1.0)
rachas_viento_kmh = st.sidebar.slider(
    "Rachas máximas de viento (km/h)",
    min_value=float(viento_kmh),
    max_value=80.0,
    value=max(28.0, float(viento_kmh)),
    step=1.0,
)

# --- Cálculo de predicciones ---
escenario = (
    art["parrilla_actual"]
    .merge(art["stats_piloto"], on="piloto_id", how="left")
    .merge(art["stats_moto"], on="moto", how="left")
)
escenario["gp"] = gp_sel
escenario["circuito_tasa_abandono_hist"] = art["stats_gp"].get(gp_sel, art["media_global_gp"])
escenario["temp_c"] = temp_c
escenario["humedad_pct"] = humedad_pct
escenario["lluvia_mm"] = lluvia_mm
escenario["viento_kmh"] = viento_kmh
escenario["rachas_viento_kmh"] = rachas_viento_kmh

X = escenario[art["features"]]
escenario["prob_podio"] = (art["modelo_podio"].predict_proba(X)[:, 1] * 100).round(1)
escenario["prob_abandono"] = (art["modelo_abandono"].predict_proba(X)[:, 1] * 100).round(1)
escenario["puntos_esperados"] = art["modelo_puntos"].predict(X).round(1)

top_podio = escenario.sort_values("prob_podio", ascending=False).reset_index(drop=True)
top_riesgo = escenario.sort_values("prob_abandono", ascending=False).reset_index(drop=True)
abandonos_totales = escenario["prob_abandono"].sum() / 100

# --- Tarjetas principales ---
col1, col2, col3 = st.columns(3)

favorito = top_podio.iloc[0]
mas_riesgo = top_riesgo.iloc[0]
nivel_caos = "Alto" if abandonos_totales >= 5.0 else ("Moderado" if abandonos_totales >= 3.5 else "Bajo")

with col1:
    st.metric(
        "Favorito al Podio",
        favorito["piloto"],
        f"{favorito['prob_podio']}% prob. ({favorito['moto']})",
    )

with col2:
    st.metric(
        "Abandonos esperados",
        f"{abandonos_totales:.1f} pilotos",
        f"Riesgo de carrera: {nivel_caos}",
    )

with col3:
    st.metric(
        "Mayor riesgo de abandono",
        mas_riesgo["piloto"],
        f"{mas_riesgo['prob_abandono']}% ({mas_riesgo['moto']})",
    )

st.divider()

# --- Tablas visuales y gráfico ---
izq, der = st.columns([1.25, 1])

with izq:
    st.subheader("Top 8 Favoritos (Podio y Puntos)")
    st.dataframe(
        top_podio[["piloto", "moto", "prob_podio", "puntos_esperados", "prob_abandono"]].head(8),
        hide_index=True,
        use_container_width=True,
        column_config={
            "piloto": "Piloto",
            "moto": "Marca",
            "prob_podio": st.column_config.ProgressColumn(
                "Prob. Podio", min_value=0, max_value=100, format="%.1f%%"
            ),
            "puntos_esperados": st.column_config.NumberColumn("Puntos est.", format="%.1f"),
            "prob_abandono": st.column_config.NumberColumn("Riesgo DNF", format="%.1f%%"),
        },
    )

with der:
    st.subheader("Top 8 Riesgo de Abandono (%)")
    chart_data = top_riesgo.head(8).set_index("piloto")[["prob_abandono"]]
    st.bar_chart(chart_data, color="#e34a33")

# --- Parrilla completa desplegable ---
with st.expander("Ver simulación completa de toda la parrilla"):
    st.dataframe(
        top_podio[["piloto", "moto", "prob_podio", "puntos_esperados", "prob_abandono"]],
        hide_index=True,
        use_container_width=True,
        column_config={
            "piloto": "Piloto",
            "moto": "Marca",
            "prob_podio": st.column_config.ProgressColumn(
                "Prob. Podio", min_value=0, max_value=100, format="%.1f%%"
            ),
            "puntos_esperados": st.column_config.NumberColumn("Puntos est.", format="%.1f"),
            "prob_abandono": st.column_config.NumberColumn("Riesgo DNF", format="%.1f%%"),
        },
    )