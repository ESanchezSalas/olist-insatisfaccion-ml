"""
App Streamlit · Predicción de clientes insatisfechos (Olist)
ACA 1 - Aprendizaje Automático - Especialización en Inteligencia Artificial - CUN

Ejecutar localmente:  streamlit run app.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "src"))  # necesario para deserializar el preprocesador
import preprocesamiento  # noqa: E402,F401

MOD, FIG = BASE / "models", BASE / "reports" / "figures"
COLORES = {"Regresión Logística": "#257de0", "LightGBM": "#f47230", "Red Neuronal (MLP)": "#00b894"}

LINKS = {
    "App (Streamlit)": "https://olist-insatisfaccion.streamlit.app",
    "Repositorio": "https://github.com/ESanchezSalas/olist-insatisfaccion-ml",
    "Dataset (Kaggle)": "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
}
INTEGRANTES = ["Eric Stiven Sánchez Salas", "Jairo Emiro Cepeda Neira",
               "Luis Felipe Lozano Esguerra", "Esneyder Vanegas Hernández"]

CATEGORIAS_ES = {
    "auto": "Automotriz", "baby": "Bebés", "bed_bath_table": "Cama, mesa y baño",
    "computers_accessories": "Computadores y accesorios", "consoles_games": "Consolas y videojuegos",
    "construction_tools_construction": "Herramientas de construcción", "cool_stuff": "Artículos curiosos",
    "electronics": "Electrónica", "fashion_bags_accessories": "Bolsos y accesorios",
    "furniture_decor": "Muebles y decoración", "garden_tools": "Jardinería",
    "health_beauty": "Salud y belleza", "home_appliances": "Electrodomésticos",
    "housewares": "Hogar", "luggage_accessories": "Equipaje", "musical_instruments": "Instrumentos musicales",
    "office_furniture": "Muebles de oficina", "otras": "Otras categorías", "perfumery": "Perfumería",
    "pet_shop": "Mascotas", "sin_categoria": "Sin categoría", "sports_leisure": "Deportes y ocio",
    "stationery": "Papelería", "telephony": "Telefonía", "toys": "Juguetes", "watches_gifts": "Relojes y regalos",
}
PAGOS_ES = {"credit_card": "Tarjeta de crédito", "boleto": "Boleto bancario",
            "debit_card": "Tarjeta débito", "voucher": "Voucher / bono"}
DIAS_ES = {"lun": "Lunes", "mar": "Martes", "mie": "Miércoles", "jue": "Jueves",
           "vie": "Viernes", "sab": "Sábado", "dom": "Domingo"}

st.set_page_config(page_title="Olist · Riesgo de insatisfacción", page_icon="📦", layout="wide")


# ---------------------------------------------------------------------------
# Carga de artefactos (una sola vez)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Cargando modelos…")
def cargar():
    from tensorflow import keras
    meta = json.loads((MOD / "metadata.json").read_text())
    pre = joblib.load(MOD / "preprocesador.joblib")
    modelos = {
        "Regresión Logística": joblib.load(MOD / "logistica.joblib"),
        "LightGBM": joblib.load(MOD / "lightgbm.joblib"),
        "Red Neuronal (MLP)": keras.models.load_model(MOD / "mlp.keras"),
    }
    ejemplos = pd.read_csv(MOD / "pedidos_ejemplo.csv")
    return meta, pre, modelos, ejemplos


META, PRE, MODELOS, EJEMPLOS = cargar()
UMBRALES = META["umbrales"]


def predecir(df: pd.DataFrame) -> pd.DataFrame:
    X = PRE.transform(df[META["features"]])
    out = {}
    for nombre, m in MODELOS.items():
        if hasattr(m, "predict_proba"):
            out[nombre] = m.predict_proba(X)[:, 1]
        else:
            out[nombre] = m.predict(X, verbose=0).ravel()
    return pd.DataFrame(out, index=df.index)


def nivel_riesgo(p, umbral):
    if p >= umbral:
        return "ALTO", "🔴"
    if p >= umbral / 2:
        return "MEDIO", "🟠"
    return "BAJO", "🟢"


def accion_crm(nivel):
    return {
        "ALTO": "Contactar al cliente en las próximas 24 h: disculpa, seguimiento del envío y cupón de compensación.",
        "MEDIO": "Enviar mensaje proactivo con el estado del pedido y canal de soporte prioritario.",
        "BAJO": "Flujo normal: encuesta de satisfacción estándar.",
    }[nivel]


def construir_pedido(v: dict) -> pd.DataFrame:
    """Completa las variables derivadas a partir de las entradas del usuario."""
    d = dict(META["defaults"])
    d.update(v)
    d["dias_retraso"] = d["dias_entrega_real"] - d["dias_entrega_estimada"]
    d["entregado_tarde"] = int(d["dias_retraso"] > 0)
    d["multi_vendedor"] = int(d["n_vendedores"] > 1)
    d["n_productos"] = min(d.get("n_productos", 1), d["n_items"])
    d["ratio_flete"] = d["flete_total"] / max(d["precio_total"], 1)
    d["mismo_estado"] = int(d["customer_state"] == d["seller_state_top"])
    d["categoria_faltante"] = int(d["categoria_top"] == "sin_categoria")
    return pd.DataFrame([d])


# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.title("📦 ¿Este cliente va a quedar insatisfecho?")
st.caption("Predicción del riesgo de reseña negativa (1-2 ★) en el momento de la entrega · "
           "Dataset Olist (Brasil, 95 mil pedidos) · Regresión Logística vs LightGBM vs Red Neuronal")

tab_sim, tab_ej, tab_eval, tab_info = st.tabs(
    ["🧮 Simulador de pedido", "📋 Pedidos reales de prueba", "📊 Desempeño de los modelos", "ℹ️ Acerca del proyecto"])

# ---------------------------------------------------------------------------
# 1. Simulador
# ---------------------------------------------------------------------------
with tab_sim:
    st.subheader("Describa el pedido entregado")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**🚚 Logística**")
        est = st.slider("Días de entrega prometidos", 2, 60, 23)
        real = st.slider("Días que realmente tardó", 1, 90, 10)
        desp = st.toggle("El vendedor despachó después del límite", value=False)
        dist = st.slider("Distancia vendedor → cliente (km)", 0, 3500, 435, step=5)
        fds = st.toggle("Entregado en fin de semana", value=False)
    with c2:
        st.markdown("**🛒 Pedido y pago**")
        n_items = st.number_input("Número de ítems", 1, 20, 1)
        n_vend = st.number_input("Número de vendedores", 1, 5, 1)
        precio = st.number_input("Precio total (R$)", 1.0, 7000.0, 86.0, step=10.0)
        flete = st.number_input("Flete total (R$)", 0.0, 500.0, 17.0, step=1.0)
        pago = st.selectbox("Tipo de pago", META["opciones"]["tipo_pago"],
                            index=META["opciones"]["tipo_pago"].index("credit_card"),
                            format_func=lambda x: PAGOS_ES.get(x, x))
        cuotas = st.slider("Número de cuotas", 0, 24, 2)
    with c3:
        st.markdown("**🏪 Producto, vendedor y cliente**")
        cats = META["opciones"]["categoria_top"]
        cat = st.selectbox("Categoría del producto", cats, index=cats.index("bed_bath_table"),
                           format_func=lambda x: CATEGORIAS_ES.get(x, x))
        tasa_v = st.slider("% de malas reseñas previas del vendedor", 3, 55, 13) / 100
        est_c = st.selectbox("Estado del cliente", META["opciones"]["customer_state"],
                             index=META["opciones"]["customer_state"].index("SP"))
        est_v = st.selectbox("Estado del vendedor", META["opciones"]["seller_state_top"],
                             index=META["opciones"]["seller_state_top"].index("SP"))
        n_fotos = st.slider("Fotos del producto en el anuncio", 1, 20, 2)

    entradas = dict(dias_entrega_estimada=est, dias_entrega_real=real, despacho_tardio_vendedor=int(desp),
                    distancia_km=dist, entrega_fin_semana=int(fds), n_items=n_items, n_vendedores=n_vend,
                    precio_total=precio, flete_total=flete, tipo_pago=pago, n_cuotas=cuotas,
                    categoria_top=cat, tasa_mala_previa_vendedor=tasa_v, customer_state=est_c,
                    seller_state_top=est_v, n_fotos=n_fotos)
    pedido = construir_pedido(entradas)
    probs = predecir(pedido).iloc[0]

    retraso = real - est
    st.info(f"Entrega {'**' + str(abs(retraso)) + ' días TARDE**' if retraso > 0 else str(abs(retraso)) + ' días antes de lo prometido'} · "
            f"flete = {pedido.ratio_flete.iloc[0]:.0%} del precio · "
            f"{'mismo estado' if pedido.mismo_estado.iloc[0] else 'envío interestatal'}")

    st.subheader("Puntaje de riesgo de insatisfacción según cada modelo")
    st.caption("Puntaje entre 0 y 1. Los modelos se entrenaron con pesos de clase para compensar el desbalance, "
               "así que el puntaje ordena el riesgo pero no es una probabilidad calibrada: cada modelo marca "
               "riesgo ALTO cuando supera su umbral (elegido en validación para maximizar F1).")
    cols = st.columns(3)
    for col, (nombre, p) in zip(cols, probs.items()):
        nivel, icono = nivel_riesgo(p, UMBRALES[nombre])
        estrella = " ⭐ mejor modelo" if nombre == META["mejor_modelo"] else ""
        with col:
            st.metric(f"{nombre}{estrella}", f"{p:.2f}",
                      delta=f"{p - UMBRALES[nombre]:+.2f} vs umbral", delta_color="inverse")
            st.progress(float(min(p, 1.0)))
            st.markdown(f"{icono} Riesgo **{nivel}** (umbral {UMBRALES[nombre]:.2f})")

    nivel_m, icono_m = nivel_riesgo(probs[META["mejor_modelo"]], UMBRALES[META["mejor_modelo"]])
    st.success(f"**Acción recomendada para CRM ({META['mejor_modelo']}):** {icono_m} {accion_crm(nivel_m)}")

    st.subheader("¿Qué pasa si el pedido se demora más?")
    st.caption("Mantiene todo lo demás igual y varía los días reales de entrega.")
    dias = np.arange(1, 61)
    escenarios = pd.concat([construir_pedido({**entradas, "dias_entrega_real": int(d)}) for d in dias],
                           ignore_index=True)
    curva = predecir(escenarios).assign(dias=dias).melt("dias", var_name="Modelo", value_name="Probabilidad")
    linea = alt.Chart(curva).mark_line(strokeWidth=2).encode(
        x=alt.X("dias:Q", title="Días reales de entrega"),
        y=alt.Y("Probabilidad:Q", title="Puntaje de riesgo", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Modelo:N", scale=alt.Scale(domain=list(COLORES), range=list(COLORES.values())),
                        legend=alt.Legend(orient="top")),
        strokeDash=alt.StrokeDash("Modelo:N", legend=None),
        tooltip=["Modelo", "dias", alt.Tooltip("Probabilidad:Q", title="Puntaje", format=".2f")])
    regla = alt.Chart(pd.DataFrame({"x": [est]})).mark_rule(color="#666666", strokeDash=[4, 4]).encode(x="x:Q")
    texto = alt.Chart(pd.DataFrame({"x": [est], "t": ["fecha prometida"]})).mark_text(
        align="left", dx=4, dy=-110, color="#666666").encode(x="x:Q", text="t:N")
    st.altair_chart((linea + regla + texto).properties(height=320), width="stretch")

# ---------------------------------------------------------------------------
# 2. Pedidos de ejemplo
# ---------------------------------------------------------------------------
with tab_ej:
    st.subheader("Pedidos reales del conjunto de prueba (no vistos en el entrenamiento)")
    filtro = st.radio("Mostrar", ["Todos", "Solo insatisfechos reales", "Solo satisfechos reales"], horizontal=True)
    ej = EJEMPLOS.copy()
    if filtro.startswith("Solo insat"):
        ej = ej[ej.insatisfecho_real == 1]
    elif filtro.startswith("Solo sat"):
        ej = ej[ej.insatisfecho_real == 0]
    ej = ej.sample(frac=1, random_state=7).reset_index(drop=True)
    # Por defecto: un insatisfecho real que el mejor modelo detecta (si existe en el filtro)
    ok = ej.index[(ej.insatisfecho_real == 1) & (ej.riesgo_lightgbm >= UMBRALES["LightGBM"])]
    idx = st.selectbox("Elija un pedido", ej.index, index=int(ok[0]) if len(ok) else 0,
                       format_func=lambda i: f"Pedido #{i + 1} · {CATEGORIAS_ES.get(ej.categoria_top[i], ej.categoria_top[i])} · "
                                             f"retraso {ej.dias_retraso[i]:+.0f} días · {ej.n_items[i]:.0f} ítem(s)")
    fila = ej.loc[[idx]]
    p = predecir(fila).iloc[0]
    real_txt = "😠 INSATISFECHO (1-2 ★)" if fila.insatisfecho_real.iloc[0] == 1 else "🙂 Satisfecho (3-5 ★)"
    st.markdown(f"**Resultado real:** {real_txt}")
    cols = st.columns(3)
    for col, (nombre, prob) in zip(cols, p.items()):
        nivel, icono = nivel_riesgo(prob, UMBRALES[nombre])
        acierto = (prob >= UMBRALES[nombre]) == bool(fila.insatisfecho_real.iloc[0])
        col.metric(nombre, f"{prob:.2f}", help=f"Umbral de decisión: {UMBRALES[nombre]:.2f}")
        col.markdown(f"{icono} {nivel} · {'✅ acierta' if acierto else '❌ falla'}")
    with st.expander("Ver datos del pedido"):
        vista = fila.drop(columns=["insatisfecho_real", "riesgo_lightgbm"]).T.rename(columns={idx: "valor"})
        st.dataframe(vista.astype(str), width="stretch")

# ---------------------------------------------------------------------------
# 3. Desempeño
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("Métricas en el conjunto de prueba (14.374 pedidos)")
    tabla = pd.DataFrame(META["metricas_test"]).T
    st.dataframe(tabla.style.format("{:.3f}").highlight_max(
        axis=0, subset=[c for c in tabla.columns if c != "Umbral"], props="font-weight:bold;background-color:#fde3d4"),
        width="stretch")
    st.caption("PR-AUC es la métrica principal por el desbalance de clases (12.8 % insatisfechos). "
               "Captura top 10 % = % de todos los insatisfechos que están en el 10 % de pedidos con mayor riesgo.")
    g1, g2 = st.columns(2)
    for col, f in zip([g1, g2, g1, g2], ["09_comparacion_metricas.png", "11_curva_captura.png",
                                          "08_curvas_roc_pr.png", "12_importancia_lightgbm.png"]):
        if (FIG / f).exists():
            col.image(str(FIG / f), width="stretch")
    if (FIG / "10_matrices_confusion.png").exists():
        st.image(str(FIG / "10_matrices_confusion.png"), width="stretch")

# ---------------------------------------------------------------------------
# 4. Acerca
# ---------------------------------------------------------------------------
with tab_info:
    st.markdown(f"""
**Proyecto Integrador ACA N.º 1 · Aprendizaje Automático y Redes Neuronales**
Corporación Unificada Nacional de Educación Superior (CUN) · Especialización en Inteligencia Artificial
Docente: Hamilton Rivera Flor

**Integrantes:** {", ".join(INTEGRANTES)}

**Problema:** 1 de cada 8 clientes de Olist deja una reseña negativa. El modelo estima ese riesgo en el
momento de la entrega para que el equipo de CRM actúe antes de perder al cliente.

**Datos:** 9 tablas de Olist integradas a nivel pedido (pedidos, reseñas, clientes, ítems, productos,
categorías, vendedores, pagos y geolocalización) → 95.823 pedidos y 34 variables.

**Modelos:** Regresión Logística (lineal) · LightGBM (ensamble de árboles) · Red Neuronal MLP 128-64-32 (Keras).
""")
    for k, v in LINKS.items():
        st.markdown(f"- [{k}]({v})")
