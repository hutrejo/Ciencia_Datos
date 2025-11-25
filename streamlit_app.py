import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ==============================
# 1. Carga de datos y entrenamiento del modelo
# ==============================

@st.cache_data
def load_data(path: str):
    df = pd.read_csv(path)
    # columnas derivadas que usamos en los gráficos
    df["deuda_total"] = df["deuda_tarjeta_credito"] + df["deuda_personal"]
    df["grupo_edad"] = pd.cut(
        df["edad"],
        bins=[18, 25, 35, 45, 55, 70],
        labels=["18-25", "26-35", "36-45", "46-55", "56-70"]
    )
    return df


@st.cache_resource
def train_model(df: pd.DataFrame):
    features = [
        "edad",
        "ingreso_mensual",
        "gasto_vivienda",
        "gasto_alimentacion",
        "gasto_transporte",
        "gasto_otros",
        "deuda_tarjeta_credito",
        "deuda_personal",
        "score_ahorro",
        "tiene_fondo_emergencia",
        "num_tarjetas",
    ]
    X = df[features]
    y = df["riesgo_sobreendeudamiento"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    return model, acc, features


# ==============================
# 2. Configuración de la página
# ==============================

st.set_page_config(
    page_title="Riesgo de sobreendeudamiento",
    page_icon="💸",
    layout="wide"
)

st.title("💸 Analizador de Riesgo de Sobreendeudamiento en Finanzas Personales")

st.markdown(
    """
    Esta aplicación forma parte del **Proyecto Final de Ciencia de Datos**.

    Utiliza un dataset sintético de finanzas personales (5,000 registros) para:

    - Explorar indicadores financieros generales.
    - Visualizar patrones de gasto, deuda y riesgo.
    - Estimar el **riesgo de sobreendeudamiento** de una persona usando un modelo de Machine Learning.
    """
)

# Ajusta la ruta si es necesario (en Colab será /content/..., en local solo el nombre del archivo)
df = load_data("finanzas_personales_5000.csv")
model, acc_modelo, feature_names = train_model(df)

st.sidebar.header("📌 Información del modelo")
st.sidebar.write(f"**Accuracy del modelo:** {acc_modelo:.3f}")
st.sidebar.write("Modelo: RandomForestClassifier")


# ==============================
# 3. Dashboard financiero (KPIs + visualizaciones)
# ==============================

st.header("📊 Dashboard financiero")

# --- KPIs ---
col1, col2, col3, col4 = st.columns(4)

with col1:
    ingreso_prom = df["ingreso_mensual"].mean()
    st.metric("Ingreso promedio", f"${ingreso_prom:,.0f} MXN")

with col2:
    ahorro_prom = df["score_ahorro"].mean()
    st.metric("Score de ahorro promedio", f"{ahorro_prom:.2f}")

with col3:
    pct_riesgo_alto = df["riesgo_sobreendeudamiento"].mean() * 100
    st.metric("% población en alto riesgo", f"{pct_riesgo_alto:.1f}%")

with col4:
    pct_fondo = df["tiene_fondo_emergencia"].mean() * 100
    st.metric("% con fondo de emergencia", f"{pct_fondo:.1f}%")


st.markdown("---")

# --- Visualización 1: Distribución de ingreso mensual ---
st.subheader("Distribución del ingreso mensual")

fig1, ax1 = plt.subplots(figsize=(6,4))
ax1.hist(df["ingreso_mensual"], bins=40, edgecolor="black")
ax1.set_title("Distribución del ingreso mensual")
ax1.set_xlabel("Ingreso mensual (MXN)")
ax1.set_ylabel("Frecuencia")
ax1.grid(axis="y", alpha=0.3)
st.pyplot(fig1)


# --- Visualización 2: Distribución del score de ahorro ---
st.subheader("Distribución del score de ahorro")

fig2, ax2 = plt.subplots(figsize=(6,4))
ax2.hist(df["score_ahorro"], bins=30, color="green", edgecolor="black")
ax2.set_title("Distribución del score de ahorro (0 a 1)")
ax2.set_xlabel("Score de ahorro")
ax2.set_ylabel("Frecuencia")
ax2.grid(axis="y", alpha=0.3)
st.pyplot(fig2)


# --- Visualización 3: Riesgo por grupo de edad ---
st.subheader("Riesgo de sobreendeudamiento por grupo de edad")

riesgo_por_edad = df.groupby("grupo_edad")["riesgo_sobreendeudamiento"].mean() * 100

fig3, ax3 = plt.subplots(figsize=(6,4))
riesgo_por_edad.plot(kind="bar", color="salmon", edgecolor="black", ax=ax3)
ax3.set_title("Porcentaje de riesgo por grupo de edad")
ax3.set_xlabel("Grupo de edad")
ax3.set_ylabel("Riesgo (%)")
ax3.grid(axis="y", alpha=0.3)
st.pyplot(fig3)


st.markdown("---")


# ==============================
# 4. Predicción personalizada
# ==============================

st.header("🤖 Predicción personalizada de riesgo de sobreendeudamiento")

st.markdown(
    """
    Ajusta los siguientes parámetros para simular la situación financiera de una persona
    y obtener una estimación del riesgo de sobreendeudamiento según el modelo entrenado.
    """
)

col_a, col_b, col_c = st.columns(3)

with col_a:
    edad_input = st.slider("Edad", 18, 70, 35)
    ingreso_input = st.number_input("Ingreso mensual (MXN)", 5000, 100000, 25000, step=1000)
    num_tarjetas_input = st.slider("Número de tarjetas de crédito", 0, 10, 2)

with col_b:
    gasto_vivienda_input = st.number_input("Gasto en vivienda (MXN)", 0, 80000, 8000, step=500)
    gasto_alimentacion_input = st.number_input("Gasto en alimentación (MXN)", 0, 40000, 5000, step=500)
    gasto_transporte_input = st.number_input("Gasto en transporte (MXN)", 0, 20000, 2000, step=500)

with col_c:
    gasto_otros_input = st.number_input("Otros gastos (MXN)", 0, 40000, 4000, step=500)
    deuda_tc_input = st.number_input("Deuda en tarjeta de crédito (MXN)", 0, 150000, 15000, step=1000)
    deuda_personal_input = st.number_input("Deuda en créditos personales (MXN)", 0, 200000, 10000, step=1000)

fondo_emergencia_input = st.checkbox("Tiene fondo de emergencia", value=True)

# Cálculo aproximado del score de ahorro
gasto_total_input = (
    gasto_vivienda_input
    + gasto_alimentacion_input
    + gasto_transporte_input
    + gasto_otros_input
)

if ingreso_input > 0:
    score_ahorro_input = 1 - (gasto_total_input / ingreso_input)
else:
    score_ahorro_input = 0.0

score_ahorro_input = float(np.clip(score_ahorro_input, 0, 1))

st.write(f"**Score de ahorro estimado:** {score_ahorro_input:.2f}")


# ==============================
# 5. Cálculo de la predicción
# ==============================

if st.button("Calcular riesgo de sobreendeudamiento"):
    input_row = pd.DataFrame([{
        "edad": edad_input,
        "ingreso_mensual": ingreso_input,
        "gasto_vivienda": gasto_vivienda_input,
        "gasto_alimentacion": gasto_alimentacion_input,
        "gasto_transporte": gasto_transporte_input,
        "gasto_otros": gasto_otros_input,
        "deuda_tarjeta_credito": deuda_tc_input,
        "deuda_personal": deuda_personal_input,
        "score_ahorro": score_ahorro_input,
        "tiene_fondo_emergencia": int(fondo_emergencia_input),
        "num_tarjetas": num_tarjetas_input,
    }])

    proba = model.predict_proba(input_row)[0][1]  # probabilidad de clase 1 (alto riesgo)
    pred = model.predict(input_row)[0]

    st.subheader("Resultado de la predicción")
    st.write(f"**Probabilidad de alto riesgo:** {proba*100:.1f}%")

    if pred == 1:
        st.error("⚠️ Alto riesgo de sobreendeudamiento.")
        st.write(
            "El modelo sugiere un riesgo elevado. "
            "Podrías considerar reducir deudas, ajustar gastos y fortalecer tu fondo de emergencia."
        )
    else:
        st.success("✅ Bajo riesgo de sobreendeudamiento.")
        st.write(
            "El patrón actual de ingresos, gastos y deudas parece sostenible, "
            "aunque siempre es recomendable mantener un buen nivel de ahorro."
        )
