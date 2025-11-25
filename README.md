
# 💸 Proyecto Final – Analizador de Riesgo de Sobreendeudamiento

Este proyecto forma parte del **Programa de Ciencia de Datos (Proyecto Final)** y consiste en desarrollar una solución analítica completa usando un **dataset sintético de finanzas personales** y una aplicación interactiva en **Streamlit**.

---

## 📌 Objetivo del Proyecto

El objetivo es **predecir el riesgo de sobreendeudamiento** en individuos a partir de variables financieras como:

- ingreso mensual  
- gastos por categoría  
- nivel de deuda  
- score de ahorro  
- número de tarjetas de crédito  
- existencia de fondo de emergencia  

---

## 📂 Contenido del Repositorio

| Archivo | Descripción |
|---|---|
| `Proyecto_Final_CD_HugoTrejo.ipynb` | Notebook con generación del dataset, EDA y entrenamiento del modelo |
| `finanzas_personales_5000.csv` | Dataset sintético de 5,000 registros |
| `streamlit_app.py` | Aplicación interactiva con dashboard y modelo ML integrado |
| `modelo_riesgo.pkl` | Modelo Random Forest entrenado |

---

## 🧠 Dataset

### ✅ Características generales

- **Total de registros:** 5,000 (cumple requisito ≥ 3,000)
- **Fuente:** Datos sintéticos generados para uso académico
- **Tipo de análisis:** Clasificación binaria (0 = bajo riesgo, 1 = alto riesgo)

### 📌 Variables principales

#### Demográficas
- `edad`

#### Ingresos
- `ingreso_mensual`

#### Gastos
- `gasto_vivienda`  
- `gasto_alimentacion`  
- `gasto_transporte`  
- `gasto_otros`

#### Deuda
- `deuda_tarjeta_credito`  
- `deuda_personal`

#### Comportamiento financiero
- `score_ahorro`  
- `tiene_fondo_emergencia`  
- `num_tarjetas`

#### Variable objetivo
- `riesgo_sobreendeudamiento`

---

## 🚀 Aplicación en Streamlit

La app incluye:

✅ Pantalla de inicio con descripción del problema  
✅ Dashboard con KPIs financieros  
✅ Mínimo **3 visualizaciones** (histogramas, barras, dispersión)  
✅ Predicción usando **Random ForestClassifier**  
✅ Interactividad con sliders y campos de entrada  

---

## ▶️ Cómo ejecutar la aplicación

### 1️⃣ Instalar dependencias

Si usas `requirements.txt`:

```bash
pip install -r requirements.txt
```

O instala manualmente:

```bash
pip install streamlit scikit-learn pandas numpy matplotlib
```

### 2️⃣ Ejecutar Streamlit

```bash
streamlit run streamlit_app.py
```

La aplicación se abrirá en:

```
http://localhost:8501
```

---

## 🤖 Modelo de Machine Learning

- **Tipo:** Clasificación — RandomForestClassifier  
- **Accuracy obtenido:** ~0.77  
- **Top 5 variables más importantes:**

1. `score_ahorro`  
2. `deuda_tarjeta_credito`  
3. `deuda_personal`  
4. `ingreso_mensual`  
5. `gasto_vivienda`  

---

## 👤 Autor

**Hugo Trejo**  
GitHub: [https://github.com/hutrejo](https://github.com/hutrejo)

---

## 🛑 Nota Legal

Este proyecto utiliza datos **100% sintéticos** y no representa información real de personas.  
Uso exclusivamente académico.
