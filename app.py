import streamlit as st
import pandas as pd
import joblib
import os

# ----------------------------------------------------------------------------
# Configuración de la página
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Predicción de Precios de Vivienda - California",
    page_icon="🏠",
    layout="centered",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCALER_PATH = os.path.join(BASE_DIR, "min_max_scaler_new.joblib")
MODEL_PATH = os.path.join(BASE_DIR, "poly3_model.pkl")


@st.cache_resource
def load_artifacts():
    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)
    return scaler, model


scaler, model = load_artifacts()

# Columnas y rangos observados durante el entrenamiento (del MinMaxScaler)
FEATURE_COLUMNS = ["MedInc", "AveRooms", "AveBedrms", "AveOccup", "Latitude"]
FEATURE_RANGES = dict(zip(FEATURE_COLUMNS, zip(scaler.data_min_, scaler.data_max_)))

# ----------------------------------------------------------------------------
# Encabezado
# ----------------------------------------------------------------------------
st.title("🏠 Predicción de Precios de Vivienda en California")
st.markdown(
    """
Esta aplicación utiliza un modelo de **Regresión Polinomial (grado 3)** entrenado
sobre el dataset *California Housing* para estimar el valor mediano de una
vivienda a partir de sus características.
"""
)

st.divider()

# ----------------------------------------------------------------------------
# Formulario de entrada
# ----------------------------------------------------------------------------
st.subheader("Ingresa las características de la vivienda")

col1, col2 = st.columns(2)

with col1:
    med_inc = st.number_input(
        "Ingreso medio del bloque (MedInc, en decenas de miles de USD)",
        min_value=0.0,
        max_value=20.0,
        value=3.5,
        step=0.1,
        help="Ingreso medio de los hogares en el bloque censal. Ej: 3.5 equivale a $35,000 USD.",
    )
    ave_rooms = st.number_input(
        "Promedio de habitaciones por hogar (AveRooms)",
        min_value=0.0,
        max_value=50.0,
        value=5.0,
        step=0.1,
    )
    ave_bedrms = st.number_input(
        "Promedio de dormitorios por hogar (AveBedrms)",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
        step=0.1,
    )

with col2:
    ave_occup = st.number_input(
        "Promedio de ocupantes por hogar (AveOccup)",
        min_value=0.0,
        max_value=20.0,
        value=2.5,
        step=0.1,
    )
    latitude = st.number_input(
        "Latitud (Latitude)",
        min_value=32.0,
        max_value=42.0,
        value=34.0,
        step=0.01,
        help="California abarca aproximadamente entre 32.5° y 42.0° de latitud.",
    )

st.divider()

# ----------------------------------------------------------------------------
# Predicción
# ----------------------------------------------------------------------------
if st.button("🔮 Predecir precio", type="primary", use_container_width=True):
    nueva_vivienda = pd.DataFrame(
        {
            "MedInc": [med_inc],
            "AveRooms": [ave_rooms],
            "AveBedrms": [ave_bedrms],
            "AveOccup": [ave_occup],
            "Latitude": [latitude],
        }
    )

    # Aviso si algún valor está fuera del rango observado en entrenamiento
    fuera_de_rango = []
    for col in FEATURE_COLUMNS:
        val = nueva_vivienda[col].iloc[0]
        low, high = FEATURE_RANGES[col]
        if val < low or val > high:
            fuera_de_rango.append(f"**{col}** ({val}) fuera del rango de entrenamiento [{low:.2f}, {high:.2f}]")

    if fuera_de_rango:
        st.warning(
            "⚠️ Algunos valores están fuera del rango visto durante el entrenamiento, "
            "la predicción podría ser menos confiable:\n\n" + "\n".join(f"- {m}" for m in fuera_de_rango)
        )

    try:
        nueva_vivienda_scaled = scaler.transform(nueva_vivienda)
        nueva_vivienda_scaled = pd.DataFrame(nueva_vivienda_scaled, columns=nueva_vivienda.columns)

        pred = model.predict(nueva_vivienda_scaled)[0]
        precio_estimado = pred * 100_000

        st.success("✅ Predicción realizada con éxito")
        st.metric(
            label="Valor estimado de la vivienda",
            value=f"${precio_estimado:,.2f}",
        )

        with st.expander("Ver detalles de la predicción"):
            st.write("**Datos ingresados:**")
            st.dataframe(nueva_vivienda, use_container_width=True)
            st.write("**Datos escalados (entrada real al modelo):**")
            st.dataframe(nueva_vivienda_scaled, use_container_width=True)
            st.write(f"**Salida cruda del modelo (en cientos de miles de USD):** {pred:.4f}")

    except Exception as e:
        st.error(f"Ocurrió un error al generar la predicción: {e}")

st.divider()
st.caption(
    "Modelo: Pipeline de PolynomialFeatures (grado 3) + LinearRegression, "
    "entrenado sobre el dataset California Housing (scikit-learn), con features "
    "escaladas mediante MinMaxScaler."
)
