import os

import altair as alt
import joblib
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Configuracion de la pagina
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediccion de Precios de Vivienda - California",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCALER_PATH = os.path.join(BASE_DIR, "min_max_scaler_new.joblib")
MODEL_PATH = os.path.join(BASE_DIR, "poly3_model.pkl")

FEATURE_COLUMNS = ["MedInc", "AveRooms", "AveBedrms", "AveOccup", "Latitude"]

FEATURE_META = {
    "MedInc": {
        "label": "Ingreso medio del bloque",
        "unit": "decenas de miles USD",
        "help": "Ingreso medio de los hogares del bloque censal. 3.5 equivale a $35,000 USD anuales.",
        "step": 0.1,
        "fmt": "%.2f",
    },
    "AveRooms": {
        "label": "Habitaciones por hogar",
        "unit": "promedio",
        "help": "Numero medio de habitaciones (incluye salas) por vivienda del bloque.",
        "step": 0.1,
        "fmt": "%.2f",
    },
    "AveBedrms": {
        "label": "Dormitorios por hogar",
        "unit": "promedio",
        "help": "Numero medio de dormitorios por vivienda del bloque.",
        "step": 0.05,
        "fmt": "%.2f",
    },
    "AveOccup": {
        "label": "Ocupantes por hogar",
        "unit": "promedio",
        "help": "Numero medio de personas por vivienda del bloque.",
        "step": 0.1,
        "fmt": "%.2f",
    },
    "Latitude": {
        "label": "Latitud",
        "unit": "grados norte",
        "help": "California abarca de 32.55 (San Diego) a 41.95 (frontera con Oregon).",
        "step": 0.01,
        "fmt": "%.2f",
    },
}

# Rangos comodos para los sliders: el dataset tiene colas extremas (AveOccup
# llega a 1243) que harian el control inutilizable. El rango real de
# entrenamiento se valida aparte y se avisa si la entrada se sale de el.
SLIDER_BOUNDS = {
    "MedInc": (0.5, 15.0),
    "AveRooms": (1.0, 15.0),
    "AveBedrms": (0.5, 4.0),
    "AveOccup": (0.7, 10.0),
    "Latitude": (32.55, 41.95),
}

PRESETS = {
    "Personalizado": None,
    "Bloque urbano medio (Los Angeles)": {
        "MedInc": 3.90, "AveRooms": 5.20, "AveBedrms": 1.05, "AveOccup": 3.00, "Latitude": 34.05,
    },
    "Suburbio acomodado (Bay Area)": {
        "MedInc": 8.50, "AveRooms": 7.20, "AveBedrms": 1.05, "AveOccup": 2.60, "Latitude": 37.45,
    },
    "Zona rural del norte": {
        "MedInc": 2.60, "AveRooms": 5.60, "AveBedrms": 1.10, "AveOccup": 2.70, "Latitude": 40.60,
    },
    "Bloque de bajos ingresos": {
        "MedInc": 1.60, "AveRooms": 4.10, "AveBedrms": 1.10, "AveOccup": 4.20, "Latitude": 33.95,
    },
}

DEFAULTS = PRESETS["Bloque urbano medio (Los Angeles)"]

# El target de California Housing esta censurado en 5.00001 (= $500,001)
TARGET_CAP = 5.00001


@st.cache_resource
def load_artifacts():
    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)
    return scaler, model


scaler, model = load_artifacts()
TRAIN_RANGES = dict(zip(FEATURE_COLUMNS, zip(scaler.data_min_, scaler.data_max_)))


def predict_many(frame):
    scaled = pd.DataFrame(scaler.transform(frame[FEATURE_COLUMNS]), columns=FEATURE_COLUMNS)
    return model.predict(scaled)


def predict_one(values):
    frame = pd.DataFrame({c: [values[c]] for c in FEATURE_COLUMNS})
    return float(predict_many(frame)[0])


# ----------------------------------------------------------------------------
# Estilos
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .block-container { padding-top: 2.2rem; max-width: 1180px; }

      .hero {
        background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 55%, #0ea5e9 100%);
        border-radius: 18px;
        padding: 1.9rem 2.1rem;
        color: #ffffff;
        box-shadow: 0 12px 30px -14px rgba(30, 58, 138, .65);
      }
      .hero h1 { font-size: 1.95rem; font-weight: 700; margin: 0 0 .35rem 0; letter-spacing: -.02em; }
      .hero p  { margin: 0; opacity: .92; font-size: .98rem; line-height: 1.55; max-width: 62ch; }
      .chips { margin-top: 1rem; display: flex; flex-wrap: wrap; gap: .45rem; }
      .chip {
        background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
        padding: .26rem .7rem; border-radius: 999px; font-size: .76rem; font-weight: 500;
      }

      .card {
        background: #ffffff; border: 1px solid #e6e9f0; border-radius: 16px;
        padding: 1.35rem 1.5rem; box-shadow: 0 2px 10px -6px rgba(15,23,42,.18);
      }
      .card.accent {
        background: linear-gradient(160deg, #ffffff 0%, #eff6ff 100%);
        border-color: #bfdbfe;
      }
      .card h3 {
        margin: 0 0 .85rem 0; font-size: .76rem; font-weight: 700; letter-spacing: .09em;
        text-transform: uppercase; color: #64748b;
      }

      .price { font-size: 3.1rem; font-weight: 750; color: #1e3a8a; line-height: 1.05; letter-spacing: -.03em; }
      .price-sub { color: #64748b; font-size: .9rem; margin-top: .35rem; }

      .gauge-track {
        position: relative; height: 12px; border-radius: 999px; margin: 1.1rem 0 .35rem 0;
        background: linear-gradient(90deg, #bbf7d0 0%, #fde68a 45%, #fca5a5 100%);
      }
      .gauge-pin {
        position: absolute; top: -5px; width: 5px; height: 22px; border-radius: 3px;
        background: #0f172a; box-shadow: 0 0 0 2px #ffffff;
      }
      .gauge-scale { display: flex; justify-content: space-between; color: #94a3b8; font-size: .74rem; }

      .kv { display: flex; justify-content: space-between; gap: 1rem; padding: .45rem 0; border-bottom: 1px dashed #e6e9f0; }
      .kv:last-child { border-bottom: none; }
      .kv-name { color: #64748b; font-size: .87rem; }
      .kv-val { font-weight: 650; color: #0f172a; font-variant-numeric: tabular-nums; }

      div[data-testid="stMetricValue"] { font-size: 1.5rem; }
      section[data-testid="stSidebar"] { border-right: 1px solid #e6e9f0; }
      footer, #MainMenu { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Sidebar: entradas
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Caracteristicas del bloque")
    st.caption("Ajusta los valores y la estimacion se recalcula al instante.")

    preset_name = st.selectbox("Perfil de referencia", list(PRESETS.keys()))
    preset = PRESETS[preset_name]

    if preset is not None and st.session_state.get("_preset") != preset_name:
        for key, value in preset.items():
            st.session_state["in_" + key] = value
    st.session_state["_preset"] = preset_name

    st.divider()

    values = {}
    for col in FEATURE_COLUMNS:
        meta = FEATURE_META[col]
        low, high = SLIDER_BOUNDS[col]
        st.session_state.setdefault("in_" + col, DEFAULTS[col])
        values[col] = st.slider(
            meta["label"] + "  ·  " + meta["unit"],
            min_value=float(low),
            max_value=float(high),
            step=float(meta["step"]),
            format=meta["fmt"],
            help=meta["help"],
            key="in_" + col,
        )

    st.divider()
    with st.expander("Rangos vistos en entrenamiento"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Minimo": [round(TRAIN_RANGES[c][0], 2) for c in FEATURE_COLUMNS],
                    "Maximo": [round(TRAIN_RANGES[c][1], 2) for c in FEATURE_COLUMNS],
                },
                index=FEATURE_COLUMNS,
            ),
            width="stretch",
        )

# ----------------------------------------------------------------------------
# Encabezado
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>🏠 Prediccion de precios de vivienda en California</h1>
      <p>Estimacion del valor mediano de una vivienda a partir de las caracteristicas
      socioeconomicas de su bloque censal, usando una regresion polinomial de grado 3
      entrenada sobre el dataset <em>California Housing</em>.</p>
      <div class="chips">
        <span class="chip">PolynomialFeatures grado 3</span>
        <span class="chip">LinearRegression</span>
        <span class="chip">MinMaxScaler</span>
        <span class="chip">5 variables predictoras</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

# ----------------------------------------------------------------------------
# Prediccion en vivo
# ----------------------------------------------------------------------------
raw_pred = predict_one(values)
price = max(raw_pred, 0.0) * 100_000

out_of_range = []
for col in FEATURE_COLUMNS:
    low, high = TRAIN_RANGES[col]
    if not (low <= values[col] <= high):
        out_of_range.append((col, values[col], low, high))

tab_pred, tab_sens, tab_detail, tab_about = st.tabs(
    ["Estimacion", "Sensibilidad", "Detalle tecnico", "Sobre el modelo"]
)

with tab_pred:
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        pin = min(max(price / 500_000, 0.0), 1.0) * 100
        st.markdown(
            '<div class="card accent">'
            "<h3>Valor estimado de la vivienda</h3>"
            '<div class="price">${:,.0f}</div>'
            '<div class="price-sub">Valor mediano del bloque · salida cruda del modelo: {:.4f}</div>'
            '<div class="gauge-track"><div class="gauge-pin" style="left: calc({:.1f}% - 2.5px);"></div></div>'
            '<div class="gauge-scale"><span>$0</span><span>$250k</span><span>$500k+</span></div>'
            "</div>".format(price, raw_pred, pin),
            unsafe_allow_html=True,
        )
        st.write("")

        if raw_pred < 0:
            st.error(
                "El modelo devolvio un valor negativo ({:.3f}). Una regresion polinomial "
                "de grado 3 no acota su salida y con esta combinacion de entradas extrapola "
                "fuera de lo razonable. Se muestra $0 como piso.".format(raw_pred)
            )
        elif raw_pred >= TARGET_CAP:
            st.warning(
                "La estimacion alcanza el techo del dataset: el target original esta censurado "
                "en $500,001, asi que el modelo no puede distinguir por encima de esa cifra."
            )

        if out_of_range:
            detalle = "\n".join(
                "- **{}** = {:.2f}, fuera de [{:.2f}, {:.2f}]".format(
                    FEATURE_META[c]["label"], v, lo, hi
                )
                for c, v, lo, hi in out_of_range
            )
            st.warning(
                "Valores fuera del rango de entrenamiento; la prediccion es menos confiable:\n\n" + detalle
            )

    with right:
        filas = "".join(
            '<div class="kv"><span class="kv-name">{}</span><span class="kv-val">{:,.2f}</span></div>'.format(
                FEATURE_META[c]["label"], values[c]
            )
            for c in FEATURE_COLUMNS
        )
        st.markdown(
            '<div class="card"><h3>Entradas actuales</h3>' + filas + "</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        ingreso_anual = values["MedInc"] * 10_000
        ratio = price / ingreso_anual if ingreso_anual else 0.0
        c1, c2 = st.columns(2)
        c1.metric("Ingreso medio anual", "${:,.0f}".format(ingreso_anual))
        c2.metric(
            "Precio / ingreso",
            "{:.1f}x".format(ratio),
            help="Cuantos anios de ingreso medio cuesta la vivienda.",
        )

with tab_sens:
    st.markdown("#### Como cambia la estimacion al mover una variable")
    st.caption("El resto de variables se mantiene en los valores actuales del panel lateral.")

    objetivo = st.selectbox(
        "Variable a recorrer",
        FEATURE_COLUMNS,
        format_func=lambda c: FEATURE_META[c]["label"],
    )

    low, high = SLIDER_BOUNDS[objetivo]
    n = 120
    barrido = pd.DataFrame({c: [values[c]] * n for c in FEATURE_COLUMNS})
    barrido[objetivo] = [low + (high - low) * i / (n - 1) for i in range(n)]
    barrido["Precio estimado"] = [max(p, 0.0) * 100_000 for p in predict_many(barrido)]

    eje_x = alt.X(
        objetivo + ":Q",
        title="{} ({})".format(FEATURE_META[objetivo]["label"], FEATURE_META[objetivo]["unit"]),
        scale=alt.Scale(zero=False),
    )
    linea = (
        alt.Chart(barrido)
        .mark_line(color="#2563eb", strokeWidth=2.5)
        .encode(
            x=eje_x,
            y=alt.Y("Precio estimado:Q", title="Precio estimado (USD)", axis=alt.Axis(format="$,.0f")),
            tooltip=[
                alt.Tooltip(objetivo + ":Q", format=".2f"),
                alt.Tooltip("Precio estimado:Q", format="$,.0f"),
            ],
        )
    )
    punto = (
        alt.Chart(pd.DataFrame({objetivo: [values[objetivo]], "Precio estimado": [price]}))
        .mark_point(color="#dc2626", size=150, filled=True)
        .encode(x=eje_x, y="Precio estimado:Q")
    )
    st.altair_chart((linea + punto).properties(height=380).interactive(), width="stretch")

    st.info(
        "El punto rojo marca la configuracion actual. Las curvas muy pronunciadas en los "
        "extremos son el efecto tipico de un polinomio de grado 3 extrapolando."
    )

with tab_detail:
    frame = pd.DataFrame({c: [values[c]] for c in FEATURE_COLUMNS})
    escalado = pd.DataFrame(scaler.transform(frame), columns=FEATURE_COLUMNS)

    st.markdown("#### Entradas originales")
    st.dataframe(frame, width="stretch", hide_index=True)

    st.markdown("#### Entradas escaladas (lo que realmente recibe el modelo)")
    st.dataframe(escalado.round(6), width="stretch", hide_index=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Salida cruda", "{:.4f}".format(raw_pred))
    c2.metric("Escala", "x100,000 USD")
    c3.metric(
        "Terminos polinomiales",
        model.named_steps["polynomialfeatures"].n_output_features_,
    )

    st.markdown("#### Pipeline")
    st.code(repr(model), language="text")

with tab_about:
    st.markdown(
        """
#### Variables del modelo

| Variable | Significado |
|---|---|
| `MedInc` | Ingreso medio de los hogares del bloque, en decenas de miles de USD |
| `AveRooms` | Numero medio de habitaciones por vivienda |
| `AveBedrms` | Numero medio de dormitorios por vivienda |
| `AveOccup` | Numero medio de ocupantes por vivienda |
| `Latitude` | Latitud del bloque censal |

`Longitude`, `HouseAge` y `Population` se descartaron durante el analisis exploratorio.

#### Como se construyo

1. Split train/test 70/30 con `random_state=42`.
2. `MinMaxScaler` ajustado **solo** sobre el conjunto de entrenamiento.
3. `PolynomialFeatures(degree=3)` + `LinearRegression` dentro de un `Pipeline`.
4. Serializacion con `joblib`.

#### Limitaciones

- El target original esta **censurado en $500,001**: el modelo nunca aprendio a
  distinguir viviendas por encima de esa cifra.
- Un polinomio de grado 3 **extrapola mal**. Fuera de los rangos de entrenamiento
  puede producir valores absurdos, incluso negativos.
- El dataset proviene del censo de 1990; los precios no reflejan el mercado actual.
        """
    )

st.divider()
st.caption(
    "Pipeline PolynomialFeatures(grado 3) + LinearRegression sobre California Housing "
    "(scikit-learn), con features escaladas mediante MinMaxScaler."
)
