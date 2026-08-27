# App de Predicción - California Housing

Aplicación en Streamlit que estima el valor mediano de una vivienda en California
usando el modelo de regresión polinomial (grado 3) entrenado en el notebook
`CaliforniaHousingDataset.ipynb`.

## Contenido

- `app.py` — código de la aplicación Streamlit.
- `poly3_model.pkl` — modelo entrenado (Pipeline: PolynomialFeatures grado 3 + LinearRegression).
- `min_max_scaler_new.joblib` — scaler (MinMaxScaler) usado para escalar las features de entrada.
- `requirements.txt` — dependencias necesarias.

## Cómo ejecutarla localmente

1. Crea un entorno virtual (opcional pero recomendado):

   ```bash
   python -m venv venv
   source venv/bin/activate  # En Windows: venv\Scripts\activate
   ```

2. Instala las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

3. Ejecuta la app:

   ```bash
   streamlit run app.py
   ```

4. Se abrirá automáticamente en tu navegador en `http://localhost:8501`.

## Features requeridas por el modelo

El modelo espera exactamente estas 5 columnas, en este orden:

| Columna     | Descripción                                         | Rango observado en entrenamiento |
|-------------|------------------------------------------------------|-----------------------------------|
| MedInc      | Ingreso medio del bloque (decenas de miles de USD)   | ~0.5 – 15.0                       |
| AveRooms    | Promedio de habitaciones por hogar                   | ~0.9 – 141.9                      |
| AveBedrms   | Promedio de dormitorios por hogar                    | ~0.3 – 25.6                       |
| AveOccup    | Promedio de ocupantes por hogar                      | ~0.7 – 1243.3                     |
| Latitude    | Latitud                                              | ~32.55 – 41.95                    |

Nota: el modelo original fue entrenado descartando `Longitude`, `HouseAge` y
`Population` del dataset original de California Housing.

## Notas importantes

- Se fijó `scikit-learn==1.6.1` en `requirements.txt` porque es la versión con la
  que se serializaron el modelo y el scaler; usar otra versión puede generar
  advertencias de compatibilidad o resultados inconsistentes.
- La salida del modelo está en cientos de miles de USD (como en el dataset
  original, donde `MedHouseVal` se expresa en unidades de $100,000), por lo que
  la app multiplica el resultado por 100,000 para mostrar el precio final.
