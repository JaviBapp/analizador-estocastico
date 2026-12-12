import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Analizador Estocástico",
    page_icon="📈",
    layout="wide"
)

st.title("📈 ANALIZADOR ESTOCÁSTICO")
st.caption("DAX y US100 | Análisis visual experimental")

st.info(
    "Cada captura debe contener las velas y, debajo, "
    "los indicadores 5,3,3 y 21,3,3."
)

mercado = st.selectbox("Mercado", ["DAX", "US100"])

def cargar_imagen(archivo):
    imagen = Image.open(archivo).convert("RGB")
    return np.array(imagen)

def analizar_zona_estocastica(imagen, zona):
    alto, ancho, _ = imagen.shape

    y_inicio = int(alto * zona[0])
    y_final = int(alto * zona[1])

    recorte = imagen[y_inicio:y_final, :, :]

    hsv = cv2.cvtColor(recorte, cv2.COLOR_RGB2HSV)

    # Detectar trazos de colores habituales.
    mascara1 = cv2.inRange(
        hsv,
        np.array([0, 60, 80]),
        np.array([12, 255, 255])
    )

    mascara2 = cv2.inRange(
        hsv,
        np.array([13, 60, 80]),
        np.array([40, 255, 255])
    )

    mascara3 = cv2.inRange(
        hsv,
        np.array([41, 50, 70]),
        np.array([95, 255, 255])
    )

    mascara4 = cv2.inRange(
        hsv,
        np.array([96, 50, 70]),
        np.array([135, 255, 255])
    )

    mascara = cv2.bitwise_or(mascara1, mascara2)
    mascara = cv2.bitwise_or(mascara, mascara3)
    mascara = cv2.bitwise_or(mascara, mascara4)

    posiciones = []

    for x in range(ancho):
        columna = mascara[:, x]
        ys = np.where(columna > 0)[0]

        if len(ys) > 0:
            posiciones.append((x, float(np.median(ys))))

    if len(posiciones) < 10:
        return None

    puntos = np.array(posiciones)

    # Agrupar las posiciones en tramos y medir la tendencia.
    ultimo = puntos[-min(30, len(puntos)):]

    pendiente = np.polyfit(
        ultimo[:, 0],
        ultimo[:, 1],
        1
    )[0]

    if pendiente < -0.08:
        direccion = "SUBIENDO"
    elif pendiente > 0.08:
        direccion = "BAJANDO"
    else:
        direccion = "LATERAL"

    return {
        "direccion": direccion,
        "pendiente": round(float(pendiente), 3),
        "puntos_detectados": len(puntos)
    }

def mostrar_resultado(nombre, resultado):
    st.markdown(f"#### {nombre}")

    if resultado is None:
        st.warning(
            "No se han podido identificar suficientes trazos. "
            "Es necesario revisar la captura."
        )
    else:
        st.write("Dirección visual:", resultado["direccion"])
        st.write("Pendiente:", resultado["pendiente"])
        st.write("Puntos detectados:", resultado["puntos_detectados"])

st.subheader("Carga de gráficos")

col1, col2, col3 = st.columns(3)

with col1:
    imagen_15 = st.file_uploader(
        "15 minutos",
        type=["png", "jpg", "jpeg"],
        key="15"
    )

with col2:
    imagen_1h = st.file_uploader(
        "1 hora",
        type=["png", "jpg", "jpeg"],
        key="1h"
    )

with col3:
    imagen_4h = st.file_uploader(
        "4 horas",
        type=["png", "jpg", "jpeg"],
        key="4h"
    )

if st.button("ANALIZAR MERCADO", type="primary"):

    capturas = [
        ("15 MINUTOS", imagen_15),
        ("1 HORA", imagen_1h),
        ("4 HORAS", imagen_4h)
    ]

    if not all(archivo is not None for _, archivo in capturas):
        st.error("Debes subir las tres capturas.")
    else:
        for nombre, archivo in capturas:
            imagen = cargar_imagen(archivo)

            st.divider()
            st.subheader(nombre)

            st.image(imagen, use_container_width=True)

            st.markdown("### Estocástico 5,3,3")
            resultado_rapido = analizar_zona_estocastica(
                imagen, (0.65, 0.82)
            )
            mostrar_resultado("Lectura rápida", resultado_rapido)

            st.markdown("### Estocástico 21,3,3")
            resultado_lento = analizar_zona_estocastica(
                imagen, (0.82, 0.99)
            )
            mostrar_resultado("Lectura de confirmación", resultado_lento)

        st.warning(
            "ANÁLISIS EXPERIMENTAL: la detección de líneas por color "
            "todavía debe calibrarse con capturas reales de XTB. "
            "No utilizar estos resultados para abrir operaciones."
        )

st.caption(
    "Herramienta experimental. No constituye una recomendación "
    "de inversión ni garantiza resultados."
)
