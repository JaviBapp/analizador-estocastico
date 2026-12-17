import streamlit as st
import cv2
import numpy as np
from PIL import Image
from io import BytesIO

st.set_page_config(
    page_title="Analizador Estocástico",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Analizador de ondas estocásticas")
st.caption("DAX y US100 · 15 minutos · 1 hora · 4 horas")

st.warning(
    "Versión experimental: la detección de colores y pendientes es aproximada. "
    "No utilices sus resultados como señales de trading sin comprobarlos."
)

mercado = st.selectbox("Selecciona el mercado", ["US100", "DAX"])

st.markdown("""
**Configuración esperada de las capturas:**
- Estocástico superior: 5,3,3 (azul y naranja).
- Estocástico inferior: 21,3,3 (azul y amarillo).
- Ignora las líneas horizontales dibujadas manualmente.
""")

def cargar_imagen(archivo):
    datos = np.frombuffer(archivo.getvalue(), np.uint8)
    imagen = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    return imagen

def detectar_curva(imagen, color):
    hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)

    rangos = {
        "azul": [
            (np.array([85, 45, 50]), np.array([135, 255, 255]))
        ],
        "naranja": [
            (np.array([5, 65, 65]), np.array([25, 255, 255]))
        ],
        "amarillo": [
            (np.array([20, 65, 80]), np.array([40, 255, 255]))
        ]
    }

    mascara = np.zeros(hsv.shape[:2], dtype=np.uint8)

    for inferior, superior in rangos[color]:
        mascara |= cv2.inRange(hsv, inferior, superior)

    alto, ancho = mascara.shape
    puntos = []

    # Analiza columnas evitando el eje de precios de la derecha.
    limite = int(ancho * 0.88)

    for x in range(0, limite, max(1, ancho // 180)):
        columna = mascara[:, x]
        ys = np.where(columna > 0)[0]

        if len(ys):
            y = int(np.median(ys))
            puntos.append((x, y))

    if len(puntos) < 5:
        return None

    return np.array(puntos, dtype=float)

def analizar_pendiente(puntos):
    if puntos is None or len(puntos) < 5:
        return {
            "direccion": "No detectada",
            "pendiente": None,
            "confianza": "Baja"
        }

    # Usa el tramo final de la curva.
    tramo = puntos[-max(5, int(len(puntos) * 0.35)):]

    x = tramo[:, 0]
    y = tramo[:, 1]

    pendiente = np.polyfit(x, y, 1)[0]

    # En una imagen, menor coordenada Y significa más arriba.
    if pendiente < -0.035:
        direccion = "Subiendo"
    elif pendiente > 0.035:
        direccion = "Bajando"
    else:
        direccion = "Lateral"

    confianza = "Media" if len(puntos) >= 15 else "Baja"

    return {
        "direccion": direccion,
        "pendiente": round(float(pendiente), 4),
        "confianza": confianza
    }

def analizar_panel(imagen, nombre):
    alto, ancho = imagen.shape[:2]

    # Zonas aproximadas para capturas verticales de XTB.
    # Se utiliza la proporción de la imagen para adaptarse al tamaño.
    if nombre == "5,3,3":
        y1 = int(alto * 0.535)
        y2 = int(alto * 0.705)
    else:
        y1 = int(alto * 0.705)
        y2 = int(alto * 0.875)

    panel = imagen[y1:y2, :]

    if panel.size == 0:
        return None, None

    azul = detectar_curva(panel, "azul")

    if nombre == "5,3,3":
        segundo_color = "naranja"
    else:
        segundo_color = "amarillo"

    segunda = detectar_curva(panel, segundo_color)

    return analizar_pendiente(azul), analizar_pendiente(segunda)

def mostrar_resultado(nombre, resultado):
    st.markdown(f"**{nombre}**")

    if resultado is None:
        st.write("No se ha podido analizar.")
        return

    st.write("Dirección:", resultado["direccion"])
    st.write("Confianza:", resultado["confianza"])

def procesar_captura(archivo, temporalidad):
    imagen = cargar_imagen(archivo)

    if imagen is None:
        st.error("No se ha podido abrir esta imagen.")
        return

    st.image(
        cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB),
        caption=f"Captura de {temporalidad}",
        use_container_width=True
    )

    rapido, lento = None, None

    rapido, lento = analizar_panel(imagen, "5,3,3")
    rapido2, lento2 = analizar_panel(imagen, "21,3,3")

    st.subheader(f"Análisis de {temporalidad}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Estocástico 5,3,3")
        mostrar_resultado("Línea azul", rapido)
        mostrar_resultado("Línea naranja", lento)

    with col2:
        st.markdown("### Estocástico 21,3,3")
        mostrar_resultado("Línea azul", rapido2)
        mostrar_resultado("Línea amarilla", lento2)

    resultados = [
        rapido, lento, rapido2, lento2
    ]

    direcciones = [
        r["direccion"] for r in resultados if r is not None
    ]

    if len(direcciones) == 4:
        subiendo = direcciones.count("Subiendo")
        bajando = direcciones.count("Bajando")

        st.markdown("### Lectura conjunta")

        if subiendo >= 3:
            st.success("Predominio de pendientes ascendentes.")
        elif bajando >= 3:
            st.error("Predominio de pendientes descendentes.")
        else:
            st.info("Lecturas mezcladas: no hay una dirección clara.")

    st.caption(
        "La aplicación todavía no interpreta de forma fiable "
        "las zonas 20/80, cruces, velas, EMA ni niveles de entrada."
    )

capturas = {}

for temporalidad in ["15 minutos", "1 hora", "4 horas"]:
    st.divider()
    st.subheader(temporalidad)

    archivo = st.file_uploader(
        f"Sube la captura de {temporalidad}",
        type=["png", "jpg", "jpeg"],
        key=temporalidad
    )

    capturas[temporalidad] = archivo

if st.button("Analizar las tres capturas", type="primary"):
    if not all(capturas.values()):
        st.error("Debes subir las tres capturas.")
    else:
        for temporalidad in ["4 horas", "1 hora", "15 minutos"]:
            with st.expander(
                f"Resultado: {temporalidad}",
                expanded=True
            ):
                procesar_captura(
                    capturas[temporalidad],
                    temporalidad
                )

st.divider()
st.caption(
    "Analizador experimental. No proporciona asesoramiento financiero "
    "ni garantiza resultados."
)
