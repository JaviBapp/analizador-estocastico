import streamlit as st
import numpy as np
import cv2
import pytesseract
import re
from PIL import Image
from pytesseract import Output

st.set_page_config(
    page_title="Analizador DAX y NASDAQ 4H",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Analizador técnico 4H")
st.caption("DAX · NASDAQ 100 · Bollinger · Estocástico 10,3,3")

st.warning(
    "Prototipo experimental. Analiza capturas, no recibe datos en directo "
    "y no garantiza señales ni beneficios. Comprueba siempre los niveles."
)

mercado = st.selectbox("Mercado", ["DAX", "NASDAQ 100"])

objetivo = 20 if mercado == "DAX" else 40

st.write(f"**Objetivo orientativo: {objetivo} puntos**")
st.write("Temporalidad: 4 horas")
st.write("Indicadores: Bollinger y estocástico 10,3,3")

archivo = st.file_uploader(
    "Sube tu captura completa de XTB",
    type=["png", "jpg", "jpeg"]
)


def numero(texto):
    """Convierte números OCR habituales a formato decimal."""
    texto = texto.strip().replace(" ", "")
    texto = texto.replace("O", "0").replace("o", "0")
    texto = texto.replace("I", "1").replace("l", "1")

    if not re.fullmatch(r"[+-]?\d[\d.,]*", texto):
        return None

    # En los ejes financieros suele haber separadores de miles.
    texto = texto.replace(",", ".")
    partes = texto.split(".")

    if len(partes) > 2:
        texto = "".join(partes[:-1]) + "." + partes[-1]

    try:
        return float(texto)
    except ValueError:
        return None


def leer_eje(imagen):
    """Busca números en el margen derecho de la captura."""
    ancho, alto = imagen.size
    margen = imagen.crop((
        int(ancho * 0.78),
        int(alto * 0.03),
        ancho,
        int(alto * 0.75)
    ))

    gris = cv2.cvtColor(np.array(margen), cv2.COLOR_RGB2GRAY)
    ampliada = cv2.resize(
        gris, None, fx=3, fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    datos = pytesseract.image_to_data(
        ampliada,
        config="--psm 11",
        output_type=Output.DICT
    )

    encontrados = []

    for i, texto in enumerate(datos["text"]):
        valor = numero(texto)
        confianza = float(datos["conf"][i])

        if valor is None or confianza < 35:
            continue

        centro_y = (
            datos["top"][i] + datos["height"][i] / 2
        ) / 3

        posicion_original = int(alto * 0.03 + centro_y)

        encontrados.append({
            "precio": valor,
            "y": posicion_original,
            "confianza": confianza
        })

    # Eliminar lecturas duplicadas muy próximas.
    encontrados.sort(key=lambda x: x["y"])
    limpios = []

    for punto in encontrados:
        if not limpios or abs(
            punto["y"] - limpios[-1]["y"]
        ) > 8:
            limpios.append(punto)

    return limpios


def calibrar_escala(puntos):
    """Ajusta una relación lineal entre altura y precio."""
    if len(puntos) < 2:
        return None

    ys = np.array([p["y"] for p in puntos], dtype=float)
    precios = np.array(
        [p["precio"] for p in puntos], dtype=float
    )

    # La escala de precio debe cambiar de forma monotónica.
    diferencias = np.diff(precios)

    if not (
        np.all(diferencias > 0) or
        np.all(diferencias < 0)
    ):
        return None

    pendiente, origen = np.polyfit(ys, precios, 1)

    if abs(pendiente) < 0.000001:
        return None

    return pendiente, origen


def precio_en_y(y, escala):
    pendiente, origen = escala
    return pendiente * y + origen


def buscar_zonas(imagen, escala):
    """
    Localiza concentraciones horizontales de color en la zona del precio.
    Son candidatos visuales, no soportes/resistencias confirmados.
    """
    arr = np.array(imagen.convert("RGB"))
    alto, ancho, _ = arr.shape

    x0 = int(ancho * 0.08)
    x1 = int(ancho * 0.78)
    y0 = int(alto * 0.05)
    y1 = int(alto * 0.72)

    roi = arr[y0:y1, x0:x1]

    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)

    # Elementos coloreados: velas e indicadores pueden aparecer aquí.
    mascara = cv2.inRange(
        hsv,
        np.array([0, 35, 45]),
        np.array([179, 255, 255])
    )

    puntuacion = mascara.sum(axis=1).astype(float)
    puntuacion = np.convolve(
        puntuacion,
        np.ones(7) / 7,
        mode="same"
    )

    if puntuacion.max() == 0:
        return []

    umbral = np.percentile(puntuacion, 92)
    filas = np.where(puntuacion >= umbral)[0]

    grupos = []

    for fila in filas:
        if not grupos or fila - grupos[-1][-1] > 6:
            grupos.append([int(fila)])
        else:
            grupos[-1].append(int(fila))

    zonas = []

    for grupo in grupos:
        y = y0 + int(np.mean(grupo))
        precio = precio_en_y(y, escala)

        zonas.append({
            "y": y,
            "precio": precio,
            "fuerza_visual": round(
                float(np.mean(puntuacion[grupo])), 1
            )
        })

    return zonas


def detectar_patrones_basicos(imagen):
    """
    La detección real de patrones requiere separar correctamente
    cada vela. Esta versión no inventa patrones a partir de píxeles.
    """
    return [
        "No se puede confirmar la forma de cada vela con fiabilidad "
        "a partir de esta captura."
    ]


if archivo:
    imagen = Image.open(archivo).convert("RGB")

    st.subheader("Análisis de la captura")

    puntos = leer_eje(imagen)

    st.write("### 1. Lectura de precios del eje")

    if puntos:
        for p in puntos:
            st.write(
                f"Precio leído: **{p['precio']}** "
                f"· altura: {p['y']} px "
                f"· confianza OCR: {p['confianza']:.0f}%"
            )
    else:
        st.error("No he podido reconocer números suficientes.")

    escala = calibrar_escala(puntos)

    st.write("### 2. Reconstrucción de la escala")

    if escala is None:
        st.error(
            "No hay dos o más precios válidos y ordenados. "
            "No calcularé precios estimados ni niveles numéricos."
        )
    else:
        st.success(
            "Escala matemática reconstruida a partir de los números leídos."
        )

        zonas = buscar_zonas(imagen, escala)

        st.write("### 3. Zonas visuales candidatas")

        if zonas:
            st.warning(
                "Estas zonas proceden de concentraciones de píxeles coloreados. "
                "No son soportes ni resistencias confirmados: pueden incluir "
                "velas, Bollinger u otros elementos."
            )

            for i, z in enumerate(zonas, 1):
                st.write(
                    f"Zona {i}: precio aproximado "
                    f"**{z['precio']:.2f}**"
                )
        else:
            st.info("No se han localizado zonas visuales.")

    st.write("### 4. Patrones de velas")

    for patron in detectar_patrones_basicos(imagen):
        st.write("• " + patron)

    st.write("### 5. Bollinger y estocástico")

    st.write(
        "La imagen debe revisarse visualmente para comprobar la posición "
        "del precio respecto a las bandas y la dirección de las dos líneas "
        "del estocástico 10,3,3. Esta versión no mide sus valores de forma "
        "automática."
    )

    st.write("### 6. Decisión")

    st.error(
        "ESPERAR CONFIRMACIÓN. Esta versión no genera entradas automáticas "
        "fiables ni calcula un stop validado."
    )

    st.caption(
        "DAX: objetivo orientativo de 20 puntos. "
        "NASDAQ 100: objetivo orientativo de 40 puntos. "
        "No son objetivos garantizados."
    )

else:
    st.info(
        "Selecciona el mercado y sube una captura de 4 horas "
        "para comenzar."
    )

st.divider()
st.caption(
    "Horarios previstos: DAX 08:00 y 12:00 · "
    "NASDAQ 100 16:00 y 20:00. "
    "La captura se prepara cinco minutos antes."
)


