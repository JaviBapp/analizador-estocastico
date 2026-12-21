import streamlit as st
import numpy as np
import cv2
import pytesseract
import re
from PIL import Image, ImageOps, ImageEnhance
from pytesseract import Output

st.set_page_config(page_title="Analizador 4H", page_icon="📊", layout="wide")
st.title("Analizador técnico 4H")
st.caption("DAX · NASDAQ 100 · Bollinger · Estocástico 10,3,3")

st.warning(
    "Prototipo experimental: analiza píxeles de una captura, no está conectado a XTB "
    "y no garantiza señales ni beneficios. Verifica los resultados antes de operar."
)

mercado = st.selectbox("Mercado", ["DAX", "NASDAQ 100"])
objetivo = 20 if mercado == "DAX" else 40
st.write(f"Objetivo orientativo: **{objetivo} puntos**")
archivo = st.file_uploader("Sube una captura completa de XTB en 4 horas", type=["png", "jpg", "jpeg"])


def parsear_precio(raw):
    """Interpreta formatos españoles como 28.750,0 y 28.500."""
    s = raw.strip().replace(" ", "").replace("O", "0").replace("o", "0")
    s = s.replace("I", "1").replace("l", "1")
    s = re.sub(r"[^0-9.,+-]", "", s)
    if not re.search(r"\d", s):
        return None

    # XTB en español suele mostrar punto de miles y coma decimal.
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        # Una coma seguida de uno o dos dígitos suele ser decimal.
        tail = s.split(",")[-1]
        if len(tail) <= 2:
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "." in s:
        parts = s.split(".")
        # 28.750 normalmente significa 28 750, no 28.750.
        if len(parts) == 2 and len(parts[1]) == 3:
            s = "".join(parts)
        elif len(parts) > 2:
            s = "".join(parts)
    try:
        return float(s)
    except ValueError:
        return None


def leer_eje(img):
    w, h = img.size
    # Eje derecho: se excluye la mayor parte del gráfico.
    crop = img.crop((int(w * 0.82), int(h * 0.08), w, int(h * 0.72)))
    crop = ImageOps.grayscale(crop)
    crop = crop.resize((crop.width * 4, crop.height * 4), Image.Resampling.LANCZOS)

    lecturas = []
    configs = ["--psm 6", "--psm 11", "--psm 12"]
    variantes = [
        crop,
        ImageEnhance.Contrast(crop).enhance(2.0),
        crop.point(lambda p: 255 if p > 145 else 0)
    ]

    for variante in variantes:
        for config in configs:
            data = pytesseract.image_to_data(
                variante, config=config, output_type=Output.DICT
            )
            for i, raw in enumerate(data["text"]):
                conf = float(data["conf"][i])
                if conf < 20:
                    continue
                value = parsear_precio(raw)
                if value is None:
                    continue
                cy = (data["top"][i] + data["height"][i] / 2) / 4
                original_y = int(h * 0.08 + cy)
                lecturas.append({
                    "precio": value,
                    "y": original_y,
                    "texto": raw,
                    "conf": conf
                })

    # Agrupa lecturas repetidas en la misma altura y conserva la más fiable.
    lecturas.sort(key=lambda x: x["y"])
    agrupadas = []
    for item in lecturas:
        if agrupadas and abs(item["y"] - agrupadas[-1]["y"]) <= 9:
            if item["conf"] > agrupadas[-1]["conf"]:
                agrupadas[-1] = item
        else:
            agrupadas.append(item)

    # Quita precios manifiestamente fuera del rango habitual de índices.
    agrupadas = [p for p in agrupadas if p["precio"] > 100]
    return agrupadas


def calibrar(puntos):
    if len(puntos) < 2:
        return None, "No se han reconocido al menos dos precios del eje."

    # Busca pares de puntos con precios distintos y alturas distintas.
    pares = []
    for i in range(len(puntos)):
        for j in range(i + 1, len(puntos)):
            a, b = puntos[i], puntos[j]
            dy = b["y"] - a["y"]
            dp = b["precio"] - a["precio"]
            if abs(dy) >= 20 and abs(dp) >= 1:
                slope = dp / dy
                pares.append((a, b, slope))

    if not pares:
        return None, "Los números reconocidos no permiten construir una escala."

    # Elige la pendiente mediana para reducir el efecto de una lectura OCR errónea.
    slopes = np.array([p[2] for p in pares])
    mediana = float(np.median(slopes))
    candidatos = [p for p in pares if abs(p[2] - mediana) <= max(abs(mediana) * 0.2, 0.0001)]
    if not candidatos:
        return None, "Las lecturas del eje son inconsistentes."

    a, b, _ = candidatos[len(candidatos) // 2]
    slope = (b["precio"] - a["precio"]) / (b["y"] - a["y"])
    intercept = a["precio"] - slope * a["y"]
    return (slope, intercept), None


def precio_y(y, escala):
    m, c = escala
    return m * y + c


def detectar_velas(img):
    """Estimación visual experimental de velas verdes/rojas mediante color."""
    arr = np.array(img.convert("RGB"))
    h, w, _ = arr.shape

    # Zona de precio: se excluyen eje derecho y panel del estocástico.
    x0, x1 = int(w * 0.02), int(w * 0.82)
    y0, y1 = int(h * 0.11), int(h * 0.67)
    roi = arr[y0:y1, x0:x1]

    r = roi[:, :, 0].astype(int)
    g = roi[:, :, 1].astype(int)
    b = roi[:, :, 2].astype(int)

    green = (g > r * 1.25) & (g > b * 1.12) & (g > 65)
    red = (r > g * 1.25) & (r > b * 1.10) & (r > 75)

    candles = []
    for mask, color in [(green, "alcista"), (red, "bajista")]:
        active = np.where(mask.sum(axis=0) >= 2)[0]
        if len(active) == 0:
            continue

        groups = []
        for x in active:
            if not groups or x - groups[-1][-1] > 2:
                groups.append([int(x)])
            else:
                groups[-1].append(int(x))

        for group in groups:
            if len(group) > 18:
                continue
            xs = group
            sub = mask[:, xs]
            ys = np.where(sub.any(axis=1))[0]
            if len(ys) < 4:
                continue

            row_width = sub.sum(axis=1)
            max_width = max(1, int(row_width.max()))
            body_rows = np.where(row_width >= max(2, max_width * 0.55))[0]
            if len(body_rows) >= 2:
                body_top = int(body_rows.min())
                body_bottom = int(body_rows.max())
                body_size = body_bottom - body_top
            else:
                body_top = int(ys.min())
                body_bottom = int(ys.max())
                body_size = 0

            candles.append({
                "x": x0 + int(np.mean(xs)),
                "high_y": y0 + int(ys.min()),
                "low_y": y0 + int(ys.max()),
                "body_top_y": y0 + body_top,
                "body_bottom_y": y0 + body_bottom,
                "body_size": body_size,
                "color": color
            })

    candles.sort(key=lambda c: c["x"])
    # Quita duplicados cercanos que pueden surgir por agrupación de colores.
    clean = []
    for c in candles:
        if clean and abs(c["x"] - clean[-1]["x"]) <= 3:
            continue
        clean.append(c)
    return clean


def patrones(candles):
    found = []
    if not candles:
        return ["No se han podido separar velas con suficiente claridad."]

    recent = candles[-12:]
    for i, c in enumerate(recent):
        total = max(1, c["low_y"] - c["high_y"])
        body = max(1, c["body_size"])
        upper = max(0, c["body_top_y"] - c["high_y"])
        lower = max(0, c["low_y"] - c["body_bottom_y"])

        if lower > body * 1.8 and upper < body * 1.2:
            found.append("Posible martillo / vela con rechazo inferior")
        if upper > body * 1.8 and lower < body * 1.2:
            found.append("Posible estrella fugaz / rechazo superior")
        if body / total > 0.75:
            found.append("Vela de cuerpo amplio (posible impulso)")

    if len(recent) >= 3:
        last3 = recent[-3:]
        if all(c["color"] == "alcista" for c in last3):
            found.append("Tres velas alcistas consecutivas")
        if all(c["color"] == "bajista" for c in last3):
            found.append("Tres velas bajistas consecutivas")

    return list(dict.fromkeys(found)) or [
        "No se ha identificado un patrón claro entre los patrones básicos."
    ]


if archivo:
    img = Image.open(archivo).convert("RGB")
    st.subheader("Informe de " + mercado)

    with st.spinner("Leyendo números y examinando velas..."):
        puntos = leer_eje(img)
        escala, error = calibrar(puntos)
        velas = detectar_velas(img)
        encontrados = patrones(velas)

    st.markdown("### 1. Precios reconocidos")
    if puntos:
        for p in puntos:
            st.write(
                f"**{p['precio']:,.2f}** · altura {p['y']} px "
                f"· lectura {p['conf']:.0f}%"
            )
    else:
        st.error("No he podido reconocer los números del eje derecho.")

    st.markdown("### 2. Escala de precios")
    if escala:
        st.success("Escala matemática reconstruida.")
        st.write(
            "El programa puede estimar el precio correspondiente a una altura "
            "del gráfico. La precisión depende de que las lecturas OCR sean correctas."
        )
    else:
        st.warning(error + " No mostraré precios inventados.")

    st.markdown("### 3. Velas detectadas")
    st.write(f"Se han separado aproximadamente **{len(velas)}** velas.")
    if velas:
        st.write(
            "Colores detectados: "
            f"{sum(c['color']=='alcista' for c in velas)} alcistas y "
            f"{sum(c['color']=='bajista' for c in velas)} bajistas."
        )

    st.markdown("### 4. Patrones visuales candidatos")
    for p in encontrados:
        st.write("• " + p)
    st.caption(
        "La detección de patrones en capturas es aproximada: el algoritmo puede "
        "confundir mechas, cuerpos e indicadores. Confirma los patrones en XTB."
    )

    st.markdown("### 5. Bollinger y estocástico")
    st.write(
        "Comprueba la posición del precio respecto a las bandas y la dirección "
        "del estocástico 10,3,3. Esta versión todavía no extrae con precisión "
        "sus líneas ni sus valores desde la imagen."
    )

    st.markdown("### 6. Decisión")
    st.error(
        "ESPERAR CONFIRMACIÓN. Esta versión no genera una señal automática "
        "de entrada ni un stop fiable."
    )
    st.write(f"Objetivo de referencia: {objetivo} puntos. No está garantizado.")
else:
    st.info("Selecciona el mercado y sube una captura de 4 horas.")

st.divider()
st.caption(
    "Horarios previstos: DAX 08:00 y 12:00 · NASDAQ 100 16:00 y 20:00. "
    "La aplicación analiza la captura subida; no ejecuta operaciones."
)

