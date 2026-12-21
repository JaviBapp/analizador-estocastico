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
    "Prototipo experimental de lectura de capturas. No está conectado a XTB. "
    "Las señales son hipótesis visuales, no recomendaciones ni garantías."
)

mercado = st.selectbox("Mercado", ["DAX", "NASDAQ 100"])
objetivo = 20 if mercado == "DAX" else 40
st.write(f"Objetivo orientativo: **{objetivo} puntos**")
archivo = st.file_uploader("Sube una captura completa de XTB en 4 horas", type=["png", "jpg", "jpeg"])

def parsear_precio(raw):
    s = raw.strip().replace(" ", "").replace("O", "0").replace("o", "0")
    s = s.replace("I", "1").replace("l", "1")
    s = re.sub(r"[^0-9.,+-]", "", s)
    if not re.search(r"\d", s):
        return None
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        tail = s.split(",")[-1]
        s = s.replace(",", ".") if len(tail) <= 2 else s.replace(",", "")
    elif "." in s:
        parts = s.split(".")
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
    crop = img.crop((int(w * 0.82), int(h * 0.08), w, int(h * 0.72)))
    crop = ImageOps.grayscale(crop)
    crop = crop.resize((crop.width * 4, crop.height * 4), Image.Resampling.LANCZOS)
    lecturas = []
    variantes = [
        crop,
        ImageEnhance.Contrast(crop).enhance(2.0),
        crop.point(lambda p: 255 if p > 145 else 0)
    ]
    for variante in variantes:
        for config in ["--psm 6", "--psm 11", "--psm 12"]:
            data = pytesseract.image_to_data(variante, config=config, output_type=Output.DICT)
            for i, raw in enumerate(data["text"]):
                try:
                    conf = float(data["conf"][i])
                except Exception:
                    conf = 0
                if conf < 20:
                    continue
                value = parsear_precio(raw)
                if value is None or value < 100:
                    continue
                cy = (data["top"][i] + data["height"][i] / 2) / 4
                lecturas.append({
                    "precio": value,
                    "y": int(h * 0.08 + cy),
                    "texto": raw,
                    "conf": conf
                })
    lecturas.sort(key=lambda x: x["y"])
    agrupadas = []
    for item in lecturas:
        if agrupadas and abs(item["y"] - agrupadas[-1]["y"]) <= 9:
            if item["conf"] > agrupadas[-1]["conf"]:
                agrupadas[-1] = item
        else:
            agrupadas.append(item)
    return agrupadas

def calibrar(puntos):
    if len(puntos) < 2:
        return None, "No se han reconocido al menos dos precios."
    pares = []
    for i in range(len(puntos)):
        for j in range(i + 1, len(puntos)):
            a, b = puntos[i], puntos[j]
            dy, dp = b["y"] - a["y"], b["precio"] - a["precio"]
            if abs(dy) >= 20 and abs(dp) >= 1:
                pares.append((a, b, dp / dy))
    if not pares:
        return None, "Las lecturas no permiten construir la escala."
    slopes = np.array([p[2] for p in pares])
    med = float(np.median(slopes))
    validos = [p for p in pares if abs(p[2] - med) <= max(abs(med) * .2, .0001)]
    if not validos:
        return None, "Los números reconocidos son inconsistentes."
    a, b, _ = validos[len(validos)//2]
    m = (b["precio"] - a["precio"]) / (b["y"] - a["y"])
    return (m, a["precio"] - m * a["y"]), None

def precio_y(y, escala):
    return escala[0] * y + escala[1]

def hsv_mask(rgb, kind):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    if kind == "blue":
        return cv2.inRange(hsv, np.array([88, 65, 65]), np.array([135, 255, 255]))
    if kind == "orange":
        return cv2.inRange(hsv, np.array([5, 75, 75]), np.array([28, 255, 255]))
    return None

def trazar_linea(rgb, kind, x_start=0, x_end=None):
    """Extrae una línea coloreada por columnas; devuelve puntos y calidad aproximada."""
    h, w, _ = rgb.shape
    x_end = w if x_end is None else min(w, x_end)
    mask = hsv_mask(rgb, kind)
    crop = mask[:, x_start:x_end]
    # Elimina píxeles aislados y componentes muy pequeños.
    kernel = np.ones((2, 2), np.uint8)
    crop = cv2.morphologyEx(crop, cv2.MORPH_OPEN, kernel)
    points = []
    for xx in range(crop.shape[1]):
        ys = np.where(crop[:, xx] > 0)[0]
        if len(ys):
            points.append((x_start + xx, float(np.median(ys))))
    if len(points) < max(12, int((x_end-x_start)*.06)):
        return [], 0.0
    coverage = len(points) / max(1, x_end-x_start)
    return points, min(1.0, coverage * 2.5)

def line_summary(points, panel_height):
    if len(points) < 8:
        return None
    arr = np.array(points, dtype=float)
    # Suaviza y compara tramos finales para determinar dirección reciente.
    ys = arr[:, 1]
    n = len(ys)
    last = float(np.median(ys[max(0, n-8):]))
    prev = float(np.median(ys[max(0, n-20):max(1, n-8)])) if n > 12 else float(np.median(ys[:max(1,n//2)]))
    # En coordenadas de imagen, menor y significa más arriba.
    delta = prev - last
    direction = "subiendo" if delta > 2 else "bajando" if delta < -2 else "plana"
    return {"y_actual": last, "y_anterior": prev, "direccion": direction,
            "nivel_pct": max(0, min(100, 100 * (1 - last / max(1, panel_height))))}

def extraer_indicadores(img):
    arr = np.array(img.convert("RGB"))
    h, w, _ = arr.shape

    # Disposición aproximada de la captura XTB de referencia:
    # precio ocupa parte superior; estocástico, panel inferior.
    price_y0, price_y1 = int(h*.10), int(h*.72)
    osc_y0, osc_y1 = int(h*.72), int(h*.94)
    price = arr[price_y0:price_y1, int(w*.02):int(w*.82)]
    osc = arr[osc_y0:osc_y1, int(w*.02):int(w*.82)]

    bb_blue, bbq = trazar_linea(price, "blue")
    bb_orange, boq = trazar_linea(price, "orange")
    st_blue, sbq = trazar_linea(osc, "blue")
    st_orange, so_q = trazar_linea(osc, "orange")

    def shift(points, offset):
        return [(x, y + offset) for x, y in points]

    bb_blue = shift(bb_blue, price_y0)
    bb_orange = shift(bb_orange, price_y0)
    st_blue = shift(st_blue, osc_y0)
    st_orange = shift(st_orange, osc_y0)

    return {
        "bb_superior_inferior_candidata": line_summary(bb_blue, price_y1-price_y0),
        "bb_media_candidata": line_summary(bb_orange, price_y1-price_y0),
        "st_azul": line_summary(st_blue, osc_y1-osc_y0),
        "st_naranja": line_summary(st_orange, osc_y1-osc_y0),
        "calidades": {"azul_precio": bbq, "naranja_precio": boq,
                      "azul_estocastico": sbq, "naranja_estocastico": so_q},
        "panel_osc": (osc_y0, osc_y1)
    }

def detectar_velas(img):
    arr = np.array(img.convert("RGB"))
    h, w, _ = arr.shape
    x0, x1 = int(w*.02), int(w*.82)
    y0, y1 = int(h*.11), int(h*.70)
    roi = arr[y0:y1, x0:x1]
    r, g, b = [roi[:,:,i].astype(int) for i in range(3)]
    green = (g > r*1.22) & (g > b*1.10) & (g > 55)
    red = (r > g*1.22) & (r > b*1.08) & (r > 65)
    candles = []
    for mask, color in [(green, "alcista"), (red, "bajista")]:
        active = np.where(mask.sum(axis=0) >= 2)[0]
        groups = []
        for x in active:
            if not groups or x-groups[-1][-1] > 2:
                groups.append([int(x)])
            else:
                groups[-1].append(int(x))
        for group in groups:
            if len(group) > 20:
                continue
            sub = mask[:, group]
            ys = np.where(sub.any(axis=1))[0]
            if len(ys) < 4:
                continue
            widths = sub.sum(axis=1)
            body_rows = np.where(widths >= max(2, widths.max()*.55))[0]
            if len(body_rows) < 2:
                continue
            candles.append({
                "x": x0 + int(np.mean(group)),
                "high": y0 + int(ys.min()),
                "low": y0 + int(ys.max()),
                "body_top": y0 + int(body_rows.min()),
                "body_bottom": y0 + int(body_rows.max()),
                "color": color
            })
    candles.sort(key=lambda c: c["x"])
    unique = []
    for c in candles:
        if not unique or abs(c["x"]-unique[-1]["x"]) > 3:
            unique.append(c)
    return unique

def patrones(candles):
    found = []
    for c in candles[-15:]:
        total = max(1, c["low"] - c["high"])
        body = max(1, c["body_bottom"] - c["body_top"])
        upper = max(0, c["body_top"] - c["high"])
        lower = max(0, c["low"] - c["body_bottom"])
        if lower >= body*1.7 and upper <= body*1.2:
            found.append("Posible martillo / rechazo inferior")
        if upper >= body*1.7 and lower <= body*1.2:
            found.append("Posible estrella fugaz / rechazo superior")
        if body/total > .72:
            found.append("Vela de impulso con cuerpo amplio")
    last = candles[-3:]
    if len(last) == 3 and all(c["color"] == "alcista" for c in last):
        found.append("Tres velas alcistas consecutivas")
    if len(last) == 3 and all(c["color"] == "bajista" for c in last):
        found.append("Tres velas bajistas consecutivas")
    return list(dict.fromkeys(found)) or ["No se ha identificado un patrón básico claro."]

def describir_indicador(nombre, item, quality):
    if item is None or quality < .12:
        return f"{nombre}: no se ha podido aislar la línea con suficiente claridad."
    return f"{nombre}: trazo localizado; dirección visual reciente: **{item['direccion']}**."

if archivo:
    img = Image.open(archivo).convert("RGB")
    with st.spinner("Analizando escala, velas y líneas de indicadores..."):
        precios = leer_eje(img)
        escala, error = calibrar(precios)
        velas = detectar_velas(img)
        patrones_detectados = patrones(velas)
        ind = extraer_indicadores(img)

    st.subheader(f"Informe {mercado} · 4 horas")

    with st.expander("Precios reconocidos en el eje", expanded=False):
        if precios:
            for p in precios:
                st.write(f"{p['precio']:,.2f} · altura {p['y']} px · OCR {p['conf']:.0f}%")
        else:
            st.warning("No se han leído precios suficientes.")

    st.markdown("### 1. Escala de precios")
    if escala:
        st.success("Escala matemática reconstruida.")
    else:
        st.warning(error or "No se ha podido calibrar la escala.")

    st.markdown("### 2. Velas y patrones")
    st.write(f"Velas separadas aproximadamente: **{len(velas)}**")
    if velas:
        st.write(f"Alcistas: {sum(c['color']=='alcista' for c in velas)} · Bajistas: {sum(c['color']=='bajista' for c in velas)}")
    for p in patrones_detectados:
        st.write("• " + p)

    st.markdown("### 3. Bollinger")
    st.write(describir_indicador("Trazo azul en el gráfico de precio", ind["bb_superior_inferior_candidata"], ind["calidades"]["azul_precio"]))
    st.write(describir_indicador("Trazo naranja en el gráfico de precio", ind["bb_media_candidata"], ind["calidades"]["naranja_precio"]))
    st.caption("La captura puede contener dos bandas azules. Esta versión todavía no distingue de forma segura la banda superior de la inferior ni calcula su valor exacto.")

    st.markdown("### 4. Estocástico 10,3,3")
    st.write(describir_indicador("Línea azul", ind["st_azul"], ind["calidades"]["azul_estocastico"]))
    st.write(describir_indicador("Línea naranja", ind["st_naranja"], ind["calidades"]["naranja_estocastico"]))
    if ind["st_azul"] and ind["st_naranja"]:
        a, b = ind["st_azul"], ind["st_naranja"]
        if a["nivel_pct"] < 20 and b["nivel_pct"] < 20:
            st.write("Ambas líneas parecen estar en la zona baja del panel.")
        elif a["nivel_pct"] > 80 and b["nivel_pct"] > 80:
            st.write("Ambas líneas parecen estar en la zona alta del panel.")
        if a["direccion"] == "subiendo" and b["direccion"] == "subiendo":
            st.write("Las dos líneas parecen orientarse al alza.")
        elif a["direccion"] == "bajando" and b["direccion"] == "bajando":
            st.write("Las dos líneas parecen orientarse a la baja.")
    st.caption("La extracción de trazos es aproximada: rejilla, cruces y colores pueden alterar la lectura.")

    st.markdown("### 5. Lectura conjunta")
    st.warning(
        "Todavía no se emite una entrada automática. Para hacerlo con seguridad hay que "
        "validar que las líneas detectadas son realmente Bollinger y estocástico, y no "
        "rejilla, velas u otros elementos. Tampoco se calcula aún un stop fiable."
    )
    st.write(f"Objetivo de referencia: {objetivo} puntos. No está garantizado.")
    st.write("**Decisión de esta versión: ESPERAR CONFIRMACIÓN.**")
else:
    st.info("Selecciona el mercado y sube una captura de 4 horas.")

st.divider()
st.caption("DAX: 08:00 y 12:00 · NASDAQ 100: 16:00 y 20:00. Análisis manual de capturas; no ejecuta operaciones.")

