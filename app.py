import streamlit as st
import cv2
import numpy as np

st.set_page_config(page_title="Analizador DAX / NASDAQ 100", page_icon="📈", layout="wide")
st.title("📈 Analizador técnico DAX / NASDAQ 100")
st.caption("Informe conjunto · 4 horas y 1 hora para niveles · 15 minutos para el momento de entrada")

st.warning(
    "Versión experimental basada en capturas. No está conectada a XTB ni recibe precios en directo. "
    "Comprueba siempre los niveles en el gráfico y no operes solo por la señal."
)

market = st.selectbox("Mercado", ["DAX", "NASDAQ 100"])
target = 20.0 if market == "DAX" else 40.0
st.write(f"Objetivo orientativo configurado: **{target:.0f} puntos** (no garantizado).")

st.markdown("""
**Configuración prevista**
- Bollinger: 20 periodos, desviación 2 (bandas azules y media naranja).
- EMA 8 amarilla · EMA 30 blanca · EMA 200 roja.
- Estocástico 5,3,3 (azul/naranja) y 21,3,3 (azul/amarillo).
- Mismos parámetros en 15 minutos, 1 hora y 4 horas.
""")

st.info(
    "Para convertir los soportes y resistencias detectados en coordenadas de imagen a precios, "
    "introduce los dos valores extremos visibles en la escala derecha de cada captura. "
    "Usa el precio del borde superior e inferior del área de velas, no los valores de los estocásticos."
)

def number_input_pair(tf, key):
    c1, c2 = st.columns(2)
    with c1:
        top = st.number_input(
            f"{tf}: precio en la parte superior de la escala",
            value=0.0, step=1.0, format="%.2f", key=f"{key}_top"
        )
    with c2:
        bottom = st.number_input(
            f"{tf}: precio en la parte inferior de la escala",
            value=0.0, step=1.0, format="%.2f", key=f"{key}_bottom"
        )
    return top, bottom

uploads = {}
calibration = {}
for tf, key in [("4 horas", "h4"), ("1 hora", "h1"), ("15 minutos", "m15")]:
    with st.expander(f"Captura de {tf}", expanded=(tf == "4 horas")):
        uploads[tf] = st.file_uploader(
            f"Sube la captura de {tf}", type=["png", "jpg", "jpeg"], key=f"file_{key}"
        )
        calibration[tf] = number_input_pair(tf, key)

def decode(upload):
    raw = np.frombuffer(upload.getvalue(), np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)

def color_mask(hsv, color):
    if color == "blue":
        ranges = [(np.array([88, 45, 45]), np.array([137, 255, 255]))]
    elif color == "orange":
        ranges = [(np.array([4, 75, 65]), np.array([22, 255, 255]))]
    elif color == "yellow":
        ranges = [(np.array([22, 65, 75]), np.array([43, 255, 255]))]
    else:
        ranges = []
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
    return mask

def trace_curve(panel, color):
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    mask = color_mask(hsv, color)
    h, w = mask.shape
    xlim = int(w * 0.84)
    step = max(1, w // 260)
    xs, ys, prev = [], [], None
    for x in range(0, xlim, step):
        cand = np.where(mask[:, x] > 0)[0]
        if len(cand) == 0:
            continue
        if prev is None:
            y = float(np.median(cand))
        else:
            near = cand[np.abs(cand - prev) <= max(12, int(h * 0.10))]
            if len(near) == 0:
                continue
            y = float(np.median(near))
        xs.append(x); ys.append(y); prev = y
    if len(xs) < 8:
        return None
    vals = 100 * (1 - np.asarray(ys, float) / max(1, h - 1))
    return np.asarray(xs, float), np.clip(vals, 0, 100)

def summarize(trace):
    if trace is None:
        return None
    x, v = trace
    cutoff = x[-1] - max(1, (x[-1] - x[0]) * 0.28)
    recent = v[x >= cutoff]
    if len(recent) < 4:
        return None
    delta = float(recent[-1] - recent[0])
    direction = "Subiendo" if delta >= 5 else "Bajando" if delta <= -5 else "Lateral"
    value = float(np.median(v[-min(3, len(v)):]))
    zone = "Sobrecompra" if value >= 80 else "Sobreventa" if value <= 20 else "Intermedia"
    return {"direction": direction, "value": value, "zone": zone}

def cross_status(a, b):
    if a is None or b is None:
        return "No detectado"
    xa, va = a; xb, vb = b
    left, right = max(xa[0], xb[0]), min(xa[-1], xb[-1])
    if right <= left:
        return "No detectable"
    grid = np.linspace(left, right, 100)
    diff = np.interp(grid, xa, va) - np.interp(grid, xb, vb)
    sm = np.convolve(diff, np.ones(5)/5, mode="same")
    changes = np.where(np.sign(sm[1:]) * np.sign(sm[:-1]) < 0)[0]
    if not len(changes):
        return "Sin cruce detectado"
    return "Cruce reciente" if changes[-1] >= 82 else "Cruce anterior"

def analyze_stoch(img):
    h = img.shape[0]
    # Posiciones aproximadas para capturas verticales XTB.
    fast_panel = img[int(h*.535):int(h*.705), :]
    slow_panel = img[int(h*.705):int(h*.875), :]
    fast_b = trace_curve(fast_panel, "blue")
    fast_o = trace_curve(fast_panel, "orange")
    slow_b = trace_curve(slow_panel, "blue")
    slow_y = trace_curve(slow_panel, "yellow")
    return {
        "5,3,3 azul": summarize(fast_b),
        "5,3,3 naranja": summarize(fast_o),
        "5,3,3 cruce": cross_status(fast_b, fast_o),
        "21,3,3 azul": summarize(slow_b),
        "21,3,3 amarilla": summarize(slow_y),
        "21,3,3 cruce": cross_status(slow_b, slow_y),
    }

def candle_levels(img, top_price, bottom_price):
    h, w = img.shape[:2]
    # Área aproximada de velas de la plantilla vertical XTB.
    y1, y2 = int(h*.115), int(h*.535)
    x1, x2 = int(w*.015), int(w*.84)
    crop = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Cuerpos/mechas verdes y rojos; se excluyen líneas de medias por tamaño/forma
    # mediante componentes conectados y se agrupan los extremos verticales.
    green = cv2.inRange(hsv, np.array([35, 55, 45]), np.array([95, 255, 255]))
    red1 = cv2.inRange(hsv, np.array([0, 65, 55]), np.array([12, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([168, 65, 55]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(green, cv2.bitwise_or(red1, red2))
    kernel = np.ones((2, 1), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    count, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)

    candle_x = []
    candle_y = []
    for i in range(1, count):
        x, y, cw, ch, area = stats[i]
        if area >= 3 and cw <= 12 and ch >= 3 and ch <= int(crop.shape[0]*.22):
            candle_x.append(float(cents[i][0]))
            candle_y.append((float(y), float(y+ch)))

    if len(candle_x) < 8:
        return None, "No se han podido separar suficientes velas de la imagen."

    # Pivotes aproximados por columnas: máximos/mínimos locales en grupos de velas.
    bins = np.linspace(0, crop.shape[1], 45)
    highs, lows = [], []
    for left, right in zip(bins[:-1], bins[1:]):
        ys = [p for x, yr in zip(candle_x, candle_y) if left <= x < right for p in yr]
        if ys:
            highs.append(min(ys))
            lows.append(max(ys))

    if len(highs) < 5:
        return None, "No hay suficientes puntos para estimar niveles."

    # Un nivel necesita repetición/proximidad de varios pivotes.
    def clusters(values, reverse=False):
        vals = sorted(values)
        groups = []
        tolerance = max(3.0, crop.shape[0] * .012)
        for val in vals:
            if not groups or abs(val - np.mean(groups[-1])) > tolerance:
                groups.append([val])
            else:
                groups[-1].append(val)
        selected = [float(np.mean(g)) for g in groups if len(g) >= 2]
        return selected

    resistance_y = clusters(highs)
    support_y = clusters(lows)
    if top_price <= bottom_price:
        return None, "Comprueba los precios superior e inferior: el superior debe ser mayor."

    def y_to_price(y):
        full_y = y1 + y
        return top_price - ((full_y - y1) / max(1, y2-y1)) * (top_price-bottom_price)

    # Los extremos de precio están en la parte alta/baja del área de velas.
    resistances = sorted([y_to_price(y) for y in resistance_y if y < crop.shape[0]*.65], reverse=True)
    supports = sorted([y_to_price(y) for y in support_y if y > crop.shape[0]*.35])

    def dedupe(vals, gap):
        out = []
        for v in vals:
            if all(abs(v-u) > gap for u in out):
                out.append(v)
        return out[:3]

    gap = max((top_price-bottom_price)*.012, 1.0)
    return {
        "resistances": dedupe(resistances, gap),
        "supports": dedupe(supports, gap),
        "candles_found": len(candle_x)
    }, None

def fmt_level(values):
    if not values:
        return "No se ha podido estimar un nivel fiable."
    return " · ".join(f"{v:,.1f}" for v in values)

def direction_summary(stoch):
    vals = [stoch[k]["direction"] for k in ["5,3,3 azul", "5,3,3 naranja", "21,3,3 azul", "21,3,3 amarilla"] if stoch[k]]
    if len(vals) < 4:
        return "Lectura incompleta: no se detectaron las cuatro curvas."
    ups, downs = vals.count("Subiendo"), vals.count("Bajando")
    if ups >= 3: return "Predominio ascendente de los estocásticos."
    if downs >= 3: return "Predominio descendente de los estocásticos."
    return "Lecturas mixtas: esperar confirmación."

if st.button("Generar informe conjunto", type="primary"):
    if not all(uploads.values()):
        st.error("Sube las tres capturas.")
    elif any(calibration[tf][0] <= calibration[tf][1] for tf in calibration):
        st.error("En cada temporalidad, el precio superior debe ser mayor que el inferior.")
    else:
        analyses = {}
        levels = {}
        for tf in ["4 horas", "1 hora", "15 minutos"]:
            img = decode(uploads[tf])
            if img is None:
                st.error(f"No se pudo leer la captura de {tf}.")
                continue
            analyses[tf] = analyze_stoch(img)
            levels[tf], err = candle_levels(img, *calibration[tf])
            if err:
                levels[tf] = {"error": err}

        if len(analyses) == 3:
            st.subheader("1. Soportes y resistencias")
            st.caption("Los niveles se estiman principalmente con 4 horas y 1 hora; 15 minutos sirve como referencia de corto plazo.")
            cols = st.columns(3)
            for col, tf in zip(cols, ["4 horas", "1 hora", "15 minutos"]):
                with col:
                    st.markdown(f"**{tf}**")
                    lv = levels.get(tf) or {}
                    if "error" in lv:
                        st.warning(lv["error"])
                    else:
                        st.write("Resistencias:")
                        st.write(fmt_level(lv.get("resistances", [])))
                        st.write("Soportes:")
                        st.write(fmt_level(lv.get("supports", [])))
                        st.caption("Niveles aproximados por visión artificial; compruébalos en XTB.")

            st.subheader("2. Estocásticos")
            for tf in ["4 horas", "1 hora", "15 minutos"]:
                st.markdown(f"**{tf}**")
                stoch = analyses[tf]
                c1, c2 = st.columns(2)
                with c1:
                    for k in ["5,3,3 azul", "5,3,3 naranja", "21,3,3 azul", "21,3,3 amarilla"]:
                        r = stoch[k]
                        if r:
                            st.write(f"{k}: {r['direction']} · {r['value']:.0f}/100 · {r['zone']}")
                        else:
                            st.write(f"{k}: no detectada")
                with c2:
                    st.write(f"Cruce 5,3,3: {stoch['5,3,3 cruce']}")
                    st.write(f"Cruce 21,3,3: {stoch['21,3,3 cruce']}")
                    st.write(direction_summary(stoch))

            st.subheader("3. Lectura conjunta")
            st.write("**Contexto principal:** niveles de 4 horas y 1 hora; no se deben tratar como precios exactos hasta validar la calibración.")
            st.write("**Momento de entrada:** la lectura de 15 minutos se muestra como apoyo, no como señal automática.")
            st.write(f"**Objetivo de referencia:** {target:.0f} puntos en {market}.")
            st.warning(
                "Esta versión todavía no interpreta de forma fiable las velas para confirmar rupturas, "
                "ni extrae automáticamente EMA 8/30/200 o Bollinger. Tampoco calcula una entrada, stop "
                "o probabilidad de alcanzar el objetivo. Los niveles de soporte/resistencia son "
                "estimaciones visuales y requieren validación manual."
            )

st.divider()
st.caption("No se muestran las capturas originales en el informe. La aplicación analiza imágenes estáticas; no es una fuente de cotizaciones en directo.")
