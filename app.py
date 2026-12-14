import streamlit as st
import cv2
import numpy as np
from PIL import Image
from io import BytesIO

st.set_page_config(page_title="Analizador estocástico XTB", page_icon="📈", layout="wide")

st.title("Analizador estocástico XTB")
st.caption("Lectura experimental de capturas: US100 / DAX · 15 min · 1 h · 4 h")

st.warning(
    "Esta versión mide de forma aproximada las líneas de los estocásticos en las capturas. "
    "No es un sistema automático de trading ni garantiza señales, precios de entrada, stops u objetivos. "
    "Comprueba siempre la lectura en XTB."
)

st.markdown(
    "**Configuración reconocida:** EMA 200 roja · EMA 8 amarilla · "
    "Estocástico 5,3,3 en el panel central · Estocástico 21,3,3 en el panel inferior."
)

market = st.selectbox("Mercado", ["US100", "DAX"])
st.info("Sube las tres capturas del mismo mercado, con el gráfico completo y los dos estocásticos visibles.")

uploads = {}
cols = st.columns(3)
for col, (key, label) in zip(cols, [("15m", "15 minutos"), ("1h", "1 hora"), ("4h", "4 horas")]):
    with col:
        uploads[key] = st.file_uploader(
            f"Captura de {label}",
            type=["png", "jpg", "jpeg"],
            key=f"upload_{key}"
        )

def color_mask(hsv, color):
    # Rangos HSV aproximados, calibrados con las capturas de XTB aportadas.
    if color == "blue":
        ranges = [((88, 65, 65), (130, 255, 255))]
    elif color == "orange":
        ranges = [((4, 85, 75), (29, 255, 255))]
    else:  # yellow
        ranges = [((18, 75, 90), (42, 255, 255))]
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for low, high in ranges:
        mask |= cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
    return mask

def line_points(panel, color):
    hsv = cv2.cvtColor(panel, cv2.COLOR_RGB2HSV)
    mask = color_mask(hsv, color)

    # Elimina componentes muy pequeños y trazos horizontales largos (rejilla/bordes).
    # Quita filas casi completas para evitar que la rejilla horizontal se confunda
    # con las curvas de los indicadores.
    panel_w = panel.shape[1]
    row_counts = np.count_nonzero(mask, axis=1)
    mask[row_counts > panel_w * 0.45, :] = 0

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= 5 and h >= 2 and (w < panel_w * 0.72 or h > 15):
            clean[labels == i] = 255

    points = []
    x_start = int(panel_w * 0.52)
    x_end = int(panel_w * 0.88)
    for x in range(x_start, x_end):
        ys = np.where(clean[:, x] > 0)[0]
        if len(ys):
            points.append((x, float(np.median(ys))))
    return points

def extract_value(panel, color):
    pts = line_points(panel, color)
    if len(pts) < 5:
        return None, None, len(pts)

    # Se usa el último punto detectado y se compara con el valor de unos píxeles antes.
    x_now, y_now = pts[-1]
    prior_candidates = [p for p in pts if p[0] <= x_now - max(5, int(panel.shape[1] * 0.035))]
    if not prior_candidates:
        return None, None, len(pts)
    _, y_prev = prior_candidates[-1]

    # El área útil del panel corresponde aproximadamente a 0–100.
    # Se evita usar el borde exterior para reducir el efecto de los marcos.
    top = panel.shape[0] * 0.035
    bottom = panel.shape[0] * 0.965
    value = float(np.clip(100 * (bottom - y_now) / (bottom - top), 0, 100))
    prev = float(np.clip(100 * (bottom - y_prev) / (bottom - top), 0, 100))
    direction = "subiendo" if value > prev + 2 else "bajando" if value < prev - 2 else "casi plano"
    return value, direction, len(pts)

def analyze_image(upload):
    raw = np.array(Image.open(upload).convert("RGB"))
    h, w = raw.shape[:2]

    # Las capturas aportadas tienen formato vertical XTB. Se escala a una referencia
    # de 691 x 1536 para mantener las zonas de panel aunque cambie la resolución.
    ref_w, ref_h = 691, 1536
    scale_x, scale_y = w / ref_w, h / ref_h

    def crop_ref(y1, y2):
        x1, x2 = int(0 * scale_x), int(580 * scale_x)
        ya, yb = int(y1 * scale_y), int(y2 * scale_y)
        return raw[ya:yb, x1:x2]

    # Límites observados en las capturas de XTB enviadas por el usuario.
    fast_panel = crop_ref(824, 1078)
    slow_panel = crop_ref(1082, 1336)

    fast_blue = extract_value(fast_panel, "blue")
    fast_orange = extract_value(fast_panel, "orange")
    slow_blue = extract_value(slow_panel, "blue")
    slow_yellow = extract_value(slow_panel, "yellow")

    return raw, {
        "5,3,3": {"Azul": fast_blue, "Naranja": fast_orange},
        "21,3,3": {"Azul": slow_blue, "Amarilla": slow_yellow},
    }

def fmt_reading(item):
    value, direction, count = item
    if value is None:
        return "No detectada con suficiente claridad"
    return f"{value:.0f}/100 · {direction}"

def zone(value):
    if value is None:
        return "sin lectura"
    if value >= 80:
        return "zona alta (80–100)"
    if value <= 20:
        return "zona baja (0–20)"
    return "zona intermedia"

def summary_for(tf, readings):
    fast_b = readings["5,3,3"]["Azul"][0]
    fast_o = readings["5,3,3"]["Naranja"][0]
    slow_b = readings["21,3,3"]["Azul"][0]
    slow_y = readings["21,3,3"]["Amarilla"][0]

    available = [v for v in [fast_b, fast_o, slow_b, slow_y] if v is not None]
    if len(available) < 3:
        return "Lectura insuficiente: revisa que ambos paneles estén completos y visibles."

    fast_up = (readings["5,3,3"]["Azul"][1] == "subiendo" and
               readings["5,3,3"]["Naranja"][1] == "subiendo")
    slow_up = (readings["21,3,3"]["Azul"][1] == "subiendo" and
               readings["21,3,3"]["Amarilla"][1] == "subiendo")
    fast_down = (readings["5,3,3"]["Azul"][1] == "bajando" and
                 readings["5,3,3"]["Naranja"][1] == "bajando")
    slow_down = (readings["21,3,3"]["Azul"][1] == "bajando" and
                 readings["21,3,3"]["Amarilla"][1] == "bajando")

    if fast_up and slow_up:
        return "Ambos estocásticos muestran impulso ascendente en el tramo final. Comprueba que el precio confirme; no equivale por sí solo a una entrada."
    if fast_down and slow_down:
        return "Ambos estocásticos muestran impulso descendente en el tramo final. Comprueba que el precio confirme; no equivale por sí solo a una entrada."
    if fast_up and slow_down:
        return "Lecturas contradictorias: el 5,3,3 rebota mientras el 21,3,3 aún cae. Puede ser un rebote dentro de un movimiento mayor; prudencia."
    if fast_down and slow_up:
        return "Lecturas contradictorias: el 5,3,3 gira a la baja mientras el 21,3,3 aún sube. Puede ser una pausa o corrección; prudencia."
    return "Impulso mixto o poco definido. Espera confirmación de las velas y de la temporalidad superior."

if st.button("Analizar capturas", type="primary", use_container_width=True):
    missing = [k for k, v in uploads.items() if v is None]
    if missing:
        st.error("Faltan capturas: " + ", ".join(missing) + ". Sube las tres temporalidades.")
    else:
        results = {}
        for tf in ["4h", "1h", "15m"]:
            img, readings = analyze_image(uploads[tf])
            results[tf] = readings
        st.subheader(f"Lectura de {market}")
        for tf, label in [("4h", "4 horas"), ("1h", "1 hora"), ("15m", "15 minutos")]:
            readings = results[tf]
            with st.expander(label, expanded=True):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Estocástico 5,3,3**")
                    for name, val in readings["5,3,3"].items():
                        st.write(f"{name}: {fmt_reading(val)}")
                        if val[0] is not None:
                            st.caption(zone(val[0]))
                with c2:
                    st.markdown("**Estocástico 21,3,3**")
                    for name, val in readings["21,3,3"].items():
                        st.write(f"{name}: {fmt_reading(val)}")
                        if val[0] is not None:
                            st.caption(zone(val[0]))
                st.info(summary_for(label, readings))
        st.warning(
            "Importante: esta versión experimental solo estima la posición y dirección reciente de las líneas "
            "estocásticas. Todavía no interpreta de forma fiable las velas, las EMA ni los precios del eje. "
            "Por eso no emite entradas, stops ni objetivos en puntos."
        )

with st.expander("Cómo usarlo"):
    st.markdown(
         "1. Selecciona US100 o DAX.\n"
        "2. Sube una captura de 15 minutos, otra de 1 hora y otra de 4 horas.\n"
        "3. Pulsa **Analizar capturas**.\n"
        "4. Compara la lectura con el gráfico original de XTB antes de tomar cualquier decisión."
    )
