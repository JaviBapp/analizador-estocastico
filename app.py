import streamlit as st
import cv2
import numpy as np
from PIL import Image
from io import BytesIO

st.set_page_config(page_title="Analizador Estocástico", page_icon="📈", layout="wide")

st.title("📈 Analizador de ondas estocásticas")
st.caption("DAX / US100 · 15 minutos · 1 hora · 4 horas")

st.warning(
    "Herramienta experimental. Analiza visualmente las curvas de las capturas; "
    "no lee cotizaciones en directo ni garantiza señales. No operes únicamente con este resultado."
)

mercado = st.selectbox("Mercado", ["US100", "DAX"])

st.markdown(
    "**Indicadores esperados:** panel superior = 5,3,3 (azul y naranja); "
    "panel inferior = 21,3,3 (azul y amarillo)."
)

with st.expander("Ajustes de detección de los paneles", expanded=False):
    st.write(
        "Los valores iniciales están ajustados a las capturas verticales de XTB "
        "que hemos utilizado. Si la imagen tiene otro diseño o zoom, habrá que reajustarlos."
    )
    fast_top = st.slider("Inicio panel 5,3,3 (% altura)", 40, 75, 53)
    fast_bottom = st.slider("Final panel 5,3,3 (% altura)", fast_top + 5, 85, 71)
    slow_top = st.slider("Inicio panel 21,3,3 (% altura)", fast_bottom, 85, 71)
    slow_bottom = st.slider("Final panel 21,3,3 (% altura)", slow_top + 5, 98, 88)
    x_end = st.slider("Final zona de gráfico (% anchura; excluye escala derecha)", 60, 100, 84)

def decode_image(upload):
    raw = np.frombuffer(upload.getvalue(), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)

def color_mask(hsv, color):
    if color == "blue":
        ranges = [(np.array([88, 45, 45]), np.array([137, 255, 255]))]
    elif color == "orange":
        ranges = [(np.array([4, 75, 65]), np.array([22, 255, 255]))]
    else:  # yellow
        ranges = [(np.array([22, 65, 75]), np.array([43, 255, 255]))]

    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for low, high in ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, low, high))
    return mask

def trace_curve(panel_bgr, color):
    hsv = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2HSV)
    mask = color_mask(hsv, color)
    h, w = mask.shape
    x_limit = max(1, int(w * (x_end / 100)))
    step = max(1, w // 260)

    xs, ys = [], []
    previous_y = None

    for x in range(0, x_limit, step):
        candidates = np.where(mask[:, x] > 0)[0]
        if len(candidates) == 0:
            continue

        # Evita saltos a otros elementos del mismo color: sigue el trazo más cercano.
        if previous_y is None:
            y = float(np.median(candidates))
        else:
            distances = np.abs(candidates - previous_y)
            nearest = candidates[distances <= max(12, int(h * 0.10))]
            if len(nearest) == 0:
                continue
            y = float(np.median(nearest))

        xs.append(x)
        ys.append(y)
        previous_y = y

    if len(xs) < 8:
        return None

    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    # Convierte coordenada vertical en valor estocástico aproximado (0-100).
    values = 100.0 * (1.0 - ys / max(1, h - 1))
    values = np.clip(values, 0, 100)
    return xs, values, h, w

def summarize_trace(trace):
    if trace is None:
        return None

    xs, vals, h, w = trace
    span = max(1.0, xs[-1] - xs[0])
    # Usa el tramo final de la curva para estimar la dirección reciente.
    cutoff = xs[-1] - span * 0.28
    recent = xs >= cutoff
    rx, rv = xs[recent], vals[recent]

    if len(rv) < 5:
        return None

    slope = float(np.polyfit(rx, rv, 1)[0])
    delta = float(rv[-1] - rv[0])

    if delta >= 5:
        direction = "Subiendo"
    elif delta <= -5:
        direction = "Bajando"
    else:
        direction = "Lateral"

    current = float(np.median(vals[-min(3, len(vals)):]))
    if current >= 80:
        zone = "Sobrecompra (80–100)"
    elif current <= 20:
        zone = "Sobreventa (0–20)"
    else:
        zone = "Zona intermedia (20–80)"

    coverage = len(xs) / max(1, int(w / max(1, w // 260)))
    confidence = "Media" if len(xs) >= 25 and coverage > 0.25 else "Baja"

    return {
        "direction": direction,
        "value": current,
        "zone": zone,
        "delta": delta,
        "confidence": confidence,
        "xs": xs,
        "values": vals,
    }

def detect_cross(trace_a, trace_b):
    if trace_a is None or trace_b is None:
        return "No detectable"

    xa, va, _, _ = trace_a
    xb, vb, _, _ = trace_b

    left = max(xa[0], xb[0])
    right = min(xa[-1], xb[-1])
    if right <= left:
        return "No detectable"

    grid = np.linspace(left, right, 100)
    a = np.interp(grid, xa, va)
    b = np.interp(grid, xb, vb)
    diff = a - b

    # Suavizado corto para reducir falsos cruces por píxeles aislados.
    kernel = np.ones(5) / 5
    smooth = np.convolve(diff, kernel, mode="same")
    signs = np.sign(smooth)
    changes = np.where(signs[1:] * signs[:-1] < 0)[0]

    if len(changes) == 0:
        return "Sin cruce reciente"

    last = int(changes[-1])
    if last >= 85:
        return "Cruce muy reciente"
    if last >= 70:
        return "Cruce reciente"
    return "Cruce anterior"

def analyze_panel(image, top_pct, bottom_pct, first_color, second_color):
    h = image.shape[0]
    y1 = int(h * top_pct / 100)
    y2 = int(h * bottom_pct / 100)
    panel = image[y1:y2, :]
    if panel.size == 0 or y2 <= y1:
        return None

    first = trace_curve(panel, first_color)
    second = trace_curve(panel, second_color)
    return {
        "first_trace": first,
        "second_trace": second,
        "first": summarize_trace(first),
        "second": summarize_trace(second),
        "cross": detect_cross(first, second),
    }

def direction_word(result):
    return result["direction"] if result else "No detectada"

def show_indicator(title, data, first_name, second_name):
    st.markdown(f"**{title}**")
    c1, c2 = st.columns(2)
    for col, label, key in [
        (c1, first_name, "first"),
        (c2, second_name, "second"),
    ]:
        with col:
            st.write(label)
            r = data[key]
            if r is None:
                st.error("No se ha podido detectar la curva.")
            else:
                st.write(f"Dirección: **{r['direction']}**")
                st.write(f"Valor visual aprox.: **{r['value']:.0f}/100**")
                st.write(f"Zona: {r['zone']}")
                st.write(f"Confianza: {r['confidence']}")
    st.write(f"Cruce entre líneas: **{data['cross']}**")

def combined_reading(results):
    directions = []
    for item in results.values():
        for key in ("first", "second"):
            r = item[key] if item else None
            if r:
                directions.append(r["direction"])

    if len(directions) < 4:
        return "No hay suficientes curvas detectadas para una lectura conjunta."

    up = directions.count("Subiendo")
    down = directions.count("Bajando")
    lateral = directions.count("Lateral")

    if up >= 5:
        return "Predominio ascendente en las curvas detectadas."
    if down >= 5:
        return "Predominio descendente en las curvas detectadas."
    if up >= 3 and down >= 3:
        return "Señales enfrentadas: unas curvas suben y otras bajan."
    if lateral >= 4:
        return "Predomina el movimiento lateral."
    return "Lectura mixta: no hay una dirección suficientemente dominante."

uploads = {}
for timeframe in ["15 minutos", "1 hora", "4 horas"]:
    st.divider()
    uploads[timeframe] = st.file_uploader(
        f"Captura XTB de {timeframe}",
        type=["png", "jpg", "jpeg"],
        key=f"upload_{timeframe}",
    )

if st.button("Analizar capturas", type="primary"):
    if not all(uploads.values()):
        st.error("Sube las tres capturas antes de analizar.")
    else:
        all_results = {}
        for timeframe in ["4 horas", "1 hora", "15 minutos"]:
            image = decode_image(uploads[timeframe])
            if image is None:
                st.error(f"No se pudo abrir la captura de {timeframe}.")
                continue

            fast = analyze_panel(image, fast_top, fast_bottom, "blue", "orange")
            slow = analyze_panel(image, slow_top, slow_bottom, "blue", "yellow")
            all_results[timeframe] = {"fast": fast, "slow": slow}

            with st.expander(f"Resultado: {timeframe}", expanded=True):
                st.image(
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                    caption=f"Captura original · {timeframe}",
                    use_container_width=True,
                )
                if fast is None or slow is None:
                    st.error("No se han podido localizar los paneles. Revisa los ajustes.")
                    continue
                show_indicator("Estocástico 5,3,3", fast, "Línea azul", "Línea naranja")
                st.divider()
                show_indicator("Estocástico 21,3,3", slow, "Línea azul", "Línea amarilla")

        if len(all_results) == 3:
            st.divider()
            st.subheader("Lectura conjunta de las tres temporalidades")
            for timeframe in ["4 horas", "1 hora", "15 minutos"]:
                item = all_results[timeframe]
                st.write(
                    f"**{timeframe}:** 5,3,3 = "
                    f"{direction_word(item['fast']['first'])} / "
                    f"{direction_word(item['fast']['second'])}; "
                    f"21,3,3 = "
                    f"{direction_word(item['slow']['first'])} / "
                    f"{direction_word(item['slow']['second'])}."
                )
            st.info(combined_reading({
                tf: {
                    "first": result["fast"]["first"],
                    "second": result["fast"]["second"],
                }
                for tf, result in all_results.items()
            }))

            st.warning(
                "Esta versión estima valores y cruces a partir de píxeles. "
                "La zona 20/80 y los cruces pueden fallar por colores, zoom, "
                "compresión o posición de los paneles. Aún no calcula entradas, "
                "stops ni objetivos de precio."
            )

st.divider()
st.caption(
    "Analizador experimental de capturas estáticas. No está conectado a XTB "
    "y no sustituye una comprobación manual."
)
