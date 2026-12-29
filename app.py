import streamlit as st
import uuid
import hashlib
from datetime import datetime, date
from io import BytesIO

from PIL import Image, ImageOps
from supabase import create_client

st.set_page_config(
    page_title="Analizador DAX / NASDAQ",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Analizador y entrenamiento DAX / NASDAQ 100")
st.caption("Registro persistente en Supabase: análisis 4H y diario, resultados e historial.")

# -------------------------------------------------------------------
# CONEXIÓN SEGURA A SUPABASE
# Las credenciales se guardan en Streamlit Cloud > Manage app > Secrets.
# Nunca introducirlas en este archivo ni en GitHub.
# -------------------------------------------------------------------
@st.cache_resource
def get_supabase():
    url = st.secrets.get("SUPABASE_URL", "").strip()
    key = st.secrets.get("SUPABASE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError(
            "Faltan SUPABASE_URL o SUPABASE_KEY en Streamlit Cloud > Manage app > Secrets."
        )
    return create_client(url, key)

try:
    supabase = get_supabase()
    # Comprobación real de conexión: consulta pequeña a la tabla.
    supabase.table("analyses").select("id").limit(1).execute()
    CONNECTED = True
    CONNECTION_ERROR = ""
except Exception as exc:
    supabase = None
    CONNECTED = False
    CONNECTION_ERROR = str(exc)

BUCKET = "trading-captures"
RULE_VERSION = "supabase-training-0.9-two-anchor-candle-calibration"

# -------------------------------------------------------------------
# UTILIDADES
# -------------------------------------------------------------------
def image_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def load_image(data: bytes):
    return ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")

def check_image(image):
    # Se aceptan capturas verticales de móvil: no se recortan ni se deforman.
    width, height = image.size
    if width < 300 or height < 300:
        return "La captura tiene una resolución muy baja. Se ha conservado el archivo original."
    return (
        f"Captura completa conservada ({width} × {height} píxeles). "
        "Puedes ampliarla para examinar los detalles."
    )

def upload_image(record_id: str, filename: str, data: bytes) -> str:
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else "png"
    if suffix not in {"png", "jpg", "jpeg", "webp"}:
        suffix = "png"
    path = f"{record_id}.{suffix}"
    content_type = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
    }[suffix]
    supabase.storage.from_(BUCKET).upload(
        path,
        data,
        file_options={"content-type": content_type, "upsert": "false"},
    )
    return path

def get_image_bytes(path: str):
    if not path:
        return None
    try:
        return supabase.storage.from_(BUCKET).download(path)
    except Exception:
        return None

def fetch_rows(section=None, instrument=None, limit=5000):
    query = supabase.table("analyses").select("*")
    if section:
        query = query.eq("section", section)
    if instrument and instrument != "Todos":
        query = query.eq("instrument", instrument)
    result = query.order("created_at", desc=True).limit(limit).execute()
    return result.data or []

def insert_analysis(record):
    supabase.table("analyses").insert(record).execute()

def save_outcome(analysis_id, outcome, reason, missed_points, notes):
    supabase.table("analyses").update({
        "outcome": outcome,
        "outcome_reason": reason or None,
        "missed_points": missed_points,
        "outcome_notes": notes or None,
        "outcome_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }).eq("id", analysis_id).execute()

def delete_analysis(analysis_id):
    # No se muestra una opción de borrado en la interfaz para evitar pérdidas accidentales.
    supabase.table("analyses").delete().eq("id", analysis_id).execute()

def count_outcomes(rows):
    counts = {
        "Objetivo alcanzado": 0,
        "Stop alcanzado": 0,
        "No entrado": 0,
        "Operación fallida": 0,
        "Pendiente": 0,
    }
    for row in rows:
        key = row.get("outcome") or "Pendiente"
        if key in counts:
            counts[key] += 1
    return counts

def display_analysis_card(row):
    outcome = row.get("outcome") or "Pendiente de resultado"
    st.markdown(
        f"**{row.get('market_date')} · {row.get('market_time')} · "
        f"{row.get('instrument')}**"
    )
    st.caption(f"Decisión: {row.get('decision')} · Resultado: {outcome}")
    if row.get("entry_level"):
        st.write(f"Entrada: {row['entry_level']}")
    if row.get("target_points") is not None:
        st.write(f"Objetivo inicial: +{float(row['target_points']):g} puntos")
    elif row.get("section") == "1D":
        st.write("Objetivo: según niveles del gráfico diario (sin objetivo fijo).")
    if row.get("stop_level"):
        st.write(f"Stop: {row['stop_level']}")
    if row.get("reasoning"):
        st.write(row["reasoning"])
    if row.get("outcome_reason"):
        st.caption(f"Motivo: {row['outcome_reason']}")
    if row.get("missed_points") is not None:
        st.caption(f"Distancia que faltó: {float(row['missed_points']):g} puntos")

def get_target(instrument):
    return 20.0 if instrument == "DAX" else 40.0

def section_label(section):
    return "Gráfico 4 horas" if section == "4H" else "Gráfico diario (1D)"


def visual_diagnostics(image, current_price=None, last_candle_low=None):
    """Detecta zonas horizontales aproximadas en velas coloreadas.

    La detección es heurística: solo muestra niveles cuando hay suficientes
    toques/pivotes y nunca inventa precios si no se facilita calibración.
    """
    import numpy as np
    from PIL import ImageDraw

    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    if h < 300 or w < 300:
        return ("LECTURA NO CONCLUYENTE: resolución insuficiente para detectar niveles.", image.copy())

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    blue = (b > 105) & (b > r * 1.22) & (b > g * 1.08)
    orange = (r > 145) & (g > 65) & (r > b * 1.35) & (g > b * 1.12)
    green = (g > 95) & (g > r * 1.25) & (g > b * 1.05)
    red = (r > 125) & (r > g * 1.35) & (r > b * 1.2)

    y0, y1 = int(h * 0.035), int(h * 0.665)
    x0, x1 = int(w * 0.04), int(w * 0.89)
    candle = (green | red)[y0:y1, x0:x1]
    ch, cw = candle.shape
    lines = ["DIAGNÓSTICO VISUAL Y ZONAS DE PRECIO (experimental):"]

    # Lectura visual del estocástico, conservada como orientación no calibrada.
    lower_blue, lower_orange = blue[int(h * 0.68):, :], orange[int(h * 0.68):, :]
    if int(lower_blue.sum()) > max(18, int(w*h*0.00008)) and int(lower_orange.sum()) > max(18, int(w*h*0.00008)):
        def last_trace_height(mask):
            ys, xs = np.where(mask)
            if not len(xs): return None
            near = ys[xs >= xs.max() - max(3, int(w*0.015))]
            return float(np.median(near)) if len(near) else None
        by, oy = last_trace_height(lower_blue), last_trace_height(lower_orange)
        if by is not None and oy is not None:
            lower_h = max(1, h - int(h * 0.68))
            bpos = 100 * (lower_h - by) / lower_h
            opos = 100 * (lower_h - oy) / lower_h
            lines.append(f"Estocástico: posición visual aproximada de los trazos azul {bpos:.0f}/100 y naranja {opos:.0f}/100; no es una lectura numérica calibrada.")
    else:
        lines.append("Estocástico: no se aíslan con seguridad los dos trazos.")

    # Extremos por columna de velas; se agrupan por proximidad vertical para
    # localizar zonas con varios máximos/mínimos coincidentes.
    tops, bottoms = [], []
    for x in range(cw):
        ys = np.flatnonzero(candle[:, x])
        if len(ys) >= 2:
            tops.append((x + x0, int(ys.min()) + y0))
            bottoms.append((x + x0, int(ys.max()) + y0))

    def cluster(points, min_separation=7):
        if not points: return []
        bins = {}
        for x, y in points:
            key = int(round(y / min_separation))
            bins.setdefault(key, []).append((x, y))
        out = []
        for vals in bins.values():
            if len(vals) >= 3:
                out.append({"y": int(round(float(np.median([v[1] for v in vals])))),
                            "touches": len(vals), "xs": [v[0] for v in vals]})
        return out

    resistance_zones = cluster(tops)
    support_zones = cluster(bottoms)

    # Estimación de la altura del último precio usando la última columna con vela.
    active_cols = []
    for x in range(cw):
        col_ys = np.flatnonzero(candle[:, x])
        # Ignora los puntos aislados de la línea horizontal de precio actual.
        if len(col_ys) >= 2 and int(col_ys.max() - col_ys.min()) >= 5:
            active_cols.append(x)
    current_y = None
    if active_cols:
        right = max(active_cols)
        candidates = [x for x in active_cols if x >= right - max(5, int(cw * 0.035))]
        vals = []
        for x in candidates:
            ys = np.flatnonzero(candle[:, x])
            vals.extend((ys.min() + y0, ys.max() + y0))
        if vals: current_y = int(np.median(vals))

    # Niveles más próximos en pantalla al precio estimado.
    supports = sorted([z for z in support_zones if current_y is not None and z["y"] > current_y], key=lambda z: z["y"])[:5]
    resistances = sorted([z for z in resistance_zones if current_y is not None and z["y"] < current_y], key=lambda z: z["y"], reverse=True)[:5]

    # Calibración con dos anclas que el usuario puede leer en su gráfico:
    # (1) precio actual de la etiqueta/línea horizontal y (2) mínimo de la
    # última vela visible, situada a la derecha del panel.
    green_crop = green[y0:y1, x0:x1]
    row_counts = green_crop.sum(axis=1)
    row_xs = [np.flatnonzero(green_crop[i]) for i in range(ch)]
    line_candidates = []
    for i, count in enumerate(row_counts):
        xs_line = row_xs[i]
        if count >= max(10, int(cw * 0.07)) and len(xs_line) and (xs_line.max() - xs_line.min()) >= int(cw * 0.55):
            line_candidates.append((int(count), int(i + y0)))
    detected_current_y = None
    if line_candidates:
        # La línea de precio actual suele ser la línea verde más extendida.
        detected_current_y = max(line_candidates, key=lambda z: z[0])[1]

    detected_low_y = None
    if active_cols:
        right = max(active_cols)
        # Tomar las columnas de la última vela, no las de la escala de precios.
        last_cols = [x for x in active_cols if right - max(3, int(cw * 0.018)) <= x <= right]
        lows = []
        for x in last_cols:
            ys = np.flatnonzero(candle[:, x])
            if len(ys):
                lows.append(int(ys.max() + y0))
        if lows:
            detected_low_y = int(np.median(lows))

    anchor_current_y = detected_current_y if detected_current_y is not None else current_y
    calibrated = (
        current_price is not None and last_candle_low is not None
        and float(current_price) > float(last_candle_low)
        and anchor_current_y is not None and detected_low_y is not None
        and detected_low_y > anchor_current_y
    )

    def price_at(y):
        if not calibrated:
            return None
        return float(current_price) + (int(y) - anchor_current_y) * (
            float(last_candle_low) - float(current_price)
        ) / (detected_low_y - anchor_current_y)

    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    draw.rectangle((x0, y0, x1, y1), outline=(130, 130, 130), width=1)

    # Cuadrícula horizontal con precios interpolados entre las dos anclas.
    grid_count = 8
    for j in range(grid_count + 1):
        gy = int(y0 + (y1 - y0) * j / grid_count)
        draw.line((x0, gy, x1, gy), fill=(115, 115, 115), width=1)
        if calibrated:
            gp = price_at(gy)
            draw.text((x0 + 3, min(y1 - 12, max(y0, gy + 2))),
                      f"{gp:,.2f}", fill=(255, 230, 80),
                      stroke_width=1, stroke_fill=(0, 0, 0))

    if detected_low_y is not None:
        draw.line((x0, detected_low_y, x1, detected_low_y), fill=(70, 220, 255), width=2)
        draw.text((x0 + 5, min(y1 - 14, detected_low_y + 3)), "ANCLA: mínimo última vela", fill=(70, 220, 255), stroke_width=1, stroke_fill=(0, 0, 0))
    if anchor_current_y is not None:
        draw.line((x0, anchor_current_y, x1, anchor_current_y), fill=(255, 220, 0), width=3)
        cp = price_at(anchor_current_y)
        lines.append(f"Precio actual estimado: {cp:,.2f}" if cp is not None
                     else "Precio actual: marca amarilla (falta calibrar la escala).")

    if supports:
        lines.append("SOPORTES (del más cercano hacia abajo):")
        for i, z in enumerate(supports, 1):
            draw.line((x0, z["y"], x1, z["y"]), fill=(30, 210, 120), width=3)
            price = price_at(z["y"])
            label = f"S{i} {price:,.2f}" if price is not None else f"S{i}"
            draw.text((x0 + 5, max(y0, z["y"] - 15)), label,
                      fill=(40, 255, 140), stroke_width=1, stroke_fill=(0, 0, 0))
            lines.append(f"S{i}  {price:,.2f}" if price is not None else f"S{i}  pendiente de calibrar")
    else:
        lines.append("Soportes: no se distinguen niveles fiables en esta captura.")

    if resistances:
        lines.append("RESISTENCIAS (del más cercano hacia arriba):")
        for i, z in enumerate(resistances, 1):
            draw.line((x0, z["y"], x1, z["y"]), fill=(245, 75, 75), width=3)
            price = price_at(z["y"])
            label = f"R{i} {price:,.2f}" if price is not None else f"R{i}"
            draw.text((x0 + 5, max(y0, z["y"] - 15)), label,
                      fill=(255, 115, 115), stroke_width=1, stroke_fill=(0, 0, 0))
            lines.append(f"R{i}  {price:,.2f}" if price is not None else f"R{i}  pendiente de calibrar")
    else:
        lines.append("Resistencias: no se distinguen niveles fiables en esta captura.")

    if not calibrated:
        lines.append("CALIBRACIÓN PENDIENTE: introduce el precio actual de la línea horizontal y el mínimo de la última vela visible. La app debe localizar ambas alturas en la imagen; comprueba que las marcas amarilla y de mínimo coincidan con el gráfico.")
    else:
        lines.append(f"Calibración por dos anclas: precio actual {float(current_price):,.2f} y mínimo de la última vela {float(last_candle_low):,.2f}. La escala se interpola entre ambas alturas detectadas.")
    lines.append("La detección por píxeles puede confundir indicadores, rejillas o colores de interfaz. Si no coincide visualmente con los giros del precio, descarta el nivel. No constituye una señal ni garantiza que el nivel vaya a respetarse.")
    return "\n".join(lines), annotated

# -------------------------------------------------------------------
# ESTADO DE CONEXIÓN
# -------------------------------------------------------------------
with st.sidebar:
    st.header("Configuración")
    st.info("Objetivos iniciales: DAX +20 puntos · NASDAQ 100 +40 puntos.")
    st.caption("Análisis visual experimental: calibra precios con dos anclas: precio actual y mínimo de la última vela visible. Requiere revisión visual.")
    st.caption(
        "Los objetivos no se modificarán automáticamente. Solo se podrán proponer "
        "cambios cuando haya suficientes resultados y se validen."
    )
    st.divider()
    st.markdown("**Almacenamiento**")
    if CONNECTED:
        st.success("Conectado a Supabase. Los registros se guardan en la nube.")
        st.caption("Las capturas se guardan en el bucket privado trading-captures.")
    else:
        st.error("No se ha podido conectar con Supabase.")
        st.caption(
            "Comprueba los Secrets y que la tabla analyses y el bucket trading-captures "
            "existen en el proyecto."
        )

if not CONNECTED:
    st.error("La aplicación se ha detenido para evitar guardar datos en un almacenamiento local temporal.")
    with st.expander("Detalle técnico del error"):
        st.code(CONNECTION_ERROR)
    st.stop()

# -------------------------------------------------------------------
# PESTAÑAS
# -------------------------------------------------------------------
tab_4h, tab_1d, tab_training, tab_stats = st.tabs([
    "📊 Análisis 4 horas",
    "🌙 Análisis diario",
    "🧠 Entrenamiento / historial",
    "📈 Estadísticas",
])

def analysis_section(section):
    title = section_label(section)
    st.subheader(title)
    if section == "4H":
        st.write(
            "Sube una captura del gráfico de 4 horas. Objetivo inicial: "
            "DAX +20 puntos o NASDAQ 100 +40 puntos."
        )
        st.caption(
            "Horarios previstos: DAX 08:00 y 12:00; NASDAQ 100 16:00 y 20:00. "
            "Indica la hora real de la captura."
        )
    else:
        st.write(
            "Sube una captura del gráfico diario. Indica la fecha y hora exactas "
            "a las que se tomó."
        )
        st.caption(
            "La captura representa únicamente la información disponible en ese instante. "
            "No se debe utilizar información posterior para decidir."
        )

    # Bibliotecas de consulta independientes para cada marco temporal.
    if section == "4H":
        with st.expander("📚 Biblioteca completa de análisis 4H", expanded=False):
            st.markdown("""
### 1. Contexto y estructura del mercado
- **Tendencia alcista:** secuencia de máximos y mínimos crecientes (HH/HL). Buscar largos en retrocesos; no comprar automáticamente cualquier vela verde.
- **Tendencia bajista:** máximos y mínimos decrecientes (LH/LL). Buscar cortos en rebotes; no vender automáticamente cualquier vela roja.
- **Rango/lateral:** máximos y mínimos repetidos entre soporte y resistencia. Priorizar extremos del rango y evitar perseguir el precio en el centro.
- **Cambio de carácter (CHoCH):** primera ruptura relevante contra la estructura previa; alerta, no confirmación definitiva.
- **BOS:** ruptura de un máximo/mínimo estructural en la dirección del movimiento; valorar cierre y continuidad.
- Distinguir impulso, retroceso, consolidación, distribución y posible agotamiento. Una ruptura de estructura necesita contexto y cierre, no solo una mecha.

### 2. Soportes, resistencias y niveles
- Marcar zonas, no líneas milimétricas: varios giros, cierres y rechazos cercanos forman una zona.
- Prioridad: máximos/mínimos del día anterior, semana anterior, sesión, rango visible, pivotes y zonas de congestión.
- Un soporte puede convertirse en resistencia tras romperse (y viceversa).
- Cuantos más rechazos independientes y más marcos temporales coincidan, más relevante puede ser la zona; no garantiza que aguante.
- Distinguir ruptura real, barrida de liquidez (mecha que supera el nivel y vuelve), pullback/retest y falsa ruptura.
- Evitar colocar entrada justo delante de una resistencia/soporte cercano que deje poco recorrido hasta el objetivo.

### 3. Velas japonesas y lectura de precio
- **Marubozu / vela amplia:** dominio direccional; revisar si aparece tras movimiento extendido.
- **Doji:** apertura y cierre próximos; equilibrio/indecisión, no señal aislada de giro.
- **Martillo:** cuerpo pequeño y mecha inferior larga tras caída, preferiblemente en soporte; exige confirmación alcista.
- **Hombre colgado:** forma similar tras subida; posible advertencia bajista, necesita confirmación.
- **Martillo invertido:** tras caída puede avisar de intento comprador; confirmar después.
- **Estrella fugaz:** mecha superior larga tras subida y cerca de resistencia; posible rechazo, no basta sola.
- **Envolvente alcista/bajista:** cuerpo actual cubre el cuerpo previo; mayor interés en zona estructural.
- **Harami:** cuerpo pequeño dentro del anterior; pausa/posible giro, requiere ruptura de confirmación.
- **Pin bar / rechazo:** mecha dominante y cierre alejado del extremo rechazado.
- **Estrella de la mañana/tarde:** secuencia de tres velas que puede señalar giro; valorar ubicación y cierres.
- **Tres soldados blancos / tres cuervos negros:** continuidad potencial, pero cuidado con entrada tardía tras extensión.
- **Inside bar:** rango contenido dentro de la vela anterior; compresión, ruptura aún por confirmar.
- Leer siempre cuerpo, mechas, tamaño relativo, cierre, volumen si existe y ubicación. El nombre del patrón no predice por sí solo.

### 4. Patrones chartistas
- **Doble techo/suelo:** dos intentos fallidos en una zona; confirmación al romper el cuello.
- **Triple techo/suelo:** varios rechazos; confirmar con pérdida/ruptura del nivel intermedio.
- **Hombro-cabeza-hombro e invertido:** posible giro al romper la línea clavicular; medir objetivo solo como referencia.
- **Triángulo ascendente/descendente/simétrico:** compresión entre niveles; la dirección no se presupone antes de la ruptura.
- **Bandera y banderín:** pausa tras impulso; buscar ruptura en dirección del impulso, sin anticiparla.
- **Cuña ascendente/descendente:** convergencia; puede anticipar pérdida de impulso, pero no es infalible.
- **Rectángulo/rango:** operar extremos solo con confirmación; ruptura y retesteo son escenarios alternativos.
- **Canal alcista/bajista:** extremos y línea media como referencias dinámicas.
- Los patrones requieren proporciones razonables, contexto y confirmación; evitar forzar figuras en cualquier gráfico.

### 5. Bandas de Bollinger
- Bandas habituales: media móvil de 20 periodos y desviación típica de 2; comprobar configuración real de la captura.
- **Banda central:** referencia dinámica, no soporte/resistencia infalible.
- **Bandas estrechas (squeeze):** volatilidad comprimida; anticipa posible expansión, no indica dirección.
- **Expansión:** aumento de volatilidad; comprobar si acompaña tendencia o movimiento agotado.
- **Caminata por banda:** en tendencia fuerte el precio puede apoyarse repetidamente en una banda; no operar contra ella solo por estar “sobrecomprado”.
- **Rechazo de banda:** valorar cierre de vuelta al interior, vela, estructura y nivel cercano.
- **Cierre fuera de banda:** puede ser continuación o falsa ruptura; esperar contexto/confirmación.
- La distancia entre bandas expresa volatilidad, no objetivo de precio ni señal automática.

### 6. Estocástico (configuración de referencia 10,3,3)
- %K reacciona más rápido; %D suaviza. Confirmar que la captura usa realmente 10,3,3.
- Zonas tradicionales: sobrecompra por encima de 80 y sobreventa por debajo de 20; no son órdenes automáticas.
- Cruce alcista de %K sobre %D: impulso comprador potencial; más útil en retroceso y zona relevante.
- Cruce bajista de %K bajo %D: impulso vendedor potencial; más útil en rebote y resistencia.
- Pendiente, separación, velocidad y duración del giro importan más que un cruce aislado.
- En tendencias fuertes puede permanecer mucho tiempo en extremos; no anticipar giro solo por 80/20.
- **Divergencia alcista:** precio marca mínimo inferior y oscilador mínimo superior; alerta de pérdida de presión bajista.
- **Divergencia bajista:** precio marca máximo superior y oscilador máximo inferior; alerta de pérdida de presión alcista.
- La divergencia puede persistir y fallar; esperar ruptura/confirmación del precio.
- Evitar contar el mismo dato dos veces: sobreventa y cruce alcista no son necesariamente dos pruebas independientes.

### 7. Otros indicadores y herramientas
- **Medias móviles (EMA/SMA 20, 50, 100, 200):** dirección, pendiente, cruces y zonas dinámicas; retrasadas y no soportes garantizados.
- **RSI:** momentum y divergencias; sobrecompra/sobreventa dependen del régimen de tendencia.
- **MACD:** relación entre medias, cruce de línea/señal e histograma; indicador retrasado, confirmar con precio.
- **ADX/DMI:** fuerza de tendencia; ADX alto indica fuerza, no dirección por sí solo.
- **ATR:** volatilidad media; ayuda a dimensionar stop y evitar stops demasiado estrechos. No predice dirección.
- **Volumen:** expansión en ruptura puede aportar confirmación; revisar la calidad del volumen disponible en CFD/índice sintético.
- **VWAP/pivotes/Fibonacci:** referencias auxiliares; no deben imponerse si no coinciden con estructura real.

### 8. Lectura multi-temporal y plan de operación
- Usar 1D para contexto, 4H para estructura y zona, y un marco inferior solo para afinar ejecución si está disponible.
- No mezclar una señal contra tendencia diaria con una continuación 4H sin etiquetar el conflicto.
- Antes de entrar: escenario, nivel de invalidación, stop técnico, objetivo antes del obstáculo, recorrido neto y relación beneficio/riesgo.
- Objetivos de entrenamiento iniciales: **DAX +20 puntos** y **NASDAQ 100 +40 puntos**. No reducirlos por una muestra pequeña; evaluar con historial suficiente.
- No forzar operación si el stop razonable queda demasiado lejos, el objetivo está bloqueado o la señal llega tarde.
- Registrar también operaciones no tomadas, falsas rupturas y casos en que faltó poco para objetivo.

### 9. Riesgo, sesiones y filtros
- Identificar apertura europea/americana, solapamiento, menor liquidez y cambios de volatilidad; el horario no garantiza dirección.
- Revisar calendario macro y resultados/eventos relevantes por cuenta propia: la aplicación no consulta noticias ni calendario en tiempo real.
- Evitar perseguir velas extendidas, operar por aburrimiento o aumentar tamaño para recuperar pérdidas.
- Definir riesgo monetario antes de entrar; tamaño de posición depende de distancia al stop y valor del punto del contrato.
- Considerar spread, deslizamiento, comisiones, financiación y horarios del proveedor CFD.
- Stop técnico debe invalidar la idea. Un stop no elimina gaps ni garantiza ejecución exacta.

### 10. Lista de comprobación 4H
1. ¿La imagen muestra velas, escala, Bollinger y estocástico completos y legibles?
2. ¿Cuál es la estructura 1D y 4H: alcista, bajista o lateral?
3. ¿Dónde están los soportes, resistencias y liquidez evidente?
4. ¿El precio está en impulso, retroceso, rango o ruptura?
5. ¿Qué cuentan vela, Bollinger y estocástico conjuntamente?
6. ¿Hay divergencia, patrón confirmado o señales contradictorias?
7. ¿Dónde queda invalidado el escenario y qué obstáculo hay antes del objetivo?
8. Si falta información o la lectura no es clara: **ESPERAR**.

**Límite:** esta biblioteca es material de consulta. La app guarda datos y observaciones; no interpreta automáticamente píxeles, no verifica cotizaciones y no genera una señal fiable por leer el nombre de un patrón.
            """)
    else:
        with st.expander("📚 Biblioteca completa de análisis diario 1D y operativa nocturna", expanded=False):
            st.markdown("""
### 1. Función del gráfico diario
- El 1D establece el contexto principal: tendencia, estructura, zonas mayores y volatilidad.
- Si se analiza antes del cierre, la vela diaria está **incompleta** y puede cambiar de forma o borrar una señal. Diferenciar precio/vela en curso de cierre confirmado.
- No usar datos de días posteriores al momento de decisión en entrenamientos retrospectivos (evitar sesgo de anticipación).
- El escenario diario orienta la operación nocturna, pero no sustituye la comprobación de la sesión, liquidez y costes.

### 2. Tendencia y estructura
- Alcista: máximos y mínimos crecientes; bajista: decrecientes; lateral: oscilación entre zonas.
- Identificar impulsos, retrocesos, consolidaciones, máximos/mínimos relevantes, BOS y CHoCH.
- Una ruptura diaria confirmada requiere cierre/aceptación fuera de la zona; una mecha aislada puede ser barrida.
- Distinguir tendencia primaria, corrección secundaria y ruido. Una corrección contra tendencia no siempre implica giro.
- Analizar pendiente y posición respecto a EMA/SMA 20, 50, 100 y 200 como contexto, no como órdenes automáticas.

### 3. Soportes, resistencias y zonas de decisión
- Priorizar máximos/mínimos semanales y mensuales, cierres previos, zonas de congestión, gaps y pivotes visibles.
- Delimitar zonas por grupos de cierres y rechazos; no asumir precisión de un solo precio.
- Un nivel gana interés con confluencia multi-temporal, repetición y reacción clara; cada test puede debilitarlo.
- Ruptura, cierre fuera, retesteo y aceptación son conceptos distintos. Distinguirlos de una falsa ruptura.
- Calcular el espacio hasta el siguiente nivel: no entrar si la resistencia/soporte inmediata deja recorrido insuficiente.

### 4. Velas japonesas y price action
- Doji/spinning top: equilibrio o pausa; requiere contexto.
- Martillo y martillo invertido: posible rechazo tras caída; esperar confirmación.
- Hombre colgado y estrella fugaz: posible rechazo tras subida; no anticipar sin confirmación.
- Envolvente alcista/bajista, harami, pin bar y vela de rechazo: valorar cuerpo, mecha, cierre y ubicación.
- Estrella de la mañana/tarde, tres soldados blancos/tres cuervos negros: patrones de varias velas que pueden señalar cambio de control.
- Marubozu y velas amplias: impulso, pero pueden aparecer al final de un movimiento extendido.
- Inside bar: contracción; outside bar: expansión; ninguno determina por sí solo dirección.
- Leer siempre el contexto previo, la zona, el tamaño relativo y si la vela está cerrada.

### 5. Figuras chartistas
- Doble/triple techo o suelo, hombro-cabeza-hombro e invertido: posibles giros tras romper el nivel de confirmación.
- Triángulos simétricos/ascendentes/descendentes: compresión; esperar ruptura real.
- Banderas/banderines: consolidación tras impulso; confirmar continuidad.
- Cuñas, canales, rectángulos y rangos: describen estructura; no garantizan desenlace.
- Medir objetivos de figuras solo como estimaciones, no como precios seguros. Evitar dibujar patrones retrospectivamente.

### 6. Bollinger
- Configuración habitual 20 periodos/2 desviaciones, pero verificar la del gráfico.
- Banda central como media dinámica; bandas externas como referencia de volatilidad.
- Squeeze: compresión y posible expansión sin dirección predeterminada.
- Expansión y caminata por banda pueden acompañar tendencia; no vender por estar arriba ni comprar por estar abajo.
- Rechazo, cierre fuera, vuelta al interior y retesteo deben leerse con estructura y velas.
- Una banda tocada no es automáticamente soporte/resistencia ni señal de giro.

### 7. Estocástico 10,3,3 y momentum
- Confirmar parámetros, líneas %K/%D, escala y zona (80/20 de referencia).
- Cruces, pendiente, separación, duración en extremos y ubicación respecto a estructura.
- Divergencia alcista/bajista como aviso de pérdida de momentum, nunca como confirmación suficiente.
- En tendencia fuerte el oscilador puede seguir en sobrecompra/sobreventa durante varias velas.
- No confundir un cruce intradía de la vela diaria en curso con un cruce confirmado al cierre.

### 8. Indicadores complementarios
- RSI: momentum y divergencias; sus extremos cambian según régimen.
- MACD: dirección/impulso y cruces; retraso inherente.
- ADX/DMI: intensidad de tendencia, no dirección por ADX aislado.
- ATR: volatilidad y planificación de stop/espacio; no predice el siguiente movimiento.
- Medias móviles: tendencia y zonas dinámicas, con retraso.
- Volumen: confirmar participación si el dato es representativo; el volumen de CFD puede no ser volumen centralizado.
- Fibonacci, pivotes y VWAP: herramientas auxiliares; nunca sustituyen máximos/mínimos y niveles observados.

### 9. Escenarios para decidir antes del cierre
- **Largo potencial:** estructura alcista o giro confirmado en soporte, reacción compradora, momentum compatible y espacio hasta resistencia. Definir invalidación y coste total.
- **Corto potencial:** estructura bajista o rechazo confirmado en resistencia, presión vendedora, momentum compatible y espacio hasta soporte.
- **Esperar:** vela diaria sin cerrar que pueda cambiar, rango sin ventaja, indicadores enfrentados, nivel inmediato bloqueando recorrido, stop no defendible o evento de alto riesgo.
- No convertir una puntuación mecánica en certeza. Una sola señal fuerte no compensa varios factores contradictorios.

### 10. Riesgos específicos de mantener una posición durante la noche
- **Gap:** la siguiente apertura puede quedar lejos del cierre; el precio puede saltar un stop.
- **Stop y deslizamiento:** el stop puede ejecutarse peor que el nivel previsto; no garantiza el precio exacto.
- **Spread:** puede ampliarse en cambios de sesión, noticias o baja liquidez y afectar entrada/salida.
- **Financiación overnight/swap:** revisar tarifa, hora de corte, días de cargo múltiple y condiciones del proveedor.
- **Calendario:** inflación, bancos centrales, empleo, PIB, resultados y acontecimientos geopolíticos pueden provocar movimientos bruscos. Esta app no consulta noticias ni calendario en directo.
- **Horario del producto:** el índice de referencia y el CFD pueden tener horarios, pausas y liquidez diferentes.
- **Tamaño y margen:** dimensionar según pérdida máxima asumible y distancia del stop; vigilar apalancamiento y riesgo de cierre por margen.
- Si no se puede asumir un gap o no se conoce el coste de financiación, no mantener la operación abierta.

### 11. Plan y registro
- Anotar hora exacta de la captura, si la vela diaria está cerrada, escenario, nivel de entrada, stop, objetivo estructural y razón de invalidación.
- Registrar hipótesis antes de conocer el resultado. No modificar retrospectivamente la señal.
- Registrar objetivo, stop, no entrada, fallo, motivo y puntos que faltaron.
- Evaluar por separado 1D y 4H, índice, hora, régimen de mercado y costes. No sacar conclusiones con pocas muestras.
- La estadística histórica no garantiza resultados futuros.

### 12. Lista de comprobación diaria
1. ¿La vela diaria está cerrada o sigue formándose?
2. ¿Cuál es la tendencia/estructura semanal y diaria?
3. ¿Qué zonas mayores están por encima y por debajo?
4. ¿La vela y el patrón están confirmados o solo en formación?
5. ¿Bollinger y estocástico confirman, contradicen o no aportan?
6. ¿Hay divergencia, ruptura, retesteo o falsa ruptura?
7. ¿Qué noticias/eventos hay antes de la siguiente sesión y qué gap podría producirse?
8. ¿Se conocen spread, financiación, horario y distancia de stop?
9. ¿Hay recorrido suficiente hasta el siguiente obstáculo?
10. Si una respuesta esencial es desconocida: **ESPERAR / NO OPERAR**.

**Límite:** la biblioteca es una referencia técnica amplia, no una conexión a “todo Internet”. La app no lee automáticamente la imagen ni consulta noticias, precios, calendario o condiciones de XTB. Las decisiones requieren verificación y pueden resultar incorrectas.
            """)

    with st.form(f"form_{section}", clear_on_submit=False):
        col1, col2 = st.columns(2)
        with col1:
            instrument = st.selectbox(
                "Índice", ["DAX", "NASDAQ 100"], key=f"instrument_{section}"
            )
            capture_date = st.date_input(
                "Fecha de la captura", value=date.today(), key=f"date_{section}"
            )
        with col2:
            capture_time = st.time_input(
                "Hora de la captura",
                value=datetime.now().time().replace(second=0, microsecond=0),
                key=f"time_{section}",
            )
            image_file = st.file_uploader(
                "Subir captura del gráfico",
                type=["png", "jpg", "jpeg", "webp"],
                key=f"image_{section}",
            )
            st.caption("CALIBRACIÓN: introduce el precio que marca la línea horizontal del precio actual (etiqueta derecha) y el mínimo de la última vela visible, la más a la derecha. No introduzcas el mínimo de todo el gráfico.")
            cal_left, cal_right = st.columns(2)
            with cal_left:
                current_price_input = st.number_input("Precio actual (línea horizontal / etiqueta derecha)", value=0.0, format="%.2f", key=f"current_price_{section}")
            with cal_right:
                candle_low_input = st.number_input("Mínimo de la última vela visible (mecha inferior)", value=0.0, format="%.2f", key=f"last_candle_low_{section}")

        st.markdown("**Registro del análisis**")
        if section == "1D":
            st.info(
                "Estrategia nocturna: evaluación previa al cierre para decidir si existe "
                "un escenario largo, corto o si es mejor no entrar. La recomendación se "
                "calcula con las lecturas que introduzcas; todavía no interpreta la foto por sí sola."
            )
            st.markdown("**Lectura del gráfico diario**")
            trend = st.selectbox(
                "Tendencia principal",
                ["No identificada", "Alcista", "Bajista", "Lateral"],
                key="daily_trend",
            )
            bollinger = st.selectbox(
                "Precio respecto a Bollinger",
                [
                    "No identificado",
                    "Por encima de la banda central",
                    "Por debajo de la banda central",
                    "Rechazo en banda superior",
                    "Rechazo en banda inferior",
                    "Bandas estrechas / compresión",
                    "Ruptura de banda",
                ],
                key="daily_bollinger",
            )
            stochastic = st.selectbox(
                "Estocástico 10,3,3",
                [
                    "No identificado",
                    "Cruce alcista / giro al alza",
                    "Cruce bajista / giro a la baja",
                    "Subiendo",
                    "Bajando",
                    "Sobrecompra",
                    "Sobreventa",
                    "Divergencia posible",
                ],
                key="daily_stochastic",
            )
            candle = st.selectbox(
                "Patrón de la última vela diaria",
                [
                    "No identificado",
                    "Vela alcista amplia",
                    "Vela bajista amplia",
                    "Martillo",
                    "Martillo invertido",
                    "Estrella fugaz",
                    "Envolvente alcista",
                    "Envolvente bajista",
                    "Doji / indecisión",
                ],
                key="daily_candle",
            )
            levels = st.selectbox(
                "Situación respecto a soportes y resistencias",
                [
                    "No identificada",
                    "Cerca de soporte",
                    "Cerca de resistencia",
                    "Ruptura confirmada de resistencia",
                    "Ruptura confirmada de soporte",
                    "Entre niveles, con recorrido disponible",
                ],
                key="daily_levels",
            )
            overnight_risk = st.selectbox(
                "Riesgo conocido para la noche",
                [
                    "No revisado",
                    "Sin evento relevante conocido",
                    "Hay noticia / evento importante",
                ],
                key="daily_overnight_risk",
            )
            st.caption(
                "La puntuación es una primera ayuda basada en tus observaciones, no una "
                "predicción ni una lectura automática de la imagen. Si no reconoces un elemento, "
                "déjalo en «No identificado»."
            )
            decision = "Pendiente de lectura"
        else:
            st.caption(
                "Esta versión guarda la captura y la decisión. No emite una entrada automática: "
                "la lectura de Bollinger, estocástico, velas y escala todavía no está validada."
            )
            decision = st.selectbox(
                "Decisión del análisis",
                ["Pendiente de lectura", "Largo", "Corto", "Esperar confirmación", "No operar"],
                key=f"decision_{section}",
            )
        entry_level = st.text_input(
            "Nivel de entrada (si se conoce)",
            key=f"entry_{section}",
            placeholder="Dejar vacío si no hay nivel fiable",
        )
        stop_level = st.text_input(
            "Nivel de stop (si se conoce)",
            key=f"stop_{section}",
            placeholder="Dejar vacío si no hay stop fiable",
        )
        target = get_target(instrument) if section == "4H" else None
        if section == "4H":
            st.write(f"Objetivo inicial asignado: **+{target:g} puntos**")
        else:
            st.write("Objetivo diario: se definirá según los niveles reales del gráfico; no se fuerza un número fijo de puntos.")
        reasoning = st.text_area(
            "Observaciones del análisis",
            key=f"reason_{section}",
            placeholder="Contexto, Bollinger, estocástico, velas, soportes/resistencias…",
        )
        submitted = st.form_submit_button(
            "Guardar análisis y captura", type="primary", use_container_width=True
        )

    if submitted:
        daily_score = None
        daily_details = ""
        if section == "1D":
            long_score = 0
            short_score = 0

            if trend == "Alcista":
                long_score += 2
            elif trend == "Bajista":
                short_score += 2

            if bollinger in ("Por encima de la banda central", "Rechazo en banda inferior"):
                long_score += 1
            elif bollinger in ("Por debajo de la banda central", "Rechazo en banda superior"):
                short_score += 1

            if stochastic in ("Cruce alcista / giro al alza", "Subiendo", "Sobreventa"):
                long_score += 1
            elif stochastic in ("Cruce bajista / giro a la baja", "Bajando", "Sobrecompra"):
                short_score += 1

            if candle in ("Vela alcista amplia", "Martillo", "Envolvente alcista"):
                long_score += 1
            elif candle in ("Vela bajista amplia", "Estrella fugaz", "Envolvente bajista"):
                short_score += 1

            if levels in ("Cerca de soporte", "Ruptura confirmada de resistencia"):
                long_score += 1
            elif levels in ("Cerca de resistencia", "Ruptura confirmada de soporte"):
                short_score += 1

            if trend == "Lateral":
                long_score -= 1
                short_score -= 1

            daily_score = long_score - short_score
            if overnight_risk == "Hay noticia / evento importante":
                decision = "Esperar confirmación"
            elif long_score >= 4 and long_score - short_score >= 2:
                decision = "Largo"
            elif short_score >= 4 and short_score - long_score >= 2:
                decision = "Corto"
            else:
                decision = "Esperar confirmación"

            daily_details = (
                f"Evaluación diaria asistida (no visión automática): "
                f"puntuación largo={long_score}, corto={short_score}, "
                f"balance={daily_score}. Tendencia={trend}; Bollinger={bollinger}; "
                f"Estocástico={stochastic}; Vela={candle}; Niveles={levels}; "
                f"Riesgo nocturno={overnight_risk}. "
                f"Resultado de reglas: {decision}."
            )
            reasoning = (reasoning.strip() + "\n\n" + daily_details).strip()

        if image_file is None:
            st.error("Primero tienes que subir una captura.")
        else:
            image_bytes = image_file.getvalue()
            try:
                img = load_image(image_bytes)
                check_message = check_image(img)
                current_cal = current_price_input if current_price_input > 0 else None
                low_cal = candle_low_input if candle_low_input > 0 else None
                vision_report, marked_image = visual_diagnostics(img, current_cal, low_cal)
                reasoning = (reasoning.strip() + "\n\n" + vision_report).strip()
                digest = image_digest(image_bytes)
                existing = fetch_rows(section=section, instrument=instrument, limit=5000)
                duplicate = any(
                    r.get("image_hash") == digest
                    and r.get("market_date") == capture_date.isoformat()
                    for r in existing
                )
                if duplicate:
                    st.warning(
                        "Esta misma imagen ya aparece guardada en este apartado para esa fecha. "
                        "No se ha duplicado."
                    )
                else:
                    record_id = str(uuid.uuid4())
                    storage_path = upload_image(record_id, image_file.name, image_bytes)
                    record = {
                        "id": record_id,
                        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "market_date": capture_date.isoformat(),
                        "market_time": capture_time.strftime("%H:%M"),
                        "section": section,
                        "instrument": instrument,
                        "image_name": image_file.name,
                        "image_hash": digest,
                        "image_path": storage_path,
                        "decision": decision,
                        "entry_level": entry_level.strip() or None,
                        "target_points": target,
                        "stop_level": stop_level.strip() or None,
                        "reasoning": reasoning.strip() or None,
                        "analysis_status": check_message,
                        "rule_version": RULE_VERSION,
                    }
                    try:
                        insert_analysis(record)
                    except Exception:
                        # Si falla el alta de la fila, intenta retirar la imagen recién subida.
                        try:
                            supabase.storage.from_(BUCKET).remove([storage_path])
                        except Exception:
                            pass
                        raise
                    st.success("Análisis y captura guardados en Supabase.")
                    st.markdown("**Vista de niveles detectados (orientativa)**")
                    st.image(marked_image, use_container_width=True)
                    st.text(vision_report)
                    st.caption(check_message)
            except Exception as exc:
                st.error(f"No se pudo guardar el análisis: {exc}")

    st.divider()
    st.markdown(f"**Últimos registros de {title.lower()}**")
    try:
        rows = fetch_rows(section=section, limit=10)
        if not rows:
            st.caption("Todavía no hay capturas guardadas en este apartado.")
        else:
            for row in rows:
                with st.container(border=True):
                    display_analysis_card(row)
    except Exception as exc:
        st.error(f"No se pudo leer el historial: {exc}")

with tab_4h:
    analysis_section("4H")

with tab_1d:
    analysis_section("1D")

# -------------------------------------------------------------------
# ENTRENAMIENTO / HISTORIAL
# -------------------------------------------------------------------
with tab_training:
    st.subheader("Entrenamiento e historial")
    st.write(
        "Selecciona una operación guardada y registra qué ocurrió después. "
        "Los resultados de 4H y 1D se mantienen separados."
    )
    section_filter = st.selectbox(
        "Apartado", ["4H", "1D"], format_func=section_label, key="training_section"
    )
    instrument_filter = st.selectbox(
        "Índice", ["Todos", "DAX", "NASDAQ 100"], key="training_instrument"
    )
    try:
        rows = fetch_rows(section=section_filter, instrument=instrument_filter, limit=5000)
    except Exception as exc:
        rows = []
        st.error(f"No se pudo cargar el historial: {exc}")

    if not rows:
        st.info("No hay operaciones guardadas en este apartado.")
    else:
        options = {}
        for row in rows:
            label = (
                f"{row.get('market_date')} {row.get('market_time')} · "
                f"{row.get('instrument')} · {row.get('decision')} · "
                f"{row.get('outcome') or 'Pendiente'}"
            )
            options[label] = row["id"]
        selected_label = st.selectbox(
            "Selecciona la captura que quieres completar", list(options.keys())
        )
        selected_id = options[selected_label]
        selected_row = next(row for row in rows if row["id"] == selected_id)

        with st.container(border=True):
            display_analysis_card(selected_row)
            image_data = get_image_bytes(selected_row.get("image_path"))
            if image_data:
                try:
                    st.image(
                        load_image(image_data),
                        caption=selected_row.get("image_name"),
                        use_container_width=True,
                    )
                except Exception:
                    st.caption("No se pudo mostrar la imagen guardada.")
            else:
                st.caption("No se ha podido descargar la captura del almacenamiento.")

        st.markdown("### Registrar resultado")
        outcome_options = [
            "Objetivo alcanzado", "Stop alcanzado", "No entrado", "Operación fallida"
        ]
        current_outcome = selected_row.get("outcome")
        default_index = outcome_options.index(current_outcome) if current_outcome in outcome_options else 0

        with st.form("outcome_form"):
            outcome = st.radio(
                "¿Qué ocurrió?",
                outcome_options,
                index=default_index,
                horizontal=False,
            )
            reason = ""
            if outcome == "Operación fallida":
                reason = st.selectbox(
                    "Motivo de la operación fallida",
                    [
                        "Se quedó a 1 punto del objetivo",
                        "Se quedó a 2 puntos del objetivo",
                        "Se quedó a 3-5 puntos del objetivo",
                        "Falsa ruptura",
                        "Cambio de tendencia",
                        "Señal incorrecta",
                        "Stop demasiado ajustado",
                        "Movimiento inesperado / noticia",
                        "Otro motivo",
                    ],
                )
            missed_points = st.number_input(
                "¿Cuántos puntos faltaron para el objetivo? (si corresponde)",
                min_value=0.0,
                max_value=1000.0,
                value=float(selected_row.get("missed_points") or 0.0),
                step=0.5,
            )
            notes = st.text_input(
                "Nota opcional",
                value=selected_row.get("outcome_notes") or "",
                placeholder="Ej.: llegó a +19 y giró",
            )
            save_result = st.form_submit_button(
                "Guardar resultado", type="primary", use_container_width=True
            )

        if save_result:
            try:
                save_outcome(
                    selected_id,
                    outcome,
                    reason,
                    missed_points if missed_points > 0 else None,
                    notes.strip(),
                )
                st.success("Resultado guardado en Supabase y asociado a su análisis.")
                st.rerun()
            except Exception as exc:
                st.error(f"No se pudo guardar el resultado: {exc}")

        st.caption(
            "Puedes corregir el resultado más adelante seleccionando de nuevo la misma captura "
            "y guardando el resultado actualizado."
        )

# -------------------------------------------------------------------
# ESTADÍSTICAS Y EXPORTACIÓN
# -------------------------------------------------------------------
with tab_stats:
    st.subheader("Estadísticas del entrenamiento")
    stat_section = st.selectbox(
        "Apartado para estadísticas", ["4H", "1D"],
        format_func=section_label, key="stats_section"
    )
    stat_instrument = st.selectbox(
        "Índice para estadísticas", ["Todos", "DAX", "NASDAQ 100"], key="stats_instrument"
    )
    try:
        rows = fetch_rows(section=stat_section, instrument=stat_instrument, limit=10000)
    except Exception as exc:
        rows = []
        st.error(f"No se pudieron cargar las estadísticas: {exc}")

    counts = count_outcomes(rows)
    total = len(rows)
    completed = total - counts["Pendiente"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Capturas guardadas", total)
    c2.metric("Resultados registrados", completed)
    c3.metric("Pendientes", counts["Pendiente"])

    st.markdown("#### Resultados")
    cols = st.columns(5)
    for col, key in zip(
        cols,
        ["Objetivo alcanzado", "Stop alcanzado", "No entrado", "Operación fallida", "Pendiente"],
    ):
        col.metric(key, counts[key])

    decided = (
        counts["Objetivo alcanzado"]
        + counts["Stop alcanzado"]
        + counts["Operación fallida"]
    )
    if decided > 0:
        win_rate = counts["Objetivo alcanzado"] / decided * 100
        st.metric(
            "Porcentaje de objetivos alcanzados sobre operaciones con resultado",
            f"{win_rate:.1f}%",
        )
        st.caption(
            "Estadística descriptiva, no una probabilidad futura ni una rentabilidad. "
            "Todavía no incluye spread, comisiones, financiación, tamaño de posición "
            "ni relación beneficio/riesgo."
        )
    else:
        st.info("Cuando registres resultados, aparecerán aquí las primeras estadísticas.")

    near_misses = [
        row for row in rows
        if row.get("missed_points") is not None and float(row["missed_points"]) > 0
    ]
    if near_misses:
        st.markdown("#### Operaciones que se quedaron cerca del objetivo")
        for row in near_misses[:20]:
            st.write(
                f"- {row.get('market_date')} · {row.get('instrument')} · "
                f"faltaron {float(row['missed_points']):g} puntos · "
                f"{row.get('outcome_reason') or 'Sin motivo'}"
            )

    # Resumen descriptivo por hora para detectar franjas que merezcan revisión.
    if stat_section == "4H":
        st.markdown("#### Resultados por horario (4H)")
        grouped = {}
        for row in rows:
            outcome = row.get("outcome")
            if outcome not in ("Objetivo alcanzado", "Stop alcanzado", "Operación fallida"):
                continue
            instrument = row.get("instrument") or "Sin índice"
            market_time = (row.get("market_time") or "Sin hora")[:5]
            key = (instrument, market_time)
            grouped.setdefault(key, {"objetivos": 0, "stops": 0, "fallidas": 0})
            if outcome == "Objetivo alcanzado":
                grouped[key]["objetivos"] += 1
            elif outcome == "Stop alcanzado":
                grouped[key]["stops"] += 1
            else:
                grouped[key]["fallidas"] += 1

        grouped_rows = []
        for (instrument, market_time), values in sorted(grouped.items()):
            resolved = values["objetivos"] + values["stops"] + values["fallidas"]
            rate = values["objetivos"] / resolved * 100 if resolved else 0
            grouped_rows.append({
                "Índice": instrument,
                "Hora": market_time,
                "Objetivos": values["objetivos"],
                "Stops": values["stops"],
                "Fallidas": values["fallidas"],
                "Operaciones con resultado": resolved,
                "% objetivos": f"{rate:.1f}%",
            })
        if grouped_rows:
            st.dataframe(grouped_rows, use_container_width=True, hide_index=True)
            st.caption(
                "Es un resumen histórico, no una señal. No se extraen conclusiones de una franja "
                "con pocas operaciones; conviene acumular al menos 10 resultados por grupo."
            )
        else:
            st.info("Todavía no hay suficientes resultados registrados para comparar horarios.")

    st.markdown("#### Exportar historial")
    export_data = []
    for row in rows:
        export_data.append({
            "fecha": row.get("market_date"),
            "hora": row.get("market_time"),
            "apartado": row.get("section"),
            "indice": row.get("instrument"),
            "decision": row.get("decision"),
            "entrada": row.get("entry_level"),
            "objetivo_puntos": row.get("target_points"),
            "stop": row.get("stop_level"),
            "resultado": row.get("outcome"),
            "motivo": row.get("outcome_reason"),
            "puntos_que_faltaron": row.get("missed_points"),
            "notas": row.get("outcome_notes"),
            "id": row.get("id"),
        })
    if export_data:
        import pandas as pd
        csv_data = pd.DataFrame(export_data).to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Descargar historial CSV",
            data=csv_data,
            file_name=f"historial_{stat_section}.csv",
            mime="text/csv",
        )

st.divider()
st.caption(
    "Versión 0.6: registro y entrenamiento en Supabase, bibliotecas técnicas independientes 4H/1D "
    "y detección experimental de hasta cinco zonas de soporte y resistencia por proximidad. La conversión "
    "a precios requiere calibración manual de la escala y revisión visual; no reconoce de forma validada "
    "patrones de velas ni consulta XTB, cotizaciones o noticias. "
    "No genera señales fiables; valida cualquier lectura manualmente."
)
