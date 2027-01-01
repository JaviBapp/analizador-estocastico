import streamlit as st
import uuid
import hashlib
import json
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
RULE_VERSION = "supabase-pattern-memory-2.1"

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

EVAL_MARKER = "\n\n[[TRAINING_EVALUATION]]"

def read_evaluation(row):
    """Lee la evaluación desde reasoning, una columna que ya existe en la tabla."""
    raw = row.get("reasoning") or ""
    if EVAL_MARKER not in raw:
        return {}
    try:
        return json.loads(raw.split(EVAL_MARKER, 1)[1].strip())
    except Exception:
        return {}

def save_outcome(analysis_id, outcome, bullish_points, bearish_points, notes):
    rows = supabase.table("analyses").select("reasoning").eq("id", analysis_id).limit(1).execute().data or []
    if not rows:
        raise RuntimeError("No se encontró la captura seleccionada.")
    reasoning = rows[0].get("reasoning") or ""
    base = reasoning.split(EVAL_MARKER, 1)[0].rstrip()
    evaluation = {
        "outcome": outcome,
        "bullish_points": float(bullish_points),
        "bearish_points": float(bearish_points),
        # Compatibilidad con evaluaciones anteriores.
        "favorable_points": float(bullish_points),
        "adverse_points": float(bearish_points),
        "notes": notes.strip(),
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    # Solo se actualiza 'reasoning', que ya forma parte del esquema original.
    supabase.table("analyses").update({
        "reasoning": base + EVAL_MARKER + json.dumps(evaluation, ensure_ascii=False)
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
        "Predicción acertada": 0,
        "Predicción fallida": 0,
        "Se cumplió": 0,
        "No se cumplió": 0,
        "Pendiente": 0,
    }
    for row in rows:
        evaluation = read_evaluation(row)
        key = evaluation.get("outcome") or row.get("outcome") or "Pendiente"
        if key in counts:
            counts[key] += 1
        elif key in ("Sí, acertó", "Se cumplió"):
            counts["Predicción acertada"] += 1
        elif key in ("No, falló", "No se cumplió"):
            counts["Predicción fallida"] += 1
        elif key == "No entré":
            counts["No entrado"] += 1
    return counts

def display_analysis_card(row):
    evaluation = read_evaluation(row)
    outcome = evaluation.get("outcome") or row.get("outcome") or "Pendiente de resultado"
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
    if row.get("reasoning") and row.get("section") != "4H":
        clean_reasoning = row["reasoning"].split(EVAL_MARKER, 1)[0].strip()
        if clean_reasoning:
            st.write(clean_reasoning)
    elif row.get("reasoning") and row.get("section") == "4H":
        clean_reasoning = row["reasoning"].split(PATTERN_MARKER, 1)[0].split(EVAL_MARKER, 1)[0].strip()
        if clean_reasoning:
            with st.expander("Ver análisis interno y patrones", expanded=False):
                st.write(clean_reasoning)
    if row.get("outcome_reason"):
        st.caption(f"Motivo: {row['outcome_reason']}")
    if row.get("missed_points") is not None:
        st.caption(f"Distancia que faltó: {float(row['missed_points']):g} puntos")
    if evaluation:
        bull = evaluation.get("bullish_points", evaluation.get("favorable_points", 0))
        bear = evaluation.get("bearish_points", evaluation.get("adverse_points", 0))
        st.caption(f"Máximo recorrido alcista: {bull:g} puntos · Máximo recorrido bajista: {bear:g} puntos")
        if evaluation.get("notes"):
            st.caption(f"Comentario: {evaluation['notes']}")
    elif row.get("outcome_notes"):
        st.caption(f"Evaluación: {row['outcome_notes']}")

def get_target(instrument):
    return 20.0 if instrument == "DAX" else 40.0

def section_label(section):
    return "Gráfico 4 horas" if section == "4H" else "Gráfico diario (1D)"


def visual_diagnostics(image, current_price=None, last_candle_low=None):
    """Analiza las ondas visibles del estocástico en una captura.

    Es una lectura heurística de píxeles: estima posición, pendiente,
    cruces y oscilaciones de las líneas azul (%K) y naranja (%D).
    No convierte la imagen en datos OHLC ni predice el mercado con certeza.
    """
    import numpy as np
    from PIL import ImageDraw

    img = image.convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    h, w, _ = arr.shape
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    if h < 300 or w < 300:
        return "LECTURA NO CONCLUYENTE: la captura tiene poca resolución.", annotated

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    # El panel del estocástico suele estar en la parte inferior del gráfico.
    y0, y1 = int(h * 0.68), int(h * 0.94)
    x0, x1 = int(w * 0.035), int(w * 0.86)  # excluir eje de precios derecho
    crop_r, crop_g, crop_b = r[y0:y1, x0:x1], g[y0:y1, x0:x1], b[y0:y1, x0:x1]
    blue = (crop_b > 105) & (crop_b > crop_r * 1.22) & (crop_b > crop_g * 1.08)
    orange = (crop_r > 145) & (crop_g > 65) & (crop_r > crop_b * 1.35) & (crop_g > crop_b * 1.12)

    def trace(mask):
        # Una coordenada por columna; ignora columnas con demasiados píxeles
        # para reducir la influencia de rejillas y textos.
        values = np.full(mask.shape[1], np.nan, dtype=float)
        for xx in range(mask.shape[1]):
            yy = np.flatnonzero(mask[:, xx])
            if 0 < len(yy) <= 7:
                values[xx] = float(np.median(yy))
        good = np.flatnonzero(np.isfinite(values))
        if len(good) < max(25, int(mask.shape[1] * 0.12)):
            return None
        # Interpolar huecos pequeños, no inventar tramos largos.
        for a, z in zip(good[:-1], good[1:]):
            if z - a <= 13:
                values[a:z+1] = np.interp(np.arange(a, z+1), [a, z], [values[a], values[z]])
        # Suavizado corto para quitar ruido de píxel.
        valid = np.flatnonzero(np.isfinite(values))
        smooth = values.copy()
        for xx in valid:
            lo, hi = max(0, xx-2), min(len(values), xx+3)
            window = values[lo:hi]
            window = window[np.isfinite(window)]
            if len(window): smooth[xx] = float(np.median(window))
        return smooth

    k_y, d_y = trace(blue), trace(orange)
    lines = ["ANÁLISIS DE ONDAS DEL ESTOCÁSTICO (lectura visual experimental)"]
    if k_y is None or d_y is None:
        lines.append("No se distinguen con suficiente claridad las dos líneas azul y naranja del estocástico.")
        lines.append("Comprueba que el panel del estocástico esté completo y que sus colores sean visibles.")
        return "\n".join(lines), annotated

    panel_h = max(1, y1-y0)
    # El panel completo se aproxima a 0-100; arriba = 100 y abajo = 0.
    k = 100.0 * (panel_h - k_y) / panel_h
    d = 100.0 * (panel_h - d_y) / panel_h
    xs = np.arange(len(k))
    valid = np.isfinite(k) & np.isfinite(d)
    ids = np.flatnonzero(valid)
    if len(ids) < 20:
        lines.append("Lectura incompleta: faltan puntos suficientes para estudiar las ondas.")
        return "\n".join(lines), annotated

    last = int(ids[-1])
    k_now, d_now = float(k[last]), float(d[last])
    look = min(18, max(6, len(ids)//8))
    recent_ids = ids[ids >= max(ids[0], last-look+1)]
    k_prev = float(k[recent_ids[0]])
    d_prev = float(d[recent_ids[0]])
    k_delta, d_delta = k_now-k_prev, d_now-d_prev

    def pivots(series, min_prom=7.0):
        found_hi, found_lo = [], []
        vals = np.flatnonzero(np.isfinite(series))
        if len(vals) < 15: return found_hi, found_lo
        # Pivotes locales en ventanas cortas; se fusionan máximos/mínimos cercanos.
        for idx in vals[5:-5]:
            window = series[idx-5:idx+6]
            if not np.all(np.isfinite(window)): continue
            val = float(series[idx])
            if val >= float(np.max(window)) and val-float(np.min(window)) >= min_prom:
                if not found_hi or idx-found_hi[-1][0] > 7:
                    found_hi.append((int(idx), val))
                elif val > found_hi[-1][1]: found_hi[-1] = (int(idx), val)
            if val <= float(np.min(window)) and float(np.max(window))-val >= min_prom:
                if not found_lo or idx-found_lo[-1][0] > 7:
                    found_lo.append((int(idx), val))
                elif val < found_lo[-1][1]: found_lo[-1] = (int(idx), val)
        return found_hi, found_lo

    highs, lows = pivots(k)
    recent_pivots = [(i, v, "cresta") for i,v in highs if i >= last-int(len(ids)*0.55)]
    recent_pivots += [(i, v, "valle") for i,v in lows if i >= last-int(len(ids)*0.55)]
    recent_pivots.sort(key=lambda z:z[0])

    # Cuadrícula del oscilador y trazos coloreados para que el usuario
    # pueda comprobar qué líneas ha interpretado el detector.
    for level in (20, 50, 80):
        yy = int(y0 + panel_h * (1-level/100))
        draw.line((x0, yy, x1, yy), fill=(100, 100, 100), width=1)
        draw.text((x0+4, max(y0, yy-13)), str(level), fill=(210,210,210), stroke_width=1, stroke_fill=(0,0,0))

    def draw_trace(series, color):
        pts=[]
        for xx in ids:
            if xx > last: break
            pts.append((int(x0+xx), int(y0+series[xx]*0 + panel_h*(1-series[xx]/100))))
        if len(pts) > 1: draw.line(pts, fill=color, width=2)
    draw_trace(k, (40,155,255))
    draw_trace(d, (255,145,35))
    last_x = int(x0+last)
    last_ky = int(y0+panel_h*(1-k_now/100))
    last_dy = int(y0+panel_h*(1-d_now/100))
    draw.ellipse((last_x-4,last_ky-4,last_x+4,last_ky+4), fill=(40,155,255))
    draw.ellipse((last_x-4,last_dy-4,last_x+4,last_dy+4), fill=(255,145,35))

    lines.append(f"Azul (%K): {k_now:.0f}/100 · {'subiendo' if k_delta > 3 else 'bajando' if k_delta < -3 else 'casi plana'} en el tramo reciente.")
    lines.append(f"Naranja (%D): {d_now:.0f}/100 · {'subiendo' if d_delta > 3 else 'bajando' if d_delta < -3 else 'casi plana'} en el tramo reciente.")
    if k_now >= 80:
        lines.append("Zona alta (80-100): estocástico en sobrecompra; no significa por sí sola que el precio tenga que caer.")
    elif k_now <= 20:
        lines.append("Zona baja (0-20): estocástico en sobreventa; no significa por sí sola que el precio tenga que subir.")
    else:
        lines.append("Zona intermedia (20-80): no está en los extremos clásicos del oscilador.")

    if k_now > d_now and k_delta > 0:
        lines.append("Impulso inmediato: azul por encima de naranja y ascendiendo; presión alcista de corto plazo.")
    elif k_now < d_now and k_delta < 0:
        lines.append("Impulso inmediato: azul por debajo de naranja y descendiendo; presión bajista de corto plazo.")
    elif k_now > d_now:
        lines.append("Cruce/posición: azul está por encima de naranja, pero pierde pendiente; el impulso alcista puede estar debilitándose.")
    elif k_now < d_now:
        lines.append("Cruce/posición: azul está por debajo de naranja, pero pierde pendiente bajista; vigilar posible giro, aún sin confirmación.")
    else:
        lines.append("Las líneas están prácticamente juntas; posible cruce, falta confirmación.")

    if len(recent_pivots) >= 2:
        last_two = recent_pivots[-2:]
        wave_text = " → ".join(f"{kind} {val:.0f}" for _,val,kind in last_two)
        lines.append(f"Última onda reconocida: {wave_text}.")
        if len(recent_pivots) >= 4:
            vals = [v for _,v,_ in recent_pivots[-4:]]
            amp = max(vals)-min(vals)
            lines.append(f"Amplitud visual de las dos últimas oscilaciones: aproximadamente {amp:.0f} puntos del oscilador (escala 0-100).")
    else:
        lines.append("Todavía no hay suficientes crestas y valles claros para medir el patrón de onda.")

    # Señal de cruce reciente (%K cruza %D), calculada solo sobre píxeles disponibles.
    prev = max(ids[0], last-3)
    cross_up = k[prev] <= d[prev] and k_now > d_now
    cross_down = k[prev] >= d[prev] and k_now < d_now
    if cross_up:
        lines.append("Cruce alcista reciente: %K ha pasado por encima de %D. Es una alerta, no una entrada automática.")
    elif cross_down:
        lines.append("Cruce bajista reciente: %K ha pasado por debajo de %D. Es una alerta, no una entrada automática.")
    else:
        lines.append("No se confirma un cruce nuevo en el extremo derecho de la captura.")

    lines.append("LECTURA: usar las ondas para estimar impulso, agotamiento y posibles giros; confirmar siempre con las velas y la tendencia del precio. No es una predicción segura ni una señal automática.")
    return "\n".join(lines), annotated



def stochastic_only_analysis(image):
    """Lectura heurística de una captura que contiene SOLO el panel estocástico.

    Reconstruye trazos azul/naranja a partir de píxeles. La salida es una
    clasificación experimental para la próxima vela 4H, nunca una garantía.
    """
    import numpy as np
    from PIL import ImageDraw

    img = image.convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    h, w, _ = arr.shape
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    if h < 180 or w < 350:
        return "NO CONCLUYENTE: captura demasiado pequeña.", annotated, "ESPERAR", "No evaluable"

    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    # En una captura aislada el panel ocupa casi toda la imagen.
    y0, y1 = int(h*.04), int(h*.96)
    x0, x1 = int(w*.025), int(w*.975)
    cr,cg,cb = r[y0:y1,x0:x1],g[y0:y1,x0:x1],b[y0:y1,x0:x1]
    # Tolerancia mayor para trazos antialias, grosor variable y escalado móvil.
    blue = (cb > 70) & (cb > cr*1.12) & (cb > cg*1.02) & ((cb-cr)>15)
    orange = (cr > 115) & (cg > 45) & (cr > cb*1.12) & (cg > cb*1.05) & ((cr-cb)>25)

    def trace(mask):
        vals=np.full(mask.shape[1],np.nan)
        for xx in range(mask.shape[1]):
            yy=np.flatnonzero(mask[:,xx])
            if 0 < len(yy) <= 24:
                vals[xx]=float(np.median(yy))
        good=np.flatnonzero(np.isfinite(vals))
        if len(good)<max(30,int(mask.shape[1]*.15)): return None
        # Interpolar solo huecos pequeños; no reconstruir zonas ausentes extensas.
        for a,z in zip(good[:-1],good[1:]):
            if z-a<=10:
                vals[a:z+1]=np.interp(np.arange(a,z+1),[a,z],[vals[a],vals[z]])
        # suavizado mediano
        out=vals.copy()
        for j in np.flatnonzero(np.isfinite(vals)):
            win=vals[max(0,j-2):min(len(vals),j+3)]
            win=win[np.isfinite(win)]
            if len(win): out[j]=np.median(win)
        return out

    ky,dy=trace(blue),trace(orange)
    if ky is None or dy is None:
        msg=("NO CONCLUYENTE: no puedo separar con seguridad las dos líneas. "
             "Necesito que el estocástico se vea grande, con línea azul y naranja diferenciadas, "
             "sin taparlas con menús ni cursores.")
        return msg,annotated,"ESPERAR","No evaluable"

    ph=y1-y0
    k=100*(ph-ky)/ph
    d=100*(ph-dy)/ph
    valid=np.isfinite(k)&np.isfinite(d)
    ids=np.flatnonzero(valid)
    if len(ids)<35:
        return "NO CONCLUYENTE: hay menos de 35 puntos legibles de ambas líneas.",annotated,"ESPERAR","No evaluable"
    end=int(ids[-1]); start=int(ids[0])
    # No usar el futuro. Analizar una ventana proporcional a la anchura de
    # la captura: 35 píxeles eran insuficientes en capturas ampliadas o
    # escaladas, aunque las dos ondas se vieran completas.
    chart_width=end-start+1
    n=min(chart_width, max(90, int(chart_width*0.18)))
    tail_start=max(start, end-n+1)
    ix=np.arange(tail_start,end+1)
    ix=ix[valid[ix]]
    # Si hay huecos por cuadrícula/antialiasing, ampliar la ventana una vez.
    if len(ix)<20:
        tail_start=max(start, end-max(n, int(chart_width*0.30))+1)
        ix=np.arange(tail_start,end+1)
        ix=ix[valid[ix]]
    if len(ix)<20:
        return ("NO CONCLUYENTE: no hay suficientes puntos coincidentes de las dos líneas "
                "en el extremo derecho. Comprueba que ambas llegan hasta el final de la captura."),annotated,"ESPERAR","No evaluable"
    kv=k[ix]; dv=d[ix]
    def slope(a):
        # Usar la distancia real entre columnas, no comprimir los huecos.
        x=ix.astype(float)
        return float(np.polyfit(x-x[0],a,1)[0])
    sk,sd=slope(kv),slope(dv)
    spread=float(kv[-1]-dv[-1])
    # La pendiente global puede ocultar un giro muy reciente. Medimos también
    # el tramo final, que es lo más útil para detectar una señal precoz.
    recent_n=min(len(ix), max(8, int(len(ix)*0.16)))
    recent_ix=ix[-recent_n:]
    recent_k=k[recent_ix]
    recent_d=d[recent_ix]
    recent_x=recent_ix.astype(float)-float(recent_ix[0])
    recent_sk=float(np.polyfit(recent_x,recent_k,1)[0]) if len(recent_ix)>=3 else 0.0
    recent_sd=float(np.polyfit(recent_x,recent_d,1)[0]) if len(recent_ix)>=3 else 0.0
    recent_k_100=recent_sk*100.0
    recent_d_100=recent_sd*100.0
    delta=float(kv[-1]-kv[-min(6,len(kv))])
    prev_delta=float(kv[-min(6,len(kv))]-kv[-min(11,len(kv))]) if len(kv)>=11 else delta
    accel=delta-prev_delta
    # Pivotes locales sobre la serie K; los pivotes tardíos solo se consideran confirmados si ya son visibles.
    def extrema(a, radius=4):
        highs=[]; lows=[]
        for j in range(radius,len(a)-radius):
            win=a[j-radius:j+radius+1]
            if a[j]>=np.max(win) and a[j]-np.min(win)>=7: highs.append((j,float(a[j])))
            if a[j]<=np.min(win) and np.max(win)-a[j]>=7: lows.append((j,float(a[j])))
        return highs,lows
    highs,lows=extrema(kv)
    score=0.0; reasons=[]
    # Pendientes en una ventana amplia y en el tramo final: separa tendencia de giro reciente.
    slope_k_100 = sk * 100.0
    slope_d_100 = sd * 100.0
    if slope_k_100 > 3.0:
        score += 1.15; reasons.append("pendiente de %K claramente ascendente")
    elif slope_k_100 < -3.0:
        score -= 1.15; reasons.append("pendiente de %K claramente descendente")
    if slope_d_100 > 2.0:
        score += .65; reasons.append("pendiente de %D ascendente")
    elif slope_d_100 < -2.0:
        score -= .65; reasons.append("pendiente de %D descendente")
    if spread>3:
        score+=0.75; reasons.append("%K está por encima de %D")
    elif spread< -3:
        score-=0.75; reasons.append("%K está por debajo de %D")
    # Confluencia de posición y pendiente reciente: permite advertir giros
    # tempranos aunque la pendiente de toda la ventana siga siendo neutra.
    if recent_k_100 > 3.0 and spread > 0:
        score += 0.75; reasons.append("tramo final de %K acelera al alza y permanece sobre %D")
    elif recent_k_100 < -3.0 and spread < 0:
        score -= 0.75; reasons.append("tramo final de %K acelera a la baja y permanece bajo %D")
    elif recent_k_100 > 4.0:
        score += 0.35; reasons.append("giro alcista reciente de %K aún sin confirmación completa")
    elif recent_k_100 < -4.0:
        score -= 0.35; reasons.append("giro bajista reciente de %K aún sin confirmación completa")
    if recent_d_100 > 3.0 and recent_k_100 > 0:
        score += 0.25; reasons.append("%D acompaña el impulso alcista reciente")
    elif recent_d_100 < -3.0 and recent_k_100 < 0:
        score -= 0.25; reasons.append("%D acompaña el impulso bajista reciente")
    if delta>5:
        score+=0.65; reasons.append("%K recupera terreno en el tramo final")
    elif delta< -5:
        score-=0.65; reasons.append("%K pierde terreno en el tramo final")
    cross_up=(k[ix[-2]]<=d[ix[-2]] and k[ix[-1]]>d[ix[-1]])
    cross_dn=(k[ix[-2]]>=d[ix[-2]] and k[ix[-1]]<d[ix[-1]])
    if cross_up:
        score+=1.0; reasons.append("cruce alcista reciente de %K sobre %D")
    if cross_dn:
        score-=1.0; reasons.append("cruce bajista reciente de %K bajo %D")
    if accel>2:
        score+=.35; reasons.append("aceleración alcista reciente")
    elif accel< -2:
        score-=.35; reasons.append("aceleración bajista reciente")
    if kv[-1]>=85 and slope_k_100<0:
        score-=.45; reasons.append("onda gira hacia abajo desde zona de sobrecompra")
    elif kv[-1]<=15 and slope_k_100>0:
        score+=.45; reasons.append("onda gira hacia arriba desde zona de sobreventa")

    # Biblioteca geométrica aplicada a la serie reconstruida.
    full_k = k[ids]
    def pivots(series, radius=4, min_move=5.0):
        peaks=[]; troughs=[]
        for j in range(radius, len(series)-radius):
            win=series[j-radius:j+radius+1]
            if series[j] >= np.max(win) and series[j]-np.min(win) >= min_move:
                peaks.append((j,float(series[j])))
            if series[j] <= np.min(win) and np.max(win)-series[j] >= min_move:
                troughs.append((j,float(series[j])))
        return peaks,troughs
    all_peaks, all_troughs = pivots(full_k)
    if len(all_peaks)>=2:
        p0,p1=all_peaks[-2],all_peaks[-1]
        if p1[1] > p0[1]+4:
            reasons.append("crestas ascendentes: máximos de onda crecientes"); score += .25
        elif p1[1] < p0[1]-4:
            reasons.append("crestas descendentes: máximos de onda decrecientes"); score -= .25
        else:
            reasons.append("doble techo aproximado / crestas de altura similar")
    if len(all_troughs)>=2:
        t0,t1=all_troughs[-2],all_troughs[-1]
        if t1[1] > t0[1]+4:
            reasons.append("valles ascendentes: mínimos de onda crecientes"); score += .35
        elif t1[1] < t0[1]-4:
            reasons.append("valles descendentes: mínimos de onda decrecientes"); score -= .35
        else:
            reasons.append("doble suelo aproximado / valles de altura similar")
    amp=float(np.nanpercentile(kv,90)-np.nanpercentile(kv,10))
    if amp<12:
        reasons.append("onda comprimida y de amplitud baja: riesgo de lateralidad"); score *= .82
    elif amp>55:
        reasons.append("onda amplia: oscilación intensa y posible sobreextensión")
    if len(full_k)>=40:
        half=len(full_k)//2
        amp_old=float(np.nanpercentile(full_k[:half],90)-np.nanpercentile(full_k[:half],10))
        amp_new=float(np.nanpercentile(full_k[half:],90)-np.nanpercentile(full_k[half:],10))
        if amp_old>1:
            ratio=amp_new/amp_old
            if ratio>1.25: reasons.append("amplitud creciente: expansión de las oscilaciones")
            elif ratio<.75: reasons.append("amplitud decreciente: compresión de las oscilaciones")

    # Autocorrelación y Fourier caracterizan ciclos, sin convertirlos en certeza.
    cycle_note = "ciclo no estimable"
    if len(full_k)>=60:
        series=np.nan_to_num(full_k-np.nanmean(full_k))
        max_lag=min(len(series)//3, max(8, len(series)//2))
        ac=[]
        for lag in range(5,max_lag):
            a=series[:-lag]; b2=series[lag:]
            if np.std(a)>1e-6 and np.std(b2)>1e-6:
                ac.append((float(np.corrcoef(a,b2)[0,1]),lag))
        if ac:
            best=max(ac,key=lambda z:z[0])
            cycle_note=(f"periodicidad aproximada: {best[1]} muestras, autocorrelación {best[0]:.2f}"
                        if best[0]>.35 else "sin ciclo repetitivo dominante claro")
        spectrum=np.abs(np.fft.rfft(series))
        if len(spectrum)>3:
            spectrum[0]=0; dom=int(np.argmax(spectrum))
            reasons.append(f"componente dominante de Fourier: frecuencia relativa {dom/max(1,len(series)-1):.3f}")
    reasons.append(cycle_note)

    # Enfoque de oportunidad: la señal direccional no debe depender solo de
    # cruces confirmados. Si el score compuesto queda cerca de cero, usamos
    # una lectura de impulso del tramo final como desempate prudente.
    # Esto aumenta avisos tempranos, pero NO demuestra que el objetivo en puntos
    # sea alcanzable: el estocástico aislado no contiene escala de precio.
    momentum = (recent_k_100 * 0.45 + recent_d_100 * 0.20
                + delta * 0.12 + (spread * 0.10))
    # En capturas legibles la app siempre se decanta por una dirección.
    # Primero manda la puntuación conjunta; si queda neutral, desempata el
    # impulso más reciente y, después, la pendiente/posición relativa de K y D.
    if score >= 2.0:
        decision = "ALCISTA"
    elif score <= -2.0:
        decision = "BAJISTA"
    elif score > 0.0:
        decision = "ALCISTA"
        reasons.append("dirección alcista por predominio de la puntuación conjunta")
    elif score < 0.0:
        decision = "BAJISTA"
        reasons.append("dirección bajista por predominio de la puntuación conjunta")
    elif momentum > 0.0:
        decision = "ALCISTA"
        reasons.append(f"desempate por impulso final alcista ({momentum:+.2f})")
    elif momentum < 0.0:
        decision = "BAJISTA"
        reasons.append(f"desempate por impulso final bajista ({momentum:+.2f})")
    else:
        # Empate matemático exacto: usar el último cambio conjunto de K/D.
        last_move = float((kv[-1]-kv[-min(6,len(kv))]) + (dv[-1]-dv[-min(6,len(dv))]))
        if last_move > 0.0:
            decision = "ALCISTA"
        elif last_move < 0.0:
            decision = "BAJISTA"
        elif spread > 0.0 or (spread == 0.0 and kv[-1] >= 50.0):
            decision = "ALCISTA"
        else:
            decision = "BAJISTA"
        reasons.append("desempate direccional: ventaja mínima; confianza muy baja")
    strength=abs(score)
    confidence=("Confluencia alta (sin calibrar)" if strength>=3.0 and len(reasons)>=4
                else "Confluencia moderada (sin calibrar)" if strength>=1.5
                else "Ventaja débil: dirección elegida por desempate; riesgo elevado")
    # Dibujo de trazas reconstruidas para auditar lo que detectó el programa.
    for level in (20,50,80):
        yy=int(y0+ph*(1-level/100)); draw.line((x0,yy,x1,yy),fill=(115,115,115),width=1)
    def paint(series,color):
        pts=[]
        for j in ix:
            xx=int(x0+j); yy=int(y0+ph*(1-series[j]/100)); pts.append((xx,yy))
        if len(pts)>1: draw.line(pts,fill=color,width=3)
    paint(k,(30,145,255)); paint(d,(255,145,25))
    lines=[f"DIRECCIÓN ESTIMADA PRÓXIMA VELA 4H: {decision}",
           "Objetivo de referencia: DAX +20 puntos · NASDAQ 100 +40 puntos (no garantizado ni calculable desde el estocástico aislado).",
           "La señal indica sesgo direccional; no proporciona un precio de entrada ni confirma que haya recorrido libre hasta el objetivo.",
           f"Puntuación direccional interna: {score:+.2f} (prioridad a puntuación conjunta; desempate por impulso y posición final).",
           f"Confluencia interna: {confidence} (no equivale a probabilidad de acierto).",
           f"Lectura estimada: %K {kv[-1]:.1f} · %D {dv[-1]:.1f} · amplitud {amp:.1f}/100.",
           f"Pendiente normalizada por 100 píxeles: %K {slope_k_100:+.2f} · %D {slope_d_100:+.2f}; aceleración {accel:+.2f}.",
           "Análisis interno de ondas y patrones:"]
    lines += ["• "+x for x in reasons] if reasons else ["• No hay rasgos direccionales suficientes."]
    lines.append("La señal se basa solo en el estocástico de la imagen. No verifica divergencias reales con el precio ni anticipa noticias, gaps o cambios bruscos.")
    lines.append("No existe predicción exacta garantizada; la señal debe validarse con resultados históricos.")
    return "\n".join(lines),annotated,decision,confidence



# -------------------------------------------------------------------
# MEMORIA DE PATRONES: aprende de capturas anteriores ya evaluadas.
# Los rasgos se guardan dentro de reasoning para no alterar el esquema SQL.
# -------------------------------------------------------------------
PATTERN_MARKER = "\n\n[[STOCHASTIC_PATTERN_FEATURES]]"


def extract_stochastic_features(image):
    """Extrae una firma %K/%D normalizada al tramo realmente visible.

    La posición horizontal de la onda en la captura no altera la firma:
    sirve tanto si el extremo visible queda en mitad de la pantalla como
    si llega al borde derecho. No rellena el espacio vacío posterior.
    """
    import numpy as np
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    if h < 180 or w < 350:
        return None
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    y0, y1 = int(h * .04), int(h * .96)
    x0, x1 = int(w * .025), int(w * .975)
    cr, cg, cb = r[y0:y1, x0:x1], g[y0:y1, x0:x1], b[y0:y1, x0:x1]
    blue = (cb > 70) & (cb > cr * 1.12) & (cb > cg * 1.02) & ((cb-cr) > 15)
    orange = (cr > 115) & (cg > 45) & (cr > cb * 1.12) & (cg > cb * 1.05) & ((cr-cb) > 25)

    def trace(mask):
        vals = np.full(mask.shape[1], np.nan)
        for xx in range(mask.shape[1]):
            yy = np.flatnonzero(mask[:, xx])
            if 0 < len(yy) <= 24:
                vals[xx] = float(np.median(yy))
        return vals

    ky, dy = trace(blue), trace(orange)
    # Solo usar columnas donde se han detectado ambas curvas.
    common = np.isfinite(ky) & np.isfinite(dy)
    ids = np.flatnonzero(common)
    if len(ids) < max(35, int((x1-x0) * .12)):
        return None
    left, right = int(ids[0]), int(ids[-1])
    # Recortar al tramo dibujado: ignora margen izquierdo/derecho y evita
    # que una captura con la onda centrada se convierta en una falsa meseta.
    local_x = np.arange(left, right + 1)
    k_part, d_part = ky[left:right+1], dy[left:right+1]
    good = np.isfinite(k_part) & np.isfinite(d_part)
    if good.sum() < 35 or good.mean() < .55:
        return None
    # Interpolar únicamente dentro del tramo común observado; nunca extrapolar
    # más allá del primer/último píxel de las dos líneas.
    k_part = np.interp(local_x, local_x[good], k_part[good])
    d_part = np.interp(local_x, local_x[good], d_part[good])
    ph = y1-y0
    k = np.clip(100 * (ph-k_part) / ph, 0, 100)
    d = np.clip(100 * (ph-d_part) / ph, 0, 100)
    # Normalizar ambas curvas a 48 puntos para comparar formas aunque la
    # captura tenga otra anchura o el usuario deje la onda en otra posición.
    x_old = np.linspace(0, 1, len(k))
    x_new = np.linspace(0, 1, 48)
    ks = np.interp(x_new, x_old, k)
    ds = np.interp(x_new, x_old, d)
    tail = min(12, len(k))
    return {
        "version": 2,
        "k": [round(float(v), 2) for v in ks],
        "d": [round(float(v), 2) for v in ds],
        "k_end": round(float(k[-1]), 2),
        "d_end": round(float(d[-1]), 2),
        "k_slope": round(float(np.polyfit(np.arange(tail), k[-tail:], 1)[0]), 3),
        "d_slope": round(float(np.polyfit(np.arange(tail), d[-tail:], 1)[0]), 3),
        "visible_span_px": int(right-left+1),
    }


def read_pattern_features(row):
    raw = row.get("reasoning") or ""
    if PATTERN_MARKER not in raw:
        return None
    try:
        obj = json.loads(raw.split(PATTERN_MARKER, 1)[1].split(EVAL_MARKER, 1)[0].strip())
        if (len(obj.get("k", [])) == 48 and len(obj.get("d", [])) == 48
                and int(obj.get("version", 0) or 0) >= 2):
            return obj
    except Exception:
        pass
    return None


def append_pattern_features(reasoning, features):
    base = (reasoning or "").split(PATTERN_MARKER, 1)[0].split(EVAL_MARKER, 1)[0].rstrip()
    return base + PATTERN_MARKER + json.dumps(features, ensure_ascii=False)


def pattern_similarity(a, b):
    """0..100: combina parecido de forma y proximidad de niveles."""
    import numpy as np
    try:
        ak, ad = np.asarray(a["k"], dtype=float), np.asarray(a["d"], dtype=float)
        bk, bd = np.asarray(b["k"], dtype=float), np.asarray(b["d"], dtype=float)
        if min(len(ak), len(ad), len(bk), len(bd)) != 48:
            return 0.0
        av = np.r_[ak, ad]
        bv = np.r_[bk, bd]
        if np.std(av) < 1e-6 or np.std(bv) < 1e-6:
            corr = 0.0
        else:
            corr = float(np.corrcoef(av, bv)[0, 1])
        corr = max(0.0, min(1.0, (corr + 1) / 2))
        proximity = max(0.0, 1.0 - float(np.mean(np.abs(av-bv))) / 100.0)
        end_similarity = max(0.0, 1.0 - (abs(float(a.get("k_end", ak[-1]))-float(b.get("k_end", bk[-1]))) + abs(float(a.get("d_end", ad[-1]))-float(b.get("d_end", bd[-1]))))/200.0)
        return 100.0 * (0.50*corr + 0.30*proximity + 0.20*end_similarity)
    except Exception:
        return 0.0


def pattern_memory_report(current_features, historical_rows, current_decision, instrument, section):
    """Compara con capturas evaluadas del mismo índice y temporalidad."""
    if not current_features:
        return "\n\nMEMORIA DE PATRONES: no se pudo extraer una firma legible de esta captura.", current_decision
    candidates = []
    checked = 0
    for row in historical_rows[:60]:
        if row.get("section") != section or row.get("instrument") != instrument:
            continue
        ev = read_evaluation(row)
        outcome = ev.get("outcome") or row.get("outcome") or ""
        if outcome not in ("Se cumplió", "No se cumplió", "Sí, acertó", "No, falló", "Predicción acertada", "Predicción fallida"):
            continue
        features = read_pattern_features(row)
        if features is None and row.get("image_path"):
            data = get_image_bytes(row.get("image_path"))
            if data:
                try:
                    features = extract_stochastic_features(load_image(data))
                except Exception:
                    features = None
        if features is None:
            continue
        checked += 1
        similarity = pattern_similarity(current_features, features)
        if similarity >= 72.0:
            candidates.append((similarity, row, ev, outcome))

    candidates.sort(key=lambda x: x[0], reverse=True)
    matches = candidates[:20]
    header = f"\n\nMEMORIA DE PATRONES ({instrument} · {section}):"
    if not matches:
        return (header + f" todavía no hay ejemplos históricos suficientemente parecidos. Se han podido comparar {checked} capturas evaluadas; la biblioteca seguirá creciendo."), current_decision

    bull = bear = 0
    bull_points, bear_points = [], []
    for sim, row, ev, outcome in matches:
        old_decision = str(row.get("decision") or "").upper()
        old_bull = old_decision.startswith("ALCISTA") or old_decision in ("LARGO", "LONG")
        old_bear = old_decision.startswith("BAJISTA") or old_decision in ("CORTO", "SHORT")
        success = outcome in ("Se cumplió", "Sí, acertó", "Predicción acertada")
        if old_bull or old_bear:
            realized_bull = old_bull if success else old_bear
            if realized_bull:
                bull += 1
            else:
                bear += 1
        bp = float(ev.get("bullish_points", ev.get("favorable_points", 0)) or 0)
        sp = float(ev.get("bearish_points", ev.get("adverse_points", 0)) or 0)
        bull_points.append(bp)
        bear_points.append(sp)

    directional_n = bull + bear
    if directional_n:
        bull_pct = 100.0 * bull / directional_n
        bear_pct = 100.0 * bear / directional_n
    else:
        bull_pct = bear_pct = 0.0
    avg_sim = sum(x[0] for x in matches) / len(matches)
    avg_bull = sum(bull_points)/len(bull_points) if bull_points else 0.0
    avg_bear = sum(bear_points)/len(bear_points) if bear_points else 0.0
    lines = [
        f"{len(matches)} patrones similares encontrados (semejanza media {avg_sim:.1f}/100; umbral 72).",
        f"Entre los patrones con dirección identificable: alcista después {bull}/{directional_n} ({bull_pct:.1f}%) · bajista después {bear}/{directional_n} ({bear_pct:.1f}%).",
        f"Recorrido medio registrado en esas capturas: +{avg_bull:.1f} puntos alcistas y {avg_bear:.1f} puntos bajistas.",
        "Estos porcentajes describen el pequeño histórico comparable, no una probabilidad garantizada ni una expectativa neta de costes."
    ]
    adjusted = current_decision
    # La memoria solo aporta una señal precoz si hay al menos 8 ejemplos comparables,
    # un sesgo >=70% y la lectura técnica actual no contradice ese sesgo.
    if directional_n >= 8 and bull_pct >= 70 and current_decision in ("ESPERAR", "ALCISTA PRECOZ", "ALCISTA"):
        if current_decision == "ESPERAR":
            adjusted = "ALCISTA PRECOZ"
            lines.append("APOYO DEL HISTÓRICO: patrón repetido con sesgo alcista fuerte; eleva ESPERAR a ALCISTA PRECOZ, pendiente de confirmación.")
        else:
            lines.append("APOYO DEL HISTÓRICO: coincide con el sesgo alcista de la lectura actual.")
    elif directional_n >= 8 and bear_pct >= 70 and current_decision in ("ESPERAR", "BAJISTA PRECOZ", "BAJISTA"):
        if current_decision == "ESPERAR":
            adjusted = "BAJISTA PRECOZ"
            lines.append("APOYO DEL HISTÓRICO: patrón repetido con sesgo bajista fuerte; eleva ESPERAR a BAJISTA PRECOZ, pendiente de confirmación.")
        else:
            lines.append("APOYO DEL HISTÓRICO: coincide con el sesgo bajista de la lectura actual.")
    elif directional_n >= 8 and ((bull_pct >= 70 and current_decision.startswith("BAJISTA")) or (bear_pct >= 70 and current_decision.startswith("ALCISTA"))):
        lines.append("AVISO: el histórico comparable contradice la señal actual; no se fuerza un cambio automático.")
    else:
        lines.append("Aprendizaje en formación: aún no hay suficientes repeticiones para modificar la señal.")
    return header + "\n" + "\n".join("• " + x for x in lines), adjusted

def wave_theory_text():
    return """### Biblioteca de ondas y osciladores

**1. Geometría de cada onda**
- Senoidal/redondeada: giro progresivo; observar si las dos líneas acompañan el giro.
- Puntiaguda: cambio rápido y brusco; puede reflejar impulso o ruido.
- Achatada/meseta: persistencia en una zona; en tendencia fuerte no implica giro.
- Asimétrica: subida y bajada con duraciones distintas; comparar pendiente y tiempo de cada fase.
- Doble cresta / doble valle: dos intentos en zona similar; comprobar si el segundo impulso es menor o mayor.
- Onda truncada: no alcanza el extremo del ciclo anterior; posible pérdida de fuerza, nunca confirmación aislada.

**2. Amplitud y energía visual**
- Amplitud creciente: oscilaciones cada vez más profundas; posible aumento de impulso.
- Amplitud decreciente: compresión; puede preceder expansión, pero no indica su dirección.
- Alternancia de ondas grandes y pequeñas: cambio de régimen o pausa.
- Medir rango pico-valle, desviación, pendiente, aceleración y duración. Comparar ventanas de igual longitud.

**3. Relación %K / %D**
- %K rápida y %D suavizada: cruce alcista/bajista, separación, convergencia, cruce fallido y latencia.
- Cruce con ambas líneas inclinadas en la misma dirección suele ser más coherente que cruce plano.
- Separación creciente puede mostrar aceleración; convergencia puede avisar de pérdida de impulso.
- Cruces repetidos en zona estrecha pueden ser ruido lateral.

**4. Patrones clásicos del oscilador**
- Divergencia alcista: precio hace mínimo inferior y oscilador mínimo superior.
- Divergencia bajista: precio hace máximo superior y oscilador máximo inferior.
- Fallo de oscilación: el indicador no confirma un nuevo extremo y gira antes; alerta de posible cambio.
- Doble suelo/techo del oscilador, fallo de continuación, giro desde 20/80 y centro 50 como zona de equilibrio.
- En una captura SOLO del estocástico no se puede verificar divergencia precio-oscilador: hace falta precio histórico sincronizado.

**5. Matemática de señales**
- Suavizado robusto, derivada (pendiente), segunda derivada (aceleración), amplitud, frecuencia y duración de ciclos.
- Autocorrelación para estimar repetición; Fourier para componentes periódicas; wavelets para cambios locales de frecuencia/escala.
- Detección de cambios de régimen y similitud entre fragmentos históricos.
- Estas técnicas describen la señal pasada; no descubren una ley estable ni conocen el futuro.

**6. Confirmaciones y trampas**
- Sobrecompra/sobreventa no significan automáticamente caída/subida.
- Una onda completa puede tardar varias velas; el indicador puede permanecer extremo en tendencia fuerte.
- La captura aislada no contiene volumen, precio, soportes, noticias, spread ni estructura de mercado.
- No se deben sumar como pruebas independientes varios rasgos que proceden de la misma línea matemática.

**7. Validación necesaria**
- Guardar cada pronóstico antes de conocer el resultado y evaluar la siguiente vela 4H.
- Separar DAX/NASDAQ y no mezclar 4H con diario.
- Medir acierto direccional, matriz de confusión, cobertura (cuántas veces no espera), rendimiento tras costes y resultados fuera de muestra.
- No mostrar porcentajes de acierto hasta disponer de una muestra suficiente y evitar ajustar reglas a los mismos datos con que se evalúan.
"""


def make_wave_atlas():
    """Genera esquemas educativos locales; no son señales de mercado."""
    import math
    from PIL import Image, ImageDraw
    W,H=1000,620
    canvas=Image.new("RGB",(W,H),(18,22,30)); draw=ImageDraw.Draw(canvas)
    items=[
        ("Redondeada",lambda t: .5-.38*math.cos(2*math.pi*t)),
        ("Puntiaguda",lambda t: .5-.42*(2*abs(2*((t+.25)%1)-1)-1)),
        ("Meseta / achatada",lambda t: .5-.38*math.tanh(5*math.sin(2*math.pi*t))),
        ("Doble cresta",lambda t: .5-.32*(math.sin(2*math.pi*t)**2)-.08*math.sin(2*math.pi*t)),
        ("Amplitud decreciente",lambda t: .5-(.42*(1-.65*t))*math.sin(6*math.pi*t)),
        ("Amplitud creciente",lambda t: .5-(.12+.32*t)*math.sin(6*math.pi*t)),
    ]
    for i,(name,fn) in enumerate(items):
        col=i%2; row=i//2
        x=24+col*492; y=20+row*198
        draw.rounded_rectangle((x,y,x+460,y+170),radius=12,outline=(75,88,105),width=2,fill=(27,33,44))
        draw.text((x+14,y+10),name,fill=(235,240,248))
        gx0,gy0=x+15,y+42; gw,gh=430,108
        draw.line((gx0,gy0+gh/2,gx0+gw,gy0+gh/2),fill=(75,85,100),width=1)
        pts=[]
        for j in range(gw):
            t=j/(gw-1)*2.5
            val=max(0,min(1,fn(t)))
            pts.append((gx0+j,gy0+(1-val)*gh))
        draw.line(pts,fill=(55,165,245),width=3)
    return canvas


# -------------------------------------------------------------------
# ESTADO DE CONEXIÓN
# -------------------------------------------------------------------
with st.sidebar:
    st.header("Configuración")
    st.info("Objetivos iniciales: DAX +20 puntos · NASDAQ 100 +40 puntos.")
    st.caption("Análisis visual experimental centrado en las ondas del estocástico: crestas, valles, amplitud, pendiente y cruces.")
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

    if section == "4H":
        with st.expander("🌊 Biblioteca visual y teoría completa de ondas", expanded=False):
            st.markdown(wave_theory_text())
            st.markdown("**Esquemas didácticos de formas de onda**")
            st.image(make_wave_atlas(), caption="Ejemplos geométricos de ondas: material didáctico, no patrones predictivos por sí solos.", use_container_width=True)
            st.code(r"""Redondeada:       __/‾‾\__       giro progresivo
Puntiaguda:       /\              giro rápido
Achatada:       __/‾‾‾‾\__         meseta
Doble cresta:     /\__/\__        dos máximos
Doble valle:      \/‾‾\/‾‾         dos mínimos
Amplitud decreciente:  /\  /\  /\   compresión
Amplitud creciente:    /\   /\    /\  expansión""")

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
                "Subir SOLO captura del estocástico" if section == "4H" else "Subir captura del gráfico",
                type=["png", "jpg", "jpeg", "webp"],
                key=f"image_{section}",
            )
            st.caption("4H: sube la captura ampliada del estocástico, con las dos líneas y sus datos visibles en la esquina superior izquierda si aparecen. El análisis detallado queda interno; aquí solo verás la dirección estimada de la próxima vela.")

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
            st.info("La decisión 4H se calculará automáticamente a partir de la imagen del estocástico. No tendrás que elegir Largo/Corto manualmente.")
            decision = "Pendiente de análisis automático"
        entry_level = st.text_input(
            "Nivel de entrada (opcional; no se calcula desde el estocástico)",
            key=f"entry_{section}",
            placeholder="Dejar vacío si no hay nivel fiable",
        )
        stop_level = st.text_input(
            "Nivel de stop (opcional; no se calcula desde el estocástico)",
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
                pattern_features = None
                memory_text = ""
                if section == "4H":
                    vision_report, marked_image, auto_decision, auto_confidence = stochastic_only_analysis(img)
                    decision = auto_decision
                    pattern_features = extract_stochastic_features(img)
                else:
                    vision_report, marked_image = visual_diagnostics(img)
                    auto_confidence = "No aplicable"
                reasoning = (reasoning.strip() + "\n\n" + vision_report).strip()
                digest = image_digest(image_bytes)
                existing = fetch_rows(section=section, instrument=instrument, limit=5000)
                if section == "4H" and pattern_features:
                    memory_text, memory_decision = pattern_memory_report(
                        pattern_features, existing, decision, instrument, section
                    )
                    reasoning = (reasoning + memory_text).strip()
                    decision = memory_decision
                    reasoning = append_pattern_features(reasoning, pattern_features)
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
                        "analysis_status": (check_message + (f" · Confianza: {auto_confidence}" if section == "4H" else "")),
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
                    if section == "4H":
                        st.subheader(f"PRÓXIMA VELA 4 HORAS: {decision}")
                        if memory_text:
                            st.info(memory_text)
                        st.caption("La comparación histórica se basa en capturas evaluadas del mismo índice y temporalidad.")
                    else:
                        st.markdown("**Comprobación visual**")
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
    st.subheader("Histórico de subidas y evaluación")
    st.write(
        "Cada captura se evalúa con el movimiento ocurrido DESPUÉS de subirla: "
        "en 4H anota el máximo recorrido alcista y bajista dentro de las cuatro horas siguientes. "
        "Estos resultados quedan guardados para estudiar el comportamiento histórico de cada tipo de señal. "
        "Puedes corregir la evaluación más adelante."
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
        st.info("No hay capturas guardadas en este apartado.")
    else:
        st.caption(f"{len(rows)} registros encontrados. Pulsa cada registro para abrirlo y evaluarlo.")
        for row in rows:
            evaluation = read_evaluation(row)
            title = (
                f"{row.get('market_date')} {row.get('market_time')} · "
                f"{row.get('instrument')} · {row.get('decision')} · "
                f"{evaluation.get('outcome', 'Pendiente de evaluar')}"
            )
            with st.expander(title, expanded=False):
                display_analysis_card(row)
                image_data = get_image_bytes(row.get("image_path"))
                if image_data:
                    try:
                        st.image(
                            load_image(image_data),
                            caption=row.get("image_name"),
                            use_container_width=True,
                        )
                    except Exception:
                        st.warning("No se pudo mostrar la imagen guardada.")
                else:
                    st.warning("No se ha podido descargar la captura del almacenamiento.")

                st.markdown("**Evaluar esta predicción**")
                outcome_options = ["Se cumplió", "No se cumplió", "No entré"]
                saved_outcome = evaluation.get("outcome")
                legacy = {"Sí, acertó": "Se cumplió", "No, falló": "No se cumplió"}
                saved_outcome = legacy.get(saved_outcome, saved_outcome)
                default_outcome = saved_outcome if saved_outcome in outcome_options else "Se cumplió"
                with st.form(f"eval_{row['id']}"):
                    period_text = "las cuatro horas posteriores a la captura" if row.get("section") == "4H" else "la siguiente sesión / jornada posterior a la captura"
                    outcome = st.radio(
                        f"Dentro de {period_text}, ¿se cumplió la dirección prevista?",
                        outcome_options,
                        index=outcome_options.index(default_outcome),
                        horizontal=True,
                        key=f"outcome_{row['id']}",
                    )
                    c1, c2 = st.columns(2)
                    with c1:
                        bullish = st.number_input(
                            f"Máximo recorrido ALCISTA (puntos) en {period_text}",
                            min_value=0.0, max_value=100000.0,
                            value=float(evaluation.get("bullish_points", evaluation.get("favorable_points", 0.0))),
                            step=1.0, key=f"bull_{row['id']}",
                        )
                    with c2:
                        bearish = st.number_input(
                            f"Máximo recorrido BAJISTA (puntos) en {period_text}",
                            min_value=0.0, max_value=100000.0,
                            value=float(evaluation.get("bearish_points", evaluation.get("adverse_points", 0.0))),
                            step=1.0, key=f"bear_{row['id']}",
                        )
                    note = st.text_input(
                        "Comentario (opcional)",
                        value=evaluation.get("notes", ""),
                        key=f"note_{row['id']}",
                    )
                    submitted = st.form_submit_button(
                        "Guardar evaluación de esta captura", type="primary", use_container_width=True
                    )
                if submitted:
                    try:
                        save_outcome(row["id"], outcome, bullish, bearish, note)
                        st.success("Evaluación guardada junto a esta captura.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"No se pudo guardar la evaluación: {exc}")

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
    evaluated = [r for r in rows if read_evaluation(r).get("outcome") or r.get("outcome")]
    if evaluated:
        st.markdown("#### Datos acumulados para entrenamiento")
        st.caption("La app conserva cada resultado y permite comparar señales fuertes, precoces y esperas. No cambia automáticamente los umbrales hasta que haya una muestra suficiente y verificable.")
        by_signal = {}
        for r in evaluated:
            ev = read_evaluation(r)
            signal = r.get("decision") or "Sin señal"
            item = by_signal.setdefault(signal, {"n": 0, "hit": 0, "bull": [], "bear": []})
            result = ev.get("outcome", r.get("outcome", ""))
            if result == "No entré":
                continue
            item["n"] += 1
            if result in ("Se cumplió", "Sí, acertó", "Predicción acertada"):
                item["hit"] += 1
            item["bull"].append(float(ev.get("bullish_points", ev.get("favorable_points", 0)) or 0))
            item["bear"].append(float(ev.get("bearish_points", ev.get("adverse_points", 0)) or 0))
        for signal, item in by_signal.items():
            # Puede haber registros "No entré" sin recorridos; no dividir
            # entre cero ni presentar medias vacías como si fueran datos.
            if item["n"] == 0:
                continue
            rate = 100 * item["hit"] / item["n"]
            bull_avg = sum(item["bull"]) / len(item["bull"]) if item["bull"] else None
            bear_avg = sum(item["bear"]) / len(item["bear"]) if item["bear"] else None
            bull_txt = f"{bull_avg:.1f} pts" if bull_avg is not None else "sin datos"
            bear_txt = f"{bear_avg:.1f} pts" if bear_avg is not None else "sin datos"
            st.write(f"**{signal}** · {item['n']} evaluaciones · {rate:.1f}% cumplidas · media recorrido alcista {bull_txt} · media recorrido bajista {bear_txt}")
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
        ["Predicción acertada", "Predicción fallida", "No entrado", "Operación fallida", "Pendiente"],
    ):
        col.metric(key, counts[key])

    decided = (
        counts["Predicción acertada"]
        + counts["Predicción fallida"]
        + counts["Objetivo alcanzado"]
        + counts["Stop alcanzado"]
        + counts["Operación fallida"]
    )
    if decided > 0:
        win_rate = (counts["Predicción acertada"] + counts["Objetivo alcanzado"]) / decided * 100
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
            if outcome not in ("Objetivo alcanzado", "Stop alcanzado", "Operación fallida", "Predicción acertada", "Predicción fallida"):
                continue
            instrument = row.get("instrument") or "Sin índice"
            market_time = (row.get("market_time") or "Sin hora")[:5]
            key = (instrument, market_time)
            grouped.setdefault(key, {"objetivos": 0, "stops": 0, "fallidas": 0})
            if outcome in ("Objetivo alcanzado", "Predicción acertada"):
                grouped[key]["objetivos"] += 1
            elif outcome in ("Stop alcanzado", "Predicción fallida"):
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
