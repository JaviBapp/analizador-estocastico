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
RULE_VERSION = "supabase-training-0.4-daily-checklist"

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

# -------------------------------------------------------------------
# ESTADO DE CONEXIÓN
# -------------------------------------------------------------------
with st.sidebar:
    st.header("Configuración")
    st.info("Objetivos iniciales: DAX +20 puntos · NASDAQ 100 +40 puntos.")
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

    if section == "1D":
        with st.expander("📚 Biblioteca de reglas del análisis diario"):
            st.markdown(
                """
                **Tendencia y estructura**
                - Alcista: máximos y mínimos crecientes. Bajista: máximos y mínimos decrecientes.
                - Lateral: precio oscilando entre zonas sin dirección clara.

                **Velas**
                - Martillo: posible rechazo de precios bajos; gana valor cerca de soporte y tras caída.
                - Estrella fugaz: posible rechazo de precios altos; gana valor cerca de resistencia y tras subida.
                - Envolvente alcista/bajista: posible cambio de control entre compradores y vendedores.
                - Doji: indecisión; por sí solo no confirma giro.

                **Bollinger**
                - Banda estrecha: compresión; no anticipa por sí sola la dirección de la ruptura.
                - Rechazo en banda: necesita confirmación de vela, tendencia y niveles.
                - Ruptura: comprobar cierre, continuidad y posible falsa ruptura.

                **Estocástico**
                - Los cruces en sobrecompra/sobreventa no son señales suficientes por sí solos.
                - En tendencias fuertes puede permanecer mucho tiempo en extremos.
                - Buscar confluencia con estructura, velas y soportes/resistencias.

                **Operativa nocturna**
                - Evitar entradas si hay noticia importante o señales contradictorias.
                - Considerar huecos de apertura, spread, financiación nocturna y liquidez.
                - Un stop no garantiza ejecución al precio exacto si el mercado abre con gap.
                """
            )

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
    "Versión de registro y entrenamiento conectada a Supabase. El apartado diario incorpora "
    "una evaluación asistida por reglas a partir de las observaciones introducidas por el usuario; "
    "todavía no interpreta automáticamente la captura. No hay conexión directa con XTB ni "
    "cotizaciones en tiempo real. Las decisiones son experimentales y deben validarse."
)
