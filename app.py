import streamlit as st
import sqlite3
import json
import uuid
import hashlib
from datetime import datetime, date, time
from pathlib import Path
from io import BytesIO

from PIL import Image, ImageOps

# ============================================================
# CONFIGURACIÓN
# ============================================================
st.set_page_config(
    page_title="Analizador DAX / NASDAQ",
    page_icon="📈",
    layout="wide",
)

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "historial_trading.db"

st.title("📈 Analizador y entrenamiento DAX / NASDAQ 100")
st.caption("Análisis por separado de 4 horas y gráfico diario, con historial de resultados.")

# Supabase opcional: configurar en Streamlit Cloud > Settings > Secrets.
# Ejemplo:
# SUPABASE_URL = "https://TU-PROYECTO.supabase.co"
# SUPABASE_KEY = "TU-CLAVE-ANON"
# Esta versión usa SQLite local como modo inmediato. En Streamlit Cloud
# el almacenamiento local puede perderse al reiniciar o redeplegar la app.
SUPABASE_CONFIGURED = False

# ============================================================
# BASE DE DATOS LOCAL
# ============================================================
def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_conn() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            market_date TEXT NOT NULL,
            market_time TEXT NOT NULL,
            section TEXT NOT NULL,
            instrument TEXT NOT NULL,
            image_name TEXT,
            image_hash TEXT,
            image_bytes BLOB,
            decision TEXT NOT NULL,
            entry_level TEXT,
            target_points REAL,
            stop_level TEXT,
            reasoning TEXT,
            analysis_status TEXT,
            outcome TEXT,
            outcome_reason TEXT,
            missed_points REAL,
            outcome_notes TEXT,
            outcome_at TEXT,
            rule_version TEXT
        )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_section_date ON analyses(section, market_date)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_instrument ON analyses(instrument)")
        conn.commit()

init_db()

# ============================================================
# UTILIDADES
# ============================================================
def image_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def load_image(data: bytes):
    image = Image.open(BytesIO(data))
    image = ImageOps.exif_transpose(image).convert("RGB")
    return image

def insert_analysis(record):
    with get_conn() as conn:
        conn.execute("""
            INSERT INTO analyses (
                id, created_at, market_date, market_time, section, instrument,
                image_name, image_hash, image_bytes, decision, entry_level,
                target_points, stop_level, reasoning, analysis_status,
                rule_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record["id"], record["created_at"], record["market_date"],
            record["market_time"], record["section"], record["instrument"],
            record["image_name"], record["image_hash"], record["image_bytes"],
            record["decision"], record["entry_level"], record["target_points"],
            record["stop_level"], record["reasoning"], record["analysis_status"],
            record["rule_version"]
        ))
        conn.commit()

def fetch_rows(section=None, instrument=None, limit=5000):
    query = "SELECT * FROM analyses WHERE 1=1"
    params = []
    if section:
        query += " AND section = ?"
        params.append(section)
    if instrument and instrument != "Todos":
        query += " AND instrument = ?"
        params.append(instrument)
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    with get_conn() as conn:
        return conn.execute(query, params).fetchall()

def save_outcome(analysis_id, outcome, reason, missed_points, notes):
    with get_conn() as conn:
        conn.execute("""
            UPDATE analyses
            SET outcome=?, outcome_reason=?, missed_points=?, outcome_notes=?,
                outcome_at=?
            WHERE id=?
        """, (
            outcome, reason, missed_points, notes,
            datetime.now().isoformat(timespec="seconds"), analysis_id
        ))
        conn.commit()

def delete_analysis(analysis_id):
    with get_conn() as conn:
        conn.execute("DELETE FROM analyses WHERE id=?", (analysis_id,))
        conn.commit()

def count_outcomes(rows):
    counts = {
        "Objetivo alcanzado": 0,
        "Stop alcanzado": 0,
        "No entrado": 0,
        "Operación fallida": 0,
        "Pendiente": 0,
    }
    for r in rows:
        key = r["outcome"] or "Pendiente"
        if key in counts:
            counts[key] += 1
    return counts

def display_analysis_card(row):
    outcome = row["outcome"] or "Pendiente de resultado"
    st.markdown(f"**{row['market_date']} · {row['market_time']} · {row['instrument']}**")
    st.caption(f"Decisión: {row['decision']} · Resultado: {outcome}")
    if row["entry_level"]:
        st.write(f"Entrada: {row['entry_level']}")
    if row["target_points"] is not None:
        st.write(f"Objetivo inicial: +{row['target_points']:g} puntos")
    if row["stop_level"]:
        st.write(f"Stop: {row['stop_level']}")
    if row["reasoning"]:
        st.write(row["reasoning"])
    if row["outcome_reason"]:
        st.caption(f"Motivo: {row['outcome_reason']}")
    if row["missed_points"] is not None:
        st.caption(f"Distancia que faltó: {row['missed_points']:g} puntos")

# ============================================================
# ANÁLISIS VISUAL CONSERVADOR
# ============================================================
def basic_image_checks(image):
    """
    Comprueba que la imagen se puede abrir y que tiene resolución suficiente.
    No interpreta automáticamente de forma fiable Bollinger, estocástico,
    escala, velas ni señales. Evita inventar una entrada a partir de píxeles.
    """
    width, height = image.size
    if width < 500 or height < 300:
        return "La captura tiene poca resolución. Sube una imagen más nítida y completa."
    if width / max(height, 1) < 1.15:
        return "La captura parece demasiado estrecha. Intenta incluir el gráfico completo."
    return "Imagen cargada correctamente. La lectura automática de indicadores todavía requiere validación."

def get_target(section, instrument):
    if instrument == "DAX":
        return 20.0
    return 40.0

def section_label(section):
    return "Gráfico 4 horas" if section == "4H" else "Gráfico diario (1D)"

# ============================================================
# BARRA LATERAL
# ============================================================
with st.sidebar:
    st.header("Configuración")
    st.info("Objetivos iniciales: DAX +20 puntos · NASDAQ 100 +40 puntos.")
    st.caption("Los objetivos no se modificarán automáticamente. El programa solo podrá proponer cambios cuando haya suficientes resultados y se validen.")
    st.divider()
    st.markdown("**Almacenamiento**")
    st.warning(
        "Modo actual: base de datos local SQLite. En Streamlit Cloud el archivo local puede desaparecer al reiniciar o redeplegar. Para conservar el historial a largo plazo hay que conectar Supabase."
    )

# ============================================================
# PESTAÑAS PRINCIPALES
# ============================================================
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
        st.write("Sube una captura del gráfico de 4 horas. El objetivo inicial es DAX +20 puntos o NASDAQ 100 +40 puntos.")
        st.caption("Horarios previstos de revisión: DAX 08:00 y 12:00; NASDAQ 100 16:00 y 20:00. La hora de la captura debe ser la real.")
    else:
        st.write("Sube una captura del gráfico diario. Para el entrenamiento histórico, indica la fecha y hora exactas a las que se tomó.")
        st.caption("La captura representa únicamente la información disponible en ese instante. No se debe utilizar información posterior para decidir.")

    with st.form(f"form_{section}", clear_on_submit=False):
        col1, col2 = st.columns(2)
        with col1:
            instrument = st.selectbox("Índice", ["DAX", "NASDAQ 100"], key=f"instrument_{section}")
            capture_date = st.date_input("Fecha de la captura", value=date.today(), key=f"date_{section}")
        with col2:
            capture_time = st.time_input("Hora de la captura", value=datetime.now().time().replace(second=0, microsecond=0), key=f"time_{section}")
            image_file = st.file_uploader(
                "Subir captura del gráfico",
                type=["png", "jpg", "jpeg", "webp"],
                key=f"image_{section}"
            )

        st.markdown("**Registro del análisis**")
        st.caption("En esta versión se guarda la captura y el registro de decisión. No se emite una entrada automática porque todavía no hay una lectura validada de Bollinger, estocástico, velas y escala de precios.")
        decision = st.selectbox(
            "Decisión del análisis",
            ["Pendiente de lectura", "Largo", "Corto", "Esperar confirmación", "No operar"],
            key=f"decision_{section}"
        )
        entry_level = st.text_input("Nivel de entrada (si se conoce)", key=f"entry_{section}", placeholder="Dejar vacío si no hay nivel fiable")
        stop_level = st.text_input("Nivel de stop (si se conoce)", key=f"stop_{section}", placeholder="Dejar vacío si no hay stop fiable")
        target = get_target(section, instrument)
        st.write(f"Objetivo inicial asignado: **+{target:g} puntos**")
        reasoning = st.text_area("Observaciones del análisis", key=f"reason_{section}", placeholder="Contexto, Bollinger, estocástico, velas, soportes/resistencias…")
        submitted = st.form_submit_button("Guardar análisis y captura", type="primary", use_container_width=True)

    if submitted:
        if image_file is None:
            st.error("Primero tienes que subir una captura.")
        else:
            image_bytes = image_file.getvalue()
            try:
                img = load_image(image_bytes)
                check_message = basic_image_checks(img)
                digest = image_digest(image_bytes)
                existing = fetch_rows(section=section, instrument=instrument, limit=5000)
                duplicate = any(r["image_hash"] == digest and r["market_date"] == capture_date.isoformat() for r in existing)
                if duplicate:
                    st.warning("Esta misma imagen ya aparece guardada en este apartado para esa fecha. No se ha duplicado.")
                else:
                    record = {
                        "id": str(uuid.uuid4()),
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                        "market_date": capture_date.isoformat(),
                        "market_time": capture_time.strftime("%H:%M"),
                        "section": section,
                        "instrument": instrument,
                        "image_name": image_file.name,
                        "image_hash": digest,
                        "image_bytes": image_bytes,
                        "decision": decision,
                        "entry_level": entry_level.strip(),
                        "target_points": target,
                        "stop_level": stop_level.strip(),
                        "reasoning": reasoning.strip(),
                        "analysis_status": check_message,
                        "rule_version": "base-0.1"
                    }
                    insert_analysis(record)
                    st.success("Análisis y captura guardados en el historial.")
                    st.info(check_message)
            except Exception as e:
                st.error(f"No se pudo procesar la imagen: {e}")

    st.divider()
    st.markdown(f"**Últimos registros de {title.lower()}**")
    rows = fetch_rows(section=section, limit=10)
    if not rows:
        st.caption("Todavía no hay capturas guardadas en este apartado.")
    else:
        for row in rows:
            with st.container(border=True):
                display_analysis_card(row)

with tab_4h:
    analysis_section("4H")

with tab_1d:
    analysis_section("1D")

# ============================================================
# ENTRENAMIENTO / HISTORIAL
# ============================================================
with tab_training:
    st.subheader("Entrenamiento e historial")
    st.write("Selecciona una operación guardada y registra qué ocurrió después. Los resultados de 4H y 1D se mantienen separados.")
    section_filter = st.selectbox("Apartado", ["4H", "1D"], format_func=section_label, key="training_section")
    instrument_filter = st.selectbox("Índice", ["Todos", "DAX", "NASDAQ 100"], key="training_instrument")
    rows = fetch_rows(section=section_filter, instrument=instrument_filter, limit=5000)

    if not rows:
        st.info("No hay operaciones guardadas en este apartado.")
    else:
        options = {}
        for r in rows:
            label = f"{r['market_date']} {r['market_time']} · {r['instrument']} · {r['decision']} · {r['outcome'] or 'Pendiente'}"
            options[label] = r["id"]
        selected_label = st.selectbox("Selecciona la captura que quieres completar", list(options.keys()))
        selected_id = options[selected_label]
        selected_row = next(r for r in rows if r["id"] == selected_id)

        with st.container(border=True):
            display_analysis_card(selected_row)
            if selected_row["image_bytes"]:
                try:
                    st.image(load_image(selected_row["image_bytes"]), caption=selected_row["image_name"], use_container_width=True)
                except Exception:
                    st.caption("No se pudo mostrar la imagen guardada.")

        st.markdown("### Registrar resultado")
        with st.form("outcome_form"):
            outcome = st.radio(
                "¿Qué ocurrió?",
                ["Objetivo alcanzado", "Stop alcanzado", "No entrado", "Operación fallida"],
                horizontal=False,
                index=0 if selected_row["outcome"] == "Objetivo alcanzado" else
                      1 if selected_row["outcome"] == "Stop alcanzado" else
                      2 if selected_row["outcome"] == "No entrado" else
                      3 if selected_row["outcome"] == "Operación fallida" else 0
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
                    ]
                )
            missed_points = st.number_input(
                "¿Cuántos puntos faltaron para el objetivo? (si corresponde)",
                min_value=0.0, max_value=1000.0, value=0.0, step=0.5
            )
            notes = st.text_input("Nota opcional", placeholder="Ej.: llegó a +19 y giró")
            save_result = st.form_submit_button("Guardar resultado", type="primary", use_container_width=True)

        if save_result:
            save_outcome(selected_id, outcome, reason, missed_points if missed_points > 0 else None, notes.strip())
            st.success("Resultado guardado y asociado a su análisis.")
            st.rerun()

        st.caption("Puedes corregir el resultado más adelante seleccionando de nuevo la misma captura y guardando el resultado actualizado.")

# ============================================================
# ESTADÍSTICAS
# ============================================================
with tab_stats:
    st.subheader("Estadísticas del entrenamiento")
    stat_section = st.selectbox("Apartado para estadísticas", ["4H", "1D"], format_func=section_label, key="stats_section")
    stat_instrument = st.selectbox("Índice para estadísticas", ["Todos", "DAX", "NASDAQ 100"], key="stats_instrument")
    rows = fetch_rows(section=stat_section, instrument=stat_instrument, limit=10000)
    counts = count_outcomes(rows)
    total = len(rows)
    completed = total - counts["Pendiente"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Capturas guardadas", total)
    c2.metric("Resultados registrados", completed)
    c3.metric("Pendientes", counts["Pendiente"])
    st.markdown("#### Resultados")
    cols = st.columns(5)
    for col, key in zip(cols, ["Objetivo alcanzado", "Stop alcanzado", "No entrado", "Operación fallida", "Pendiente"]):
        col.metric(key, counts[key])
    decided = counts["Objetivo alcanzado"] + counts["Stop alcanzado"] + counts["Operación fallida"]
    if decided > 0:
        win_rate = counts["Objetivo alcanzado"] / decided * 100
        st.metric("Porcentaje de objetivos alcanzados sobre operaciones con resultado", f"{win_rate:.1f}%")
        st.caption("Es una estadística descriptiva, no una probabilidad futura ni una rentabilidad. No incluye todavía spread, comisiones, financiación, tamaño de posición ni relación beneficio/riesgo.")
    else:
        st.info("Cuando registres resultados, aparecerán aquí las primeras estadísticas.")

    near_misses = [r for r in rows if r["missed_points"] is not None and r["missed_points"] > 0]
    if near_misses:
        st.markdown("#### Operaciones que se quedaron cerca del objetivo")
        for r in near_misses[:20]:
            st.write(f"- {r['market_date']} · {r['instrument']} · faltaron {r['missed_points']:g} puntos · {r['outcome_reason'] or 'Sin motivo'}")

    st.markdown("#### Exportar historial")
    export_data = []
    for r in rows:
        export_data.append({
            "fecha": r["market_date"],
            "hora": r["market_time"],
            "apartado": r["section"],
            "indice": r["instrument"],
            "decision": r["decision"],
            "entrada": r["entry_level"],
            "objetivo_puntos": r["target_points"],
            "stop": r["stop_level"],
            "resultado": r["outcome"],
            "motivo": r["outcome_reason"],
            "puntos_que_faltaron": r["missed_points"],
            "notas": r["outcome_notes"],
            "id": r["id"],
        })
    if export_data:
        import pandas as pd
        csv_data = pd.DataFrame(export_data).to_csv(index=False).encode("utf-8-sig")
        st.download_button("Descargar historial CSV", data=csv_data, file_name=f"historial_{stat_section}.csv", mime="text/csv")

st.divider()
st.caption(
    "Versión base de registro y entrenamiento. La lectura automática de indicadores y la emisión de señales operativas quedan desactivadas hasta validar de forma fiable la detección de Bollinger, estocástico, velas y escala de precios. No hay conexión directa con XTB ni cotizaciones en tiempo real."
)
