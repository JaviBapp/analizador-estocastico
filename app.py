import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Analizador Estocástico",
    page_icon="📈",
    layout="centered"
)

st.title("📈 Analizador Estocástico")
st.subheader("DAX y US100")

st.write(
    "Sube tus tres capturas de XTB para analizar "
    "las temporalidades de 15 minutos, 1 hora y 4 horas."
)

mercado = st.selectbox(
    "Selecciona el mercado",
    ["DAX", "US100"]
)

st.info("Sube las capturas con las dos líneas del estocástico visibles.")

captura_15 = st.file_uploader(
    "Estocástico de 15 minutos",
    type=["png", "jpg", "jpeg"],
    key="15"
)

captura_1h = st.file_uploader(
    "Estocástico de 1 hora",
    type=["png", "jpg", "jpeg"],
    key="1h"
)

captura_4h = st.file_uploader(
    "Estocástico de 4 horas",
    type=["png", "jpg", "jpeg"],
    key="4h"
)

if st.button("ANALIZAR", use_container_width=True):
    if captura_15 and captura_1h and captura_4h:
        st.success("¡Las tres capturas se han cargado correctamente!")
        st.write("Mercado seleccionado:", mercado)

        st.warning(
            "Esta es la primera versión. "
            "Todavía estamos preparando el análisis automático."
        )
    else:
        st.error("Necesitas subir las tres capturas.")

st.caption("Herramienta de análisis y aprendizaje. No garantiza movimientos del mercado.")
