import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Analizador Estocástico",
    page_icon="📈",
    layout="wide"
)

st.title("📈 ANALIZADOR ESTOCÁSTICO")
st.caption("Sistema de análisis técnico para DAX y US100")

st.info(
    "Indicadores: Estocástico 5,3,3 y 21,5,5 | "
    "Temporalidades: 15 minutos, 1 hora y 4 horas"
)

mercado = st.selectbox(
    "Selecciona el mercado",
    ["DAX", "US100"]
)

st.subheader("CARGA DE GRÁFICOS DE XTB")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 15 MINUTOS")
    imagen_15 = st.file_uploader(
        "Captura de 15 minutos",
        type=["png", "jpg", "jpeg"],
        key="imagen_15"
    )

with col2:
    st.markdown("### 1 HORA")
    imagen_1h = st.file_uploader(
        "Captura de 1 hora",
        type=["png", "jpg", "jpeg"],
        key="imagen_1h"
    )

with col3:
    st.markdown("### 4 HORAS")
    imagen_4h = st.file_uploader(
        "Captura de 4 horas",
        type=["png", "jpg", "jpeg"],
        key="imagen_4h"
    )

st.divider()

st.subheader("CONFIGURACIÓN DE LOS ESTOCÁSTICOS")

st.write("🔹 Estocástico rápido: 5,3,3")
st.write("🔹 Estocástico lento: 21,5,5")

st.divider()

st.subheader("ANÁLISIS DEL MERCADO")

if st.button("ANALIZAR MERCADO", type="primary"):

    if not all([imagen_15, imagen_1h, imagen_4h]):
        st.warning("Debes subir las tres capturas.")

    else:
        st.success("Las tres capturas se han recibido correctamente.")

        st.warning(
            "El motor de análisis todavía está en construcción. "
            "Esta versión aún no genera señales de compra o venta."
        )

        for nombre, archivo in [
            ("15 MINUTOS", imagen_15),
            ("1 HORA", imagen_1h),
            ("4 HORAS", imagen_4h)
        ]:
            imagen = Image.open(archivo)
            st.markdown(f"### GRÁFICO: {nombre}")
            st.image(imagen, use_container_width=True)

st.caption(
    "Herramienta experimental. Las posibles señales serán "
    "estimaciones y nunca garantías de resultados."
)
