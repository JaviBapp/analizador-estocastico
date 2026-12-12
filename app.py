import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Analizador DAX y US100",
    page_icon="📈",
    layout="wide"
)

st.title("📈 ANALIZADOR DE MERCADOS")
st.subheader("DAX y US100 | Sistema de análisis estocástico")

st.info(
    "Cada captura debe incluir las velas japonesas, "
    "el estocástico 5,3,3 y el estocástico 21,3,3."
)

mercado = st.selectbox(
    "Selecciona el mercado:",
    ["DAX", "US100"]
)

st.divider()

st.subheader("CARGA DE LAS TRES TEMPORALIDADES")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 15 MINUTOS")
    st.caption("Velas + 5,3,3 + 21,3,3")
    imagen_15 = st.file_uploader(
        "Captura de 15 minutos",
        type=["png", "jpg", "jpeg"],
        key="grafico_15"
    )

with col2:
    st.markdown("### 1 HORA")
    st.caption("Velas + 5,3,3 + 21,3,3")
    imagen_1h = st.file_uploader(
        "Captura de 1 hora",
        type=["png", "jpg", "jpeg"],
        key="grafico_1h"
    )

with col3:
    st.markdown("### 4 HORAS")
    st.caption("Velas + 5,3,3 + 21,3,3")
    imagen_4h = st.file_uploader(
        "Captura de 4 horas",
        type=["png", "jpg", "jpeg"],
        key="grafico_4h"
    )

st.divider()

st.subheader("CONFIGURACIÓN DEL ANÁLISIS")

st.write("🔹 Indicador rápido: 5,3,3")
st.write("🔹 Indicador de confirmación: 21,3,3")

st.write("🔹 Temporalidades: 15 minutos, 1 hora y 4 horas")

st.divider()

if st.button("ANALIZAR MERCADO", type="primary"):

    capturas = [
        ("15 MINUTOS", imagen_15),
        ("1 HORA", imagen_1h),
        ("4 HORAS", imagen_4h)
    ]

    faltantes = [
        nombre for nombre, archivo in capturas
        if archivo is None
    ]

    if faltantes:
        st.error(
            "Faltan estas capturas: " + ", ".join(faltantes)
        )

    else:
        st.success(
            f"Las tres capturas de {mercado} se han recibido correctamente."
        )

        st.warning(
            "El motor inteligente de interpretación está "
            "pendiente de desarrollo. Todavía no genera señales."
        )

        for nombre, archivo in capturas:
            st.markdown(f"### GRÁFICO DE {nombre}")

            imagen = Image.open(archivo)
            st.image(imagen, use_container_width=True)

st.divider()

st.caption(
    "Herramienta experimental de análisis técnico. "
    "Las señales serán estimaciones y no garantías de resultados."
)
