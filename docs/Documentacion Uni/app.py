import numpy as np
import streamlit as st
import pandas as pd
tab1, tab2,tab3 = st.tabs(["Datos", "Gráficas", "Formulario"])

with tab1:

        st.title("Mi primera app con Streamlit")
        st.title("Título principal")
        st.header("Sección")
        st.subheader("Subsección")
        st.text("Texto simple")
        st.write("Texto con **markdown**, *cursiva*, etc.")
        st.markdown("""
        ### Esto es markdown
        - Item 1
        - Item 2
        """)
        nombre = st.text_input("¿Cómo te llamas?")
        edad = st.number_input("Edad", min_value=0, max_value=120, step=1)
        acepta = st.checkbox("Acepto los términos")
        opcion = st.selectbox("Elige una opción", ["A", "B", "C"])
        fecha = st.date_input("Selecciona una fecha")

        if st.button("Saludar"):
            st.write(f"Hola, {nombre} 👋")


with tab2:

    uploaded_file = st.file_uploader("Sube un archivo CSV", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Vista previa:")
        st.dataframe(df)

    df = pd.DataFrame({
        "Nombre": ["Ana", "Luis", "María"],
        "Edad": [23, 34, 29]
    })
    st.dataframe(df)  # tabla interactiva
    st.table(df.head(2))  # tabla estática


    chart_data = pd.DataFrame(
        np.random.randn(20, 3),
        columns=["A", "B", "C"]
    )

    st.line_chart(chart_data)
    st.bar_chart(chart_data)

with tab3:
    with st.form("mi_formulario"):
        nombre = st.text_input("Nombre")
        edad = st.number_input("Edad", 0, 120, 25)
        enviado = st.form_submit_button("Enviar")

    if enviado:
        st.write(f"Nombre: {nombre}, Edad: {edad}")