# -*- coding: utf-8 -*-
import io, contextlib
import streamlit as st

with contextlib.redirect_stdout(io.StringIO()):
    import scoring_crediticio as modelo

st.set_page_config(page_title="Demo Scoring", page_icon="📊")
st.title("Demo de Scoring Crediticio")
st.warning("Demo con datos simulados. No usar para decisiones reales de crédito.")

if "ej" not in st.session_state:
    st.session_state.ej = "BUENO"

cols = st.columns(3)
for col, nombre in zip(cols, ["BUENO", "MEDIO", "MALO"]):
    if col.button(nombre.capitalize(), use_container_width=True):
        st.session_state.ej = nombre

ej = st.session_state.ej
valores = modelo.ejemplos[ej]
st.caption(f"Ejemplo cargado: {ej.capitalize()}")

datos = {}
for campo, regla in modelo.CAMPOS.items():
    etiqueta = campo.replace("_", " ")
    key = f"{ej}_{campo}"
    val = valores.get(campo)
    if regla[0] == "cat":
        opciones = list(regla[1])
        idx = opciones.index(val) if val in opciones else 0
        datos[campo] = st.selectbox(etiqueta, opciones, index=idx, key=key)
    else:
        datos[campo] = st.number_input(
            etiqueta, value=float(val) if val is not None else 0.0, key=key
        )

if st.button("Evaluar aplicante", type="primary"):
    try:
        r = modelo.evaluar_aplicante(datos)
        st.metric("Score", r["score"])
        st.write(f"Banda **{r['banda']}** · Decisión: **{r['decision']}**")
        filas = [("Puntos base", r["puntos_base"])]
        filas += [(k.replace("_", " "), v) for k, v in r["puntos_por_variable"].items()]
        st.table({"Concepto": [f[0] for f in filas], "Puntos": [f[1] for f in filas]})
    except (ValueError, TypeError) as e:
        st.error(f"Error: {e}")
