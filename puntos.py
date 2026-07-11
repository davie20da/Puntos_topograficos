import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.spatial import Delaunay
from scipy.interpolate import griddata, RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import io
import sqlite3
import tempfile
import os
from datetime import datetime

try:
    from fpdf import FPDF
    FPDF_DISPONIBLE = True
except ImportError:
    FPDF_DISPONIBLE = False

# ==========================================
# CONFIGURACIÓN DE LA PÁGINA
# ==========================================
st.set_page_config(page_title="Simulador de Trazado Vial", layout="wide")

# Inicialización de estados globales
if 'df_topografia' not in st.session_state:
    st.session_state.df_topografia = None
if 'fase_actual' not in st.session_state:
    st.session_state.fase_actual = 1
if 'dist_max' not in st.session_state:
    st.session_state.dist_max = 71.5
if 'volumen_bloque' not in st.session_state:
    st.session_state.volumen_bloque = 0.0

# Variables de la Fase 6 guardadas en sesión
if 'ancho_via' not in st.session_state:
    st.session_state.ancho_via = 10.0
if 'presupuesto_vol' not in st.session_state:
    st.session_state.presupuesto_vol = 40000
if 'config_fase6_guardada' not in st.session_state:
    st.session_state.config_fase6_guardada = False

# Variables de la Fase 7
if 'num_intermedios' not in st.session_state:
    st.session_state.num_intermedios = 0
if 'eje_calculado' not in st.session_state:
    st.session_state.eje_calculado = False
if 'rasante_calculada' not in st.session_state:
    st.session_state.rasante_calculada = False
if 'pendientes_usadas' not in st.session_state:
    st.session_state.pendientes_usadas = []
if 'num_tramos_rasante' not in st.session_state:
    st.session_state.num_tramos_rasante = 0

# Variables de la Fase 8 (empaquetadas al confirmar la Fase 7)
if 'malla_mde' not in st.session_state:
    st.session_state.malla_mde = None
if 'eje_data' not in st.session_state:
    st.session_state.eje_data = None
if 'parametros_via' not in st.session_state:
    st.session_state.parametros_via = None
if 'fase_completada' not in st.session_state:
    st.session_state.fase_completada = {i: False for i in range(1, 11)}

# Variable de la Fase 9 (base de datos SQLite temporal de la sesión)
if 'db_path' not in st.session_state:
    _tmp_db = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
    _tmp_db.close()
    st.session_state.db_path = _tmp_db.name

# ==========================================
# MENÚ LATERAL (CONTROL DE FLUJO HASTA FASE 8)
# ==========================================
st.sidebar.title("Navegación del Proyecto")
st.sidebar.write("**Proyecto:** Vía nueva en terreno montañoso")
st.sidebar.write("**Etapa 1:** Construcción del Terreno")
st.sidebar.markdown("---")

# Diccionario maestro extendido hasta la Fase 8
fases_nombres = {
    1: "Fase 1 · Leer la libreta topográfica (Importación)",
    2: "Fase 2 · Clavar los palillos (Nube de puntos 3D)",
    3: "Fase 3 · Armar el esqueleto (Triangulación TIN)",
    4: "Fase 4 · Ponerle arcilla al esqueleto (Superficie MDE)",
    5: "Fase 5 · Construir la Maqueta Topográfica (Bloque Sólido 3D)",
    6: "Fase 6 · Geometría y Configuración de la Vía",
    7: "Fase 7 · Dibujar el eje vial sobre el terreno",
    8: "Fase 8 · Movimiento de Tierras (Corte y Relleno)",
    9: "Fase 9 · Archivero de Diseños (Historial SQLite)",
    10: "Fase 10 · Memoria de Cálculo Legal (PDF)"
}

fases_accesibles = [fases_nombres[i] for i in range(1, st.session_state.fase_actual + 1)]
fase_seleccionada = st.sidebar.radio("Ir a la fase:", fases_accesibles, index=len(fases_accesibles) - 1)

st.title("Simulador Computacional de Trazado Vial")
st.caption("Proyecto: Vía nueva en terreno montañoso · Etapa 1 — Construcción del Terreno")
st.markdown("---")


def avanzar_a(fase):
    if st.session_state.fase_actual < fase:
        st.session_state.fase_actual = fase
    st.rerun()


def marcar_completada(fase):
    st.session_state.fase_completada[fase] = True


# ==========================================
# FUNCIONES DE APOYO — FASE 9 (SQLite) y FASE 10 (PDF)
# ==========================================
DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS simulaciones (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    nombre          TEXT NOT NULL,
    fecha           TEXT,
    ancho           REAL,
    presupuesto     REAL,
    talud_corte     REAL,
    talud_relleno   REAL,
    longitud_lograda REAL,
    corte           REAL,
    relleno         REAL,
    pendientes      TEXT
);
"""


def _db_conn():
    """Abre conexión a la BD SQLite de la sesión actual."""
    con = sqlite3.connect(st.session_state.db_path)
    con.execute(DB_SCHEMA)
    con.commit()
    return con


def vista_fase9():
    st.header(fases_nombres[9])
    st.info("Guarda el historial de tus cálculos volumétricos para compararlos.")

    # ── Verificar que la Fase 8 tenga datos ───────────────────────────
    tiene_f8 = "f8_vc" in st.session_state and st.session_state["f8_vc"] is not None

    if tiene_f8:
        eje = st.session_state.eje_data
        par = st.session_state.parametros_via
        idx = st.session_state.get("f8_idx_lim", len(eje["dist"]) - 1)
        vc = st.session_state["f8_vc"]
        vr = st.session_state["f8_vr"]
        dist = eje["dist"]
        pk_lim = st.session_state.get("f8_pk_lim", None)
        long_real = float(dist[idx]) if pk_lim is None else pk_lim

        st.subheader("💾 Guardar iteración actual")
        nombre = st.text_input("Ingresa un nombre para guardar esta simulación:", value="Mi ruta")

        if st.button("💾 Guardar iteración actual en la Base de Datos", use_container_width=False):
            talud_c = st.session_state.get("f8_talud_c", 1.0)
            talud_r = st.session_state.get("f8_talud_r", 1.5)
            pends = str(eje.get("pendientes_usadas", []))
            con = _db_conn()
            con.execute(
                """INSERT INTO simulaciones
                   (nombre, fecha, ancho, presupuesto, talud_corte, talud_relleno,
                    longitud_lograda, corte, relleno, pendientes)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (nombre.strip(),
                 datetime.now().strftime("%Y-%m-%d %H:%M"),
                 par["ancho_via"],
                 par["presupuesto_m3"],
                 talud_c, talud_r,
                 round(long_real, 4),
                 round(float(vc[idx]), 4),
                 round(float(vr[idx]), 4),
                 pends)
            )
            con.commit()
            con.close()
            st.success(f"¡Iteración '{nombre.strip()}' guardada con éxito!")
    else:
        st.warning("Aún no hay datos de la Fase 8. Completa el cálculo de Corte y Relleno primero.")

    # ── Tabla de historial ─────────────────────────────────────────────
    st.divider()
    st.subheader("📋 Historial de simulaciones guardadas")

    con = _db_conn()
    df_hist = pd.read_sql_query(
        "SELECT id, nombre, fecha, ancho, presupuesto, longitud_lograda, corte, relleno "
        "FROM simulaciones ORDER BY id DESC",
        con
    )
    con.close()

    if df_hist.empty:
        st.info("No hay simulaciones guardadas todavía.")
    else:
        st.dataframe(df_hist, use_container_width=True)

        # ── Comparativa visual ─────────────────────────────────────────
        if len(df_hist) >= 2:
            st.subheader("📊 Comparativa de rutas")
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(
                x=df_hist["nombre"], y=df_hist["longitud_lograda"],
                name="Longitud lograda (m)", marker_color="deepskyblue",
            ))
            fig_cmp.add_trace(go.Bar(
                x=df_hist["nombre"], y=df_hist["corte"],
                name="Corte (m³)", marker_color="#c1440e",
            ))
            fig_cmp.add_trace(go.Bar(
                x=df_hist["nombre"], y=df_hist["relleno"],
                name="Relleno (m³)", marker_color="#d4a843",
            ))
            fig_cmp.update_layout(
                barmode="group",
                xaxis_title="Simulación",
                yaxis_title="Valor",
                height=340,
                margin=dict(l=0, r=0, t=20, b=0),
                legend=dict(orientation="h", y=-0.25),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0.04)",
            )
            st.plotly_chart(fig_cmp, use_container_width=True)

        # ── Eliminar registro ──────────────────────────────────────────
        with st.expander("🗑️ Eliminar una simulación"):
            ids_disponibles = df_hist["id"].tolist()
            id_del = st.selectbox("ID a eliminar", ids_disponibles)
            if st.button("Eliminar", type="secondary"):
                con2 = _db_conn()
                con2.execute("DELETE FROM simulaciones WHERE id=?", (id_del,))
                con2.commit()
                con2.close()
                st.success(f"Registro {id_del} eliminado.")
                st.rerun()

        # ── Descargar BD completa ──────────────────────────────────────
        csv_bytes = df_hist.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Descargar historial como CSV",
            data=csv_bytes,
            file_name="historial_simulaciones.csv",
            mime="text/csv",
        )

    st.divider()
    if st.session_state.fase_completada[8] and st.button("➡️ Confirmar y pasar a Fase 10", type="primary"):
        marcar_completada(9)
        avanzar_a(10)


# Tabla de sustitución para caracteres fuera de Latin-1 (fpdf2 clásico usa Helvetica/Latin-1)
_SAFE = str.maketrans({
    "\u2014": "-", "\u2013": "-", "\u2019": "'", "\u2018": "'",
    "\u201c": '"', "\u201d": '"', "\u2026": "...",
    "\u00b3": "3",
    "\u00b2": "2",
    "\u2192": "->",
    "\u00b7": ".",
    "\u2713": "OK",
    "\u2717": "X",
    "\u00e9": "e", "\u00e1": "a", "\u00ed": "i",
    "\u00f3": "o", "\u00fa": "u", "\u00f1": "n",
    "\u00c9": "E", "\u00c1": "A", "\u00cd": "I",
    "\u00d3": "O", "\u00da": "U", "\u00d1": "N",
    "\u00fc": "u", "\u00e4": "a", "\u00f6": "o",
})


def _s(texto):
    """Convierte cualquier valor a string seguro para Helvetica (Latin-1)."""
    return str(texto).translate(_SAFE)


def _generar_pdf(nombre_proyecto, datos, imagen_bytes=None):
    """Genera la Memoria de Cálculo en PDF con fpdf2 (solo Helvetica/Latin-1)."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    nombre_safe = _s(nombre_proyecto)

    def fuente(estilo="", tam=10):
        pdf.set_font("Helvetica", estilo, tam)

    # ── Encabezado ─────────────────────────────────────────────────────
    fuente("B", 18)
    pdf.set_fill_color(30, 80, 160)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 12, "MEMORIA DE CALCULO - TRAZADO VIAL", fill=True, ln=True, align="C")
    pdf.ln(2)

    fuente("B", 13)
    pdf.set_text_color(30, 80, 160)
    pdf.cell(0, 9, f"Proyecto: {nombre_safe}", ln=True)

    fuente("", 10)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 6, f"Fecha de emision: {datetime.now().strftime('%d/%m/%Y  %H:%M')}", ln=True)
    pdf.cell(0, 6, "Elaborado con: Simulador Computacional de Trazado Vial", ln=True)
    pdf.ln(4)
    pdf.set_draw_color(30, 80, 160)
    pdf.set_line_width(0.8)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(5)

    # ── Imagen del modelo 3D ───────────────────────────────────────────
    if imagen_bytes:
        try:
            tmp_img = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            tmp_img.write(imagen_bytes)
            tmp_img.close()
            fuente("B", 11)
            pdf.set_text_color(0, 0, 0)
            pdf.cell(0, 7, "Vista 3D del Modelo Topografico y Carretera", ln=True)
            pdf.image(tmp_img.name, x=15, w=180)
            os.unlink(tmp_img.name)
            pdf.ln(4)
        except Exception:
            pass

    def seccion(titulo):
        fuente("B", 12)
        pdf.set_fill_color(220, 230, 245)
        pdf.set_text_color(20, 60, 130)
        pdf.cell(0, 8, _s(titulo), fill=True, ln=True)
        pdf.set_text_color(0, 0, 0)
        fuente("", 10)
        pdf.ln(1)

    def fila(etiqueta, valor, unidad=""):
        fuente("B", 10)
        pdf.cell(85, 7, _s(etiqueta), border="B")
        fuente("", 10)
        pdf.cell(0, 7, f"{_s(valor)}  {_s(unidad)}", border="B", ln=True)

    seccion("1. Parametros de Diseno Vial")
    fila("Ancho de via (W)", datos["ancho_via"], "m")
    fila("Presupuesto de tierra", f"{datos['presupuesto']:,}", "m3")
    fila("Talud de corte (H:V)", datos["talud_c"])
    fila("Talud de relleno (H:V)", datos["talud_r"])
    pdf.ln(4)

    seccion("2. Resultados del Trazado")
    fila("Longitud total del eje proyectado", f"{datos['long_total']:.2f}", "m")
    fila("Longitud construida real (tractor)", f"{datos['long_real']:.2f}", "m")
    fila("Cota rasante inicio (Estaca 0+000)", f"{datos['z_ini']:.3f}", "m.s.n.m.")
    fila("Cota rasante llegada", f"{datos['z_fin']:.3f}", "m.s.n.m.")
    pdf.ln(4)

    seccion("3. Movimiento de Tierras")
    fila("Volumen de CORTE acumulado", f"{datos['vol_corte']:,.2f}", "m3")
    fila("Volumen de RELLENO acumulado", f"{datos['vol_relleno']:,.2f}", "m3")
    fila("Volumen TOTAL movido", f"{datos['vol_total']:,.2f}", "m3")
    pct_pres = 100 * datos['vol_total'] / datos['presupuesto'] if datos['presupuesto'] else 0
    fila("% del presupuesto utilizado", f"{pct_pres:.1f}", "%")
    pdf.ln(4)

    seccion("4. Pendientes por Tramo (cada 100 m)")
    pends = datos.get("pendientes", [])
    for i, p in enumerate(pends):
        d0 = i * 100
        d1 = min((i + 1) * 100, datos["long_total"])
        fila(f"  Tramo K0+{d0:.0f} -> K0+{d1:.0f}", f"{p:.2f}", "%")
    pdf.ln(4)

    seccion("5. Verificacion Normativa (MTOP Ecuador)")
    max_pend = max((abs(p) for p in pends), default=0)
    cumple = "CUMPLE" if max_pend <= 12.0 else "NO CUMPLE"
    fila("Pendiente maxima aplicada", f"{max_pend:.2f}", f"%  ->  {cumple} (limite 12%)")
    pdf.ln(4)

    pdf.ln(8)
    pdf.set_draw_color(0, 0, 0)
    pdf.set_line_width(0.4)
    y_firma = pdf.get_y()
    pdf.line(30, y_firma, 90, y_firma)
    pdf.line(120, y_firma, 180, y_firma)
    pdf.ln(1)
    fuente("", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(70, 5, "   Responsable del diseno", align="L")
    pdf.cell(0, 5, "   Fiscalizador / Director de obra", align="L")
    pdf.ln(10)

    fuente("I", 8)
    pdf.set_text_color(150, 150, 150)
    pdf.cell(0, 5, "Documento generado automaticamente - Simulador Computacional de Trazado Vial", align="C")

    return bytes(pdf.output())


def vista_fase10():
    st.header(fases_nombres[10])

    if not FPDF_DISPONIBLE:
        st.error(
            "❌ Falta la librería **fpdf2** para generar el PDF. "
            "Instálala con: `pip install fpdf2` y vuelve a ejecutar la app."
        )
        return

    st.info("Adjunta la captura fotográfica del modelo 3D (botón de cámara en el gráfico de Plotly de la Fase 8) y emite el PDF formal.")

    eje = st.session_state.eje_data
    par = st.session_state.parametros_via
    idx = st.session_state.get("f8_idx_lim", len(eje["dist"]) - 1)
    vc = st.session_state.get("f8_vc", np.array([0.0]))
    vr = st.session_state.get("f8_vr", np.array([0.0]))
    pk_lim = st.session_state.get("f8_pk_lim", None)
    dist = eje["dist"]
    z_ras = eje["z_rasante"]
    long_real = float(dist[idx]) if pk_lim is None else pk_lim

    talud_c = st.session_state.get("f8_talud_c", 1.0)
    talud_r = st.session_state.get("f8_talud_r", 1.5)

    col1, col2 = st.columns([2, 1])
    with col1:
        nombre_proyecto = st.text_input("Nombre del Proyecto:", value="Vía Nueva · Proyecto de Grado")
    with col2:
        st.caption("Usa el botón 📷 de la gráfica 3D (Fase 8) para exportar la imagen del modelo.")

    imagen_upload = st.file_uploader(
        "Sube la captura de pantalla de tu Maqueta (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=False,
    )

    imagen_bytes = None
    if imagen_upload is not None:
        imagen_bytes = imagen_upload.read()
        st.image(imagen_bytes, caption="Vista previa de la maqueta", use_container_width=True)

    st.divider()

    st.subheader("📋 Datos que irán en la Memoria")
    vol_corte = float(vc[idx])
    vol_relleno = float(vr[idx])
    vol_total = vol_corte + vol_relleno
    pends = eje.get("pendientes_usadas", [])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Longitud construida", f"{long_real:.2f} m")
    col2.metric("Corte", f"{vol_corte:,.1f} m³")
    col3.metric("Relleno", f"{vol_relleno:,.1f} m³")
    col4.metric("Total movido", f"{vol_total:,.1f} m³")

    st.divider()
    if st.button("🖨️ Generar Memoria de Calculo PDF", type="primary", use_container_width=True):
        datos = {
            "ancho_via": par["ancho_via"],
            "presupuesto": par["presupuesto_m3"],
            "talud_c": talud_c,
            "talud_r": talud_r,
            "long_total": float(dist[-1]),
            "long_real": long_real,
            "z_ini": float(z_ras[0]),
            "z_fin": float(z_ras[idx]),
            "vol_corte": vol_corte,
            "vol_relleno": vol_relleno,
            "vol_total": vol_total,
            "pendientes": pends,
        }
        with st.spinner("Generando PDF..."):
            pdf_bytes = _generar_pdf(nombre_proyecto, datos, imagen_bytes)
        st.session_state["f10_pdf_bytes"] = pdf_bytes
        st.session_state["f10_pdf_nombre"] = nombre_proyecto
        marcar_completada(10)
        st.rerun()

    if st.session_state.get("f10_pdf_bytes") is not None:
        nombre_archivo = st.session_state["f10_pdf_nombre"].replace(" ", "_").replace("/", "-")
        st.download_button(
            label="⬇️ Descargar Memoria de Calculo PDF",
            data=st.session_state["f10_pdf_bytes"],
            file_name=f"Memoria_{nombre_archivo}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
        st.success("PDF listo. Haz clic en el botón de arriba para descargarlo a tu carpeta de Descargas.")

    if st.session_state.fase_completada[10]:
        st.balloons()
        st.success(
            "¡Simulación completa! Has recorrido las 10 fases del diseño vial: "
            "desde la libreta topográfica hasta la Memoria de Cálculo Legal. "
            "Tu proyecto está listo para presentación."
        )



# ==========================================
# FUNCIONES DE CÁLCULO PARA LA FASE 8
# (Corte, relleno, volúmenes y malla 3D de la carretera)
# ==========================================
def calcular_secciones_transversales(xe, ye, dist, z_ter, z_ras, W, XI, YI, ZI,
                                      talud_corte, talud_relleno):
    """
    Para cada estación del eje calcula, a la izquierda y a la derecha del
    borde de vía (ancho W), la altura de corte o relleno respecto al
    terreno natural, y el área de corte/relleno de la sección transversal.
    """
    xi_1d = XI[0, :]
    yi_1d = YI[:, 0]
    Z_filled = np.nan_to_num(ZI, nan=float(np.nanmin(ZI)))
    interp = RegularGridInterpolator((yi_1d, xi_1d), Z_filled,
                                      bounds_error=False, fill_value=None)

    # Vector tangente y normal (perpendicular) al eje en cada estación
    tx = np.gradient(xe)
    ty = np.gradient(ye)
    norm = np.sqrt(tx ** 2 + ty ** 2)
    norm[norm == 0] = 1e-6
    nx = -ty / norm
    ny = tx / norm

    half = W / 2.0
    x_izq = xe + nx * half
    y_izq = ye + ny * half
    x_der = xe - nx * half
    y_der = ye - ny * half

    z_ter_izq = interp(np.column_stack((y_izq, x_izq)))
    z_ter_der = interp(np.column_stack((y_der, x_der)))

    dz_izq = z_ter_izq - z_ras
    dz_der = z_ter_der - z_ras

    h_corte_izq = np.maximum(dz_izq, 0.0)
    h_relleno_izq = np.maximum(-dz_izq, 0.0)
    h_corte_der = np.maximum(dz_der, 0.0)
    h_relleno_der = np.maximum(-dz_der, 0.0)

    # Área = rectángulo (medio ancho x altura) + triángulo del talud
    area_corte = (half * h_corte_izq + 0.5 * talud_corte * h_corte_izq ** 2) + \
                 (half * h_corte_der + 0.5 * talud_corte * h_corte_der ** 2)
    area_relleno = (half * h_relleno_izq + 0.5 * talud_relleno * h_relleno_izq ** 2) + \
                   (half * h_relleno_der + 0.5 * talud_relleno * h_relleno_der ** 2)

    return {
        "nx": nx, "ny": ny,
        "x_izq": x_izq, "y_izq": y_izq, "z_ter_izq": z_ter_izq,
        "x_der": x_der, "y_der": y_der, "z_ter_der": z_ter_der,
        "h_corte": {"izq": h_corte_izq, "der": h_corte_der},
        "h_relleno": {"izq": h_relleno_izq, "der": h_relleno_der},
        "area_corte": area_corte,
        "area_relleno": area_relleno,
    }


def calcular_volumenes_acumulados(dist, area_corte, area_relleno):
    """Integra las áreas por el método del trapecio a lo largo del eje."""
    vc = np.zeros_like(dist, dtype=float)
    vr = np.zeros_like(dist, dtype=float)
    for i in range(1, len(dist)):
        d = dist[i] - dist[i - 1]
        vc[i] = vc[i - 1] + d * (area_corte[i] + area_corte[i - 1]) / 2.0
        vr[i] = vr[i - 1] + d * (area_relleno[i] + area_relleno[i - 1]) / 2.0
    return vc, vr


def pk_donde_se_agota_presupuesto(dist, vc, vr, presupuesto):
    """
    Devuelve (pk_limite, indice_limite, volumen_total_acumulado).
    Si nunca se agota el presupuesto, pk_limite es None.
    """
    vol_total = vc + vr
    idx_exceso = np.where(vol_total > presupuesto)[0]

    if len(idx_exceso) == 0:
        return None, len(dist) - 1, vol_total

    idx_lim = int(idx_exceso[0])
    if idx_lim == 0:
        return float(dist[0]), 0, vol_total

    v0, v1 = vol_total[idx_lim - 1], vol_total[idx_lim]
    d0, d1 = dist[idx_lim - 1], dist[idx_lim]
    frac = 0.0 if v1 == v0 else (presupuesto - v0) / (v1 - v0)
    pk = d0 + frac * (d1 - d0)
    return float(pk), idx_lim, vol_total


def construir_mesh_carretera(xe, ye, z_ras, dist, W, XI, YI, ZI,
                              h_corte, h_relleno, talud_corte, talud_relleno,
                              idx_limite):
    """Construye toda la geometría 3D (calzada + taludes) hasta idx_limite."""
    n = idx_limite + 1
    xe = xe[:n]
    ye = ye[:n]
    zr = z_ras[:n]

    xi_1d = XI[0, :]
    yi_1d = YI[:, 0]
    Z_filled = np.nan_to_num(ZI, nan=float(np.nanmin(ZI)))
    interp = RegularGridInterpolator((yi_1d, xi_1d), Z_filled,
                                      bounds_error=False, fill_value=None)
    zt_eje = interp(np.column_stack((ye, xe)))

    tx = np.gradient(xe)
    ty = np.gradient(ye)
    norm = np.sqrt(tx ** 2 + ty ** 2)
    norm[norm == 0] = 1e-6
    nx = -ty / norm
    ny = tx / norm
    half = W / 2.0

    x_izq = xe + nx * half
    y_izq = ye + ny * half
    x_der = xe - nx * half
    y_der = ye - ny * half

    hci = h_corte["izq"][:n]
    hcd = h_corte["der"][:n]
    hri = h_relleno["izq"][:n]
    hrd = h_relleno["der"][:n]

    # --- Talud de CORTE: base en el borde de vía, top en el terreno ---
    xc_izq_base, yc_izq_base, zc_izq_base = x_izq, y_izq, zr
    xc_izq_top = x_izq + nx * (talud_corte * hci)
    yc_izq_top = y_izq + ny * (talud_corte * hci)
    zc_izq_top = zr + hci

    xc_der_base, yc_der_base, zc_der_base = x_der, y_der, zr
    xc_der_top = x_der - nx * (talud_corte * hcd)
    yc_der_top = y_der - ny * (talud_corte * hcd)
    zc_der_top = zr + hcd

    mask_c = (hci > 0.01) | (hcd > 0.01)

    # --- Talud de RELLENO: base en el terreno, top en el borde de vía ---
    xr_izq_top, yr_izq_top, zr_izq_top = x_izq, y_izq, zr
    xr_izq_base = x_izq + nx * (talud_relleno * hri)
    yr_izq_base = y_izq + ny * (talud_relleno * hri)
    zr_izq_base = zr - hri

    xr_der_top, yr_der_top, zr_der_top = x_der, y_der, zr
    xr_der_base = x_der - nx * (talud_relleno * hrd)
    yr_der_base = y_der - ny * (talud_relleno * hrd)
    zr_der_base = zr - hrd

    mask_r = (hri > 0.01) | (hrd > 0.01)

    return {
        "n": n, "xe": xe, "ye": ye, "zr": zr, "zt_eje": zt_eje,
        "calzada": {
            "x_izq": x_izq, "y_izq": y_izq, "z_izq": zr,
            "x_der": x_der, "y_der": y_der, "z_der": zr,
        },
        "talud_corte": {
            "mask": mask_c,
            "x_izq_base": xc_izq_base, "y_izq_base": yc_izq_base, "z_izq_base": zc_izq_base,
            "x_izq_top": xc_izq_top, "y_izq_top": yc_izq_top, "z_izq_top": zc_izq_top,
            "x_der_base": xc_der_base, "y_der_base": yc_der_base, "z_der_base": zc_der_base,
            "x_der_top": xc_der_top, "y_der_top": yc_der_top, "z_der_top": zc_der_top,
        },
        "talud_relleno": {
            "mask": mask_r,
            "x_izq_base": xr_izq_base, "y_izq_base": yr_izq_base, "z_izq_base": zr_izq_base,
            "x_izq_top": xr_izq_top, "y_izq_top": yr_izq_top, "z_izq_top": zr_izq_top,
            "x_der_base": xr_der_base, "y_der_base": yr_der_base, "z_der_base": zr_der_base,
            "x_der_top": xr_der_top, "y_der_top": yr_der_top, "z_der_top": zr_der_top,
        },
    }


# ==========================================
# FASES 1 A 6 (MANTENIDAS INTACTAS)
# ==========================================
if fase_seleccionada == fases_nombres[1]:
    st.header(fases_nombres[1])
    st.write(
        "Sube el archivo crudo del levantamiento del terreno. Formato esperado por línea (sin encabezado, separado por comas):")
    st.code("PUNTO,X,Y,Z,CODIGO\n1,727613.188,9677929.526,2552.000,pt", language="text")

    col_f, col_o = st.columns([2, 1])
    with col_f:
        uploaded_file = st.file_uploader("Archivo de la libreta topográfica (.csv / .txt)", type=["csv", "txt"])
    with col_o:
        separador = st.selectbox("Separador", [",", ";", "Espacio"], index=0)

    st.checkbox("El archivo ya trae fila de encabezado", value=False)

    if st.button("Usar datos de ejemplo (terreno simulado)") or uploaded_file:
        if uploaded_file:
            sep = "," if separador == "," else (";" if separador == ";" else " ")
            df = pd.read_csv(uploaded_file, sep=sep, names=['PUNTO', 'X', 'Y', 'Z', 'CODIGO'], header=None)
        else:
            t = np.linspace(0, np.pi * 1.3, 220)
            x = 727800 + 160 * np.cos(t) + np.random.normal(0, 3, 220)
            y = 9677900 + 110 * np.sin(t) + np.random.normal(0, 3, 220)
            z = 2552 + (t * 35) + np.random.normal(0, 1.0, 220)
            df = pd.DataFrame({'PUNTO': range(1, 221), 'X': x, 'Y': y, 'Z': z, 'CODIGO': 'pt'})

        st.session_state.df_topografia = df
        avanzar_a(2)

elif fase_seleccionada == fases_nombres[2]:
    st.header(fases_nombres[2])
    st.write(
        "Cada punto del levantamiento se grafica en su posición real (X, Y, Z). Gira el modelo con el mouse para detectar errores de campo o confirmar la forma del terreno.")
    df = st.session_state.df_topografia

    color_scale = [[0.0, '#b07a3e'], [0.5, '#f7f4cf'], [1.0, '#4ca3b3']]
    fig = go.Figure(data=[go.Scatter3d(
        x=df['X'], y=df['Y'], z=df['Z'], mode='markers',
        marker=dict(size=4, color=df['Z'], colorscale=color_scale, showscale=True, colorbar=dict(title="Cota (m)"))
    )])
    fig.update_layout(
        scene=dict(aspectmode='data', xaxis_title="Este (X)", yaxis_title="Norte (Y)", zaxis_title="Cota (Z)"),
        margin=dict(l=0, r=0, b=0, t=0), height=600)
    st.plotly_chart(fig, use_container_width=True)

    if st.button("Confirmar puntos y pasar a Fase 3"):
        avanzar_a(3)

elif fase_seleccionada == fases_nombres[3]:
    st.header(fases_nombres[3])
    st.write(
        "Se conectan los puntos más cercanos formando triángulos (Delaunay). Los triángulos cuyo lado más largo supera la distancia máxima se descartan.")
    df = st.session_state.df_topografia
    dist_max = st.slider("Distancia máxima permitida entre vértices del triángulo (m)", 10.0, 200.0,
                         st.session_state.dist_max, step=0.5)
    st.session_state.dist_max = dist_max

    points_3d = df[['X', 'Y', 'Z']].values
    tri = Delaunay(points_3d[:, :2])
    simplices = tri.simplices

    p0, p1, p2 = points_3d[simplices[:, 0]], points_3d[simplices[:, 1]], points_3d[simplices[:, 2]]
    d01 = np.linalg.norm(p0[:, :2] - p1[:, :2], axis=1)
    d12 = np.linalg.norm(p1[:, :2] - p2[:, :2], axis=1)
    d20 = np.linalg.norm(p2[:, :2] - p0[:, :2], axis=1)

    valid_mask = (d01 <= dist_max) & (d12 <= dist_max) & (d20 <= dist_max)
    valid_tris = simplices[valid_mask]

    col_tot, col_val, col_des = st.columns(3)
    col_tot.metric("Triángulos totales (Delaunay)", len(simplices))
    col_val.metric("Triángulos válidos", len(valid_tris))
    col_des.metric("Descartados (huecos)", len(simplices) - len(valid_tris))

    x_lines, y_lines, z_lines = [], [], []
    for t in valid_tris:
        pts = points_3d[t]
        x_lines.extend([pts[0, 0], pts[1, 0], pts[2, 0], pts[0, 0], None])
        y_lines.extend([pts[0, 1], pts[1, 1], pts[2, 1], pts[0, 1], None])
        z_lines.extend([pts[0, 2], pts[1, 2], pts[2, 2], pts[0, 2], None])

    fig_tin = go.Figure()
    fig_tin.add_trace(go.Scatter3d(x=x_lines, y=y_lines, z=z_lines, mode='lines', line=dict(color='#2ca02c', width=1.5),
                                   name='Esqueleto válido (aristas)'))
    fig_tin.add_trace(go.Scatter3d(x=df['X'], y=df['Y'], z=df['Z'], mode='markers',
                                   marker=dict(size=2.5, color='#1f77b4', opacity=0.6), name='Puntos topográficos'))
    fig_tin.update_layout(scene=dict(aspectmode='data'), margin=dict(l=0, r=0, b=0, t=0), height=600)
    st.plotly_chart(fig_tin, use_container_width=True)

    if st.button("Confirmar esqueleto y pasar a Fase 4"):
        avanzar_a(4)

elif fase_seleccionada == fases_nombres[4]:
    st.header(fases_nombres[4])
    st.write("Se interpola una superficie continua (Modelo Digital de Elevación) sobre el esqueleto triangular válido.")
    df = st.session_state.df_topografia
    dist_max = st.session_state.dist_max

    col1, col2 = st.columns(2)
    res = col1.slider("Resolución de la malla (celdas por lado)", 40, 150, 80)
    n_curvas = col2.slider("Número de curvas de nivel", 5, 30, 12)

    xi = np.linspace(df['X'].min(), df['X'].max(), res)
    yi = np.linspace(df['Y'].min(), df['Y'].max(), res)
    X, Y = np.meshgrid(xi, yi)

    Z = griddata(df[['X', 'Y']].values, df['Z'].values, (X, Y), method='linear')

    points_2d = df[['X', 'Y']].values
    tri = Delaunay(points_2d)
    p0, p1, p2 = points_2d[tri.simplices[:, 0]], points_2d[tri.simplices[:, 1]], points_2d[tri.simplices[:, 2]]
    valid_simplex_mask = (np.linalg.norm(p0 - p1, axis=1) <= dist_max) & (
                np.linalg.norm(p1 - p2, axis=1) <= dist_max) & (np.linalg.norm(p2 - p0, axis=1) <= dist_max)

    grid_points = np.c_[X.ravel(), Y.ravel()]
    simplex_indices = tri.find_simplex(grid_points)
    invalid_grid_mask = (simplex_indices == -1) | (~valid_simplex_mask[simplex_indices])

    Z_flat = Z.ravel()
    Z_flat[invalid_grid_mask] = np.nan
    Z = Z_flat.reshape(X.shape)

    fig = go.Figure(data=[go.Surface(
        x=X, y=Y, z=Z, colorscale='Tropic',
        contours_z=dict(show=True, usecolormap=True, project_z=True, highlightcolor="white",
                        size=(np.nanmax(df['Z']) - np.nanmin(df['Z'])) / n_curvas)
    )])
    fig.update_layout(scene=dict(aspectmode='data'), margin=dict(l=0, r=0, b=0, t=0), height=650)
    st.plotly_chart(fig, use_container_width=True)

    porcentaje_hueco = (np.isnan(Z).sum() / Z.size) * 100
    st.warning(f"⚠️ El {porcentaje_hueco:.1f}% de la malla quedó como hueco.")

    if st.button("Confirmar superficie MDE y pasar a Fase 5"):
        st.session_state.X_mde, st.session_state.Y_mde, st.session_state.Z_mde = X, Y, Z
        avanzar_a(5)

elif fase_seleccionada == fases_nombres[5]:
    st.header(fases_nombres[5])
    st.write("Se extruye la superficie del terreno hacia abajo hasta una base plana en la cota mínima.")

    X, Y, Z = st.session_state.X_mde, st.session_state.Y_mde, st.session_state.Z_mde
    nrows, ncols = Z.shape
    xi, yi = X[0, :], Y[:, 0]

    col_base1, col_base2 = st.columns(2)
    with col_base1:
        manual_base = st.checkbox("Definir cota de base manualmente", value=False)
    with col_base2:
        z_min_real = float(np.nanmin(Z))
        if manual_base:
            cota_base = st.number_input("Cota de base", value=z_min_real, step=1.0)
        else:
            cota_base = z_min_real
            st.metric("Cota de base (automática = mínima)", f"{cota_base:.2f} m")

    pasto = st.checkbox("🌱 Aplicar textura tipo 'pasto' en la superficie", value=True)
    color_maqueta = 'Greens' if pasto else 'Oryel'
    color_madera = [[0, '#5c4033'], [1, '#5c4033']]

    fig = go.Figure()
    fig.add_trace(go.Surface(x=X, y=Y, z=Z, colorscale=color_maqueta, name="Superficie"))

    Z_base = np.full_like(Z, cota_base)
    fig.add_trace(go.Surface(x=X, y=Y, z=Z_base, colorscale=color_madera, showscale=False, name="Placa Base"))

    mask = ~np.isnan(Z)
    quad_valid = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]

    wall_vertices = []
    wall_triangles = []


    def add_panel(x1, y1, z1, x2, y2, z2):
        idx = len(wall_vertices)
        wall_vertices.extend([[x1, y1, z1], [x2, y2, z2], [x1, y1, cota_base], [x2, y2, cota_base]])
        wall_triangles.extend([[idx, idx + 1, idx + 2], [idx + 1, idx + 3, idx + 2]])


    for i in range(nrows):
        for j in range(ncols - 1):
            v_above = quad_valid[i, j] if i < nrows - 1 else False
            v_below = quad_valid[i - 1, j] if i > 0 else False
            if v_above != v_below:
                add_panel(X[i, j], Y[i, j], Z[i, j], X[i, j + 1], Y[i, j + 1], Z[i, j + 1])

    for i in range(nrows - 1):
        for j in range(ncols):
            v_left = quad_valid[i, j - 1] if j > 0 else False
            v_right = quad_valid[i, j] if j < ncols - 1 else False
            if v_left != v_right:
                add_panel(X[i, j], Y[i, j], Z[i, j], X[i + 1, j], Y[i + 1, j], Z[i + 1, j])

    if len(wall_vertices) > 0:
        wall_vertices = np.array(wall_vertices)
        wall_triangles = np.array(wall_triangles)
        fig.add_trace(go.Mesh3d(
            x=wall_vertices[:, 0], y=wall_vertices[:, 1], z=wall_vertices[:, 2],
            i=wall_triangles[:, 0], j=wall_triangles[:, 1], k=wall_triangles[:, 2],
            color='#5c4033', opacity=1.0, showscale=False, name="Paredes Perimetrales"
        ))

    fig.update_layout(scene=dict(aspectmode='manual', aspectratio=dict(x=1, y=1, z=0.35), xaxis_title="Este (X)",
                                 yaxis_title="Norte (Y)", zaxis_title="Cota (Z)"), margin=dict(l=0, r=0, b=0, t=0),
                      height=650)
    st.plotly_chart(fig, use_container_width=True)

    area_celda = (xi[1] - xi[0]) * (yi[1] - yi[0])
    h_quads = (Z[:-1, :-1] + Z[1:, :-1] + Z[:-1, 1:] + Z[1:, 1:]) / 4.0
    volumen_bloque = np.sum(h_quads[quad_valid] - cota_base) * area_celda
    st.session_state.volumen_bloque = volumen_bloque
    st.metric("Volumen aproximado del bloque sólido (m³)", f"{volumen_bloque:,.1f}")

    if st.button("Confirmar maqueta sólida y pasar a Fase 6"):
        avanzar_a(6)

elif fase_seleccionada == fases_nombres[6]:
    st.header(fases_nombres[6])
    st.write(
        "Configura los parámetros geométricos. El simulador registrará estos valores en el sistema para usarlos en el trazado del eje y el cálculo del prisma.")

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        ancho_via = st.number_input("Ancho de vía (W en metros):", value=st.session_state.ancho_via, step=0.5)
    with col_v2:
        presupuesto_vol = st.number_input("Presupuesto de Tierra (Volumen Máximo M³):",
                                          value=st.session_state.presupuesto_vol, step=1000)

    st.markdown("---")

    if st.button("💾 Guardar configuración para las siguientes fases"):
        st.session_state.ancho_via = ancho_via
        st.session_state.presupuesto_vol = presupuesto_vol
        st.session_state.config_fase6_guardada = True
        st.success(
            "✅ ¡Parámetros guardados con éxito! Los valores quedan listos en el sistema para las fases de diseño geométrico.")

    if st.session_state.config_fase6_guardada:
        if st.button("🎯 Avanzar a la Fase 7"):
            avanzar_a(7)

# ==========================================
# FASE 7: DIBUJAR EL EJE VIAL SOBRE EL TERRENO
# ==========================================
elif fase_seleccionada == fases_nombres[7]:
    st.header("📍 Puntos de control del eje")
    st.write(
        "Define los puntos de control del camino sobre el mapa de planta. El simulador une esos puntos con una curva suavizada, calcula la longitud, te deja asignar una pendiente distinta a cada tramo de 100 m y dibuja la rasante en 3D sobre el terreno.")

    if 'Z_mde' not in st.session_state:
        st.error("❌ No se detectan los datos de la superficie de la Fase 4. Por favor, regresa y confirma el MDE.")
    else:
        X, Y, Z = st.session_state.X_mde, st.session_state.Y_mde, st.session_state.Z_mde

        # Encontrar el punto de cota mínima para el inicio rápido
        min_idx = np.unravel_index(np.nanargmin(Z), Z.shape)
        x_min_z = float(X[min_idx])
        y_min_z = float(Y[min_idx])

        # Inicio Rápido
        st.write("⚡ Inicio rápido — coloca el eje desde la cota mínima hacia:")
        c1, c2, c3, c4 = st.columns(4)
        if c1.button("⬆️ Norte"):
            st.session_state.pt_ini_x, st.session_state.pt_ini_y = x_min_z, y_min_z
            st.session_state.pt_fin_x, st.session_state.pt_fin_y = x_min_z, y_min_z + 150
        if c2.button("⬇️ Sur"):
            st.session_state.pt_ini_x, st.session_state.pt_ini_y = x_min_z, y_min_z
            st.session_state.pt_fin_x, st.session_state.pt_fin_y = x_min_z, y_min_z - 150
        if c3.button("➡️ Este"):
            st.session_state.pt_ini_x, st.session_state.pt_ini_y = x_min_z, y_min_z
            st.session_state.pt_fin_x, st.session_state.pt_fin_y = x_min_z + 150, y_min_z
        if c4.button("⬅️ Oeste"):
            st.session_state.pt_ini_x, st.session_state.pt_ini_y = x_min_z, y_min_z
            st.session_state.pt_fin_x, st.session_state.pt_fin_y = x_min_z - 150, y_min_z

        # Valores por defecto si no existen
        if 'pt_ini_x' not in st.session_state:
            st.session_state.pt_ini_x, st.session_state.pt_ini_y = x_min_z, y_min_z
            st.session_state.pt_fin_x, st.session_state.pt_fin_y = x_min_z + 50, y_min_z + 50

        st.markdown("---")

        # Entradas de Coordenadas
        col_x, col_y = st.columns(2)
        with col_x:
            ini_x = st.number_input("X · 🟢 Inicio — Estaca 0+000", value=st.session_state.pt_ini_x, format="%.2f")
            fin_x = st.number_input("X · 🔴 Llegada — Meta", value=st.session_state.pt_fin_x, format="%.2f")
        with col_y:
            ini_y = st.number_input("Y · 🟢 Inicio — Estaca 0+000", value=st.session_state.pt_ini_y, format="%.2f")
            fin_y = st.number_input("Y · 🔴 Llegada — Meta", value=st.session_state.pt_fin_y, format="%.2f")

        # Intermedios (Simulado para mantener el UI)
        st.button("➕ Agregar punto intermedio")

        suavidad = st.slider("Suavidad del eje — σ Gaussiano", 1, 50, 15)

        if st.button("📐 Calcular eje y longitud total", use_container_width=True):
            # 1. Crear línea recta base
            num_pts = 200
            t = np.linspace(0, 1, num_pts)
            eje_x_base = ini_x + t * (fin_x - ini_x)
            eje_y_base = ini_y + t * (fin_y - ini_y)

            # 2. Aplicar suavidad
            eje_x = gaussian_filter1d(eje_x_base, sigma=suavidad)
            eje_y = gaussian_filter1d(eje_y_base, sigma=suavidad)

            # 3. Calcular distancias acumuladas
            dx = np.diff(eje_x)
            dy = np.diff(eje_y)
            distancias = np.sqrt(dx ** 2 + dy ** 2)
            abscisas = np.insert(np.cumsum(distancias), 0, 0.0)
            longitud_total = abscisas[-1]

            # 4. Interpolar Z del terreno (MDE)
            Z_filled = np.nan_to_num(Z, nan=np.nanmin(Z))

            pts_malla = np.column_stack((X.ravel(), Y.ravel()))
            z_malla = Z_filled.ravel()
            pts_eje = np.column_stack((eje_x, eje_y))
            eje_z_terreno = griddata(pts_malla, z_malla, pts_eje, method='linear')

            # Guardar en sesión
            st.session_state.eje_x = eje_x
            st.session_state.eje_y = eje_y
            st.session_state.eje_z_terreno = eje_z_terreno
            st.session_state.abscisas = abscisas
            st.session_state.longitud_total = longitud_total
            st.session_state.eje_calculado = True
            st.session_state.rasante_calculada = False  # invalida rasante anterior si el eje cambió

        # --- SECCIÓN DE PENDIENTES ---
        if st.session_state.eje_calculado:
            st.markdown("### 📈 Pendientes por tramo (cada 100 m)")
            L = st.session_state.longitud_total
            num_tramos = int(np.ceil(L / 100.0))

            cols_pendientes = st.columns(min(num_tramos, 4))
            pendientes = []

            for i in range(num_tramos):
                inicio_tramo = i * 100
                fin_tramo = min((i + 1) * 100, L)
                with cols_pendientes[i % 4]:
                    p = st.number_input(f"K0+{inicio_tramo:.0f} a K0+{fin_tramo:.0f} (%)", value=10.00, format="%.2f",
                                        key=f"pend_{i}")
                    pendientes.append(p)

            # --- CÁLCULO (solo corre en el clic; guarda todo en sesión y refresca) ---
            if st.button("🗺️ Calcular Rasante Multitramo en 3D", use_container_width=True):
                eje_z_rasante = np.zeros_like(st.session_state.eje_z_terreno)
                eje_z_rasante[0] = st.session_state.eje_z_terreno[0]

                abscisas = st.session_state.abscisas

                for i in range(1, len(abscisas)):
                    dist_delta = abscisas[i] - abscisas[i - 1]
                    tramo_idx = int(abscisas[i] // 100)
                    if tramo_idx >= len(pendientes):
                        tramo_idx = len(pendientes) - 1

                    pendiente_decimal = pendientes[tramo_idx] / 100.0
                    eje_z_rasante[i] = eje_z_rasante[i - 1] + (dist_delta * pendiente_decimal)

                st.session_state.eje_z_rasante = eje_z_rasante
                st.session_state.pendientes_usadas = pendientes
                st.session_state.num_tramos_rasante = num_tramos
                st.session_state.rasante_calculada = True
                st.rerun()

            # --- RENDER + CONFIRMACIÓN (persiste entre reruns, fuera del botón anterior) ---
            if st.session_state.rasante_calculada:
                eje_z_rasante = st.session_state.eje_z_rasante
                pendientes_g = st.session_state.pendientes_usadas
                num_tramos_g = st.session_state.num_tramos_rasante
                abscisas = st.session_state.abscisas

                # ====== RENDERIZADO 3D ======
                fig = go.Figure()

                fig.add_trace(go.Surface(x=X, y=Y, z=Z, colorscale='Greens', opacity=0.7, name="Terreno Natural",
                                         showscale=False))

                fig.add_trace(
                    go.Scatter3d(x=st.session_state.eje_x, y=st.session_state.eje_y, z=st.session_state.eje_z_terreno,
                                 mode='lines', line=dict(color='yellow', width=4, dash='dash'),
                                 name="Terreno Natural (Z)"))

                colores = ['red', 'lime', 'cyan', 'magenta']
                for i in range(num_tramos_g):
                    inicio_tramo = i * 100
                    fin_tramo = min((i + 1) * 100, L)
                    mask = (abscisas >= inicio_tramo) & (abscisas <= fin_tramo)

                    fig.add_trace(go.Scatter3d(
                        x=st.session_state.eje_x[mask],
                        y=st.session_state.eje_y[mask],
                        z=eje_z_rasante[mask],
                        mode='lines',
                        line=dict(color=colores[i % len(colores)], width=6),
                        name=f"Tramo K0+{inicio_tramo:.0f} ({pendientes_g[i]}%)"
                    ))

                fig.add_trace(go.Scatter3d(x=[st.session_state.eje_x[0]], y=[st.session_state.eje_y[0]],
                                           z=[eje_z_rasante[0]],
                                           mode='markers', marker=dict(size=8, color='magenta', symbol='diamond'),
                                           name="Estaca 0+000"))
                fig.add_trace(go.Scatter3d(x=[st.session_state.eje_x[-1]], y=[st.session_state.eje_y[-1]],
                                           z=[eje_z_rasante[-1]],
                                           mode='markers', marker=dict(size=8, color='red', symbol='x'),
                                           name="Llegada Meta"))

                fig.update_layout(
                    scene=dict(aspectmode='data', bgcolor='black'),
                    paper_bgcolor='black',
                    plot_bgcolor='black',
                    margin=dict(l=0, r=0, b=0, t=0),
                    height=500,
                    legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5,
                                font=dict(color="white"))
                )
                st.plotly_chart(fig, use_container_width=True)

                # ====== METRICAS ======
                st.markdown("---")
                m1, m2, m3 = st.columns(3)
                m1.metric("Longitud total del eje", f"{L:.1f} m")
                m2.metric("Cota rasante inicio", f"{eje_z_rasante[0]:.2f} m")
                m3.metric("Cota rasante llegada", f"{eje_z_rasante[-1]:.2f} m")

                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("➡️ Confirmar eje vial y pasar a Fase 8", type="primary"):
                    # Empaquetar todo lo que necesita la Fase 8
                    st.session_state.malla_mde = {"XI": X, "YI": Y, "ZI": Z}
                    st.session_state.parametros_via = {
                        "ancho_via": st.session_state.ancho_via,
                        "presupuesto_m3": st.session_state.presupuesto_vol,
                    }
                    st.session_state.eje_data = {
                        "x": st.session_state.eje_x,
                        "y": st.session_state.eje_y,
                        "dist": st.session_state.abscisas,
                        "z_terreno": st.session_state.eje_z_terreno,
                        "z_rasante": eje_z_rasante,
                        "longitud_total": st.session_state.longitud_total,
                        "pendientes_usadas": pendientes_g,
                    }
                    marcar_completada(7)
                    avanzar_a(8)

# ==========================================
# FASE 8 — CORTE Y RELLENO
# ==========================================
elif fase_seleccionada == fases_nombres[8]:
    st.header(fases_nombres[8])

    if st.session_state.malla_mde is None or st.session_state.eje_data is None or st.session_state.parametros_via is None:
        st.error("❌ Aún no se ha calculado el eje vial en la Fase 7. Regresa y confirma el trazado antes de continuar.")
        if st.button("⬅️ Regresar a la Fase 7"):
            avanzar_a(7)
    else:
        st.markdown(
            "El tractor avanza metro a metro por el eje vial. "
            "Donde la montaña está **más alta que la rasante** → **CORTE** (excavamos). "
            "Donde está **más baja** → **RELLENO/TERRAPLÉN** (rellenamos con tierra). "
            "El tractor se detiene cuando se agota el **Volumen Objetivo** definido en la Fase 6. "
            "Al final verás el hueco real de la carretera tallado en el modelo 3D."
        )

        XI = st.session_state.malla_mde["XI"]
        YI = st.session_state.malla_mde["YI"]
        ZI = st.session_state.malla_mde["ZI"]
        eje = st.session_state.eje_data
        par = st.session_state.parametros_via

        xe, ye = eje["x"], eje["y"]
        dist = eje["dist"]
        z_ter = eje["z_terreno"]
        z_ras = eje["z_rasante"]
        long = eje["longitud_total"]
        W = par["ancho_via"]
        presupuesto = par["presupuesto_m3"]

        # ── Parámetros de taludes ──────────────────────────────────
        st.subheader("⚙️ Parámetros de taludes")
        col1, col2 = st.columns(2)
        with col1:
            talud_c = st.slider("Talud de CORTE  H:V", 0.25, 2.0, 1.0, 0.25,
                                help="Ej: 1.0 → por cada metro de alto, el talud sale 1 m horizontalmente")
        with col2:
            talud_r = st.slider("Talud de RELLENO H:V", 0.25, 2.5, 1.5, 0.25,
                                help="Ej: 1.5 → terraplén con pendiente más tendida")

        if st.button("🚜 ¡Calcular Corte y Relleno!", type="primary", use_container_width=True):
            with st.spinner("El tractor está trabajando... calculando secciones y volúmenes..."):
                secs = calcular_secciones_transversales(
                    xe, ye, dist, z_ter, z_ras, W, XI, YI, ZI,
                    talud_corte=talud_c, talud_relleno=talud_r
                )
                vc, vr = calcular_volumenes_acumulados(dist, secs["area_corte"], secs["area_relleno"])
                pk_lim, idx_lim, vol_total = pk_donde_se_agota_presupuesto(dist, vc, vr, presupuesto)
                mesh = construir_mesh_carretera(
                    xe, ye, z_ras, dist, W, XI, YI, ZI,
                    secs["h_corte"], secs["h_relleno"],
                    talud_corte=talud_c, talud_relleno=talud_r,
                    idx_limite=idx_lim,
                )
            st.session_state["f8_secs"] = secs
            st.session_state["f8_vc"] = vc
            st.session_state["f8_vr"] = vr
            st.session_state["f8_vt"] = vol_total
            st.session_state["f8_pk_lim"] = pk_lim
            st.session_state["f8_idx_lim"] = idx_lim
            st.session_state["f8_mesh"] = mesh
            st.session_state["f8_talud_c"] = talud_c
            st.session_state["f8_talud_r"] = talud_r
            st.rerun()

        # ── Mostrar resultados si ya se calculó ─────────────────────
        if "f8_mesh" in st.session_state:
            secs = st.session_state["f8_secs"]
            vc = st.session_state["f8_vc"]
            vr = st.session_state["f8_vr"]
            vol_tot = st.session_state["f8_vt"]
            pk_lim = st.session_state["f8_pk_lim"]
            idx_lim = st.session_state["f8_idx_lim"]
            mesh = st.session_state["f8_mesh"]

            st.divider()
            st.subheader("💰 Resumen Oficial de Obra")

            long_real = float(dist[idx_lim]) if pk_lim is None else pk_lim
            vc_final = float(vc[idx_lim])
            vr_final = float(vr[idx_lim])

            col1, col2, col3 = st.columns(3)
            col1.metric("Longitud Construida Real", f"K0+{long_real:.2f} m")
            col2.metric("Volumen Corte Acumulado", f"{vc_final:,.2f} m³")
            col3.metric("Volumen Relleno Acumulado", f"{vr_final:,.2f} m³")

            if pk_lim is not None:
                st.warning(
                    f"🛑 **El tractor se detuvo en K0+{pk_lim:.2f} m** porque se agotó el presupuesto "
                    f"de **{presupuesto:,} m³**. Volumen total movido: {vol_tot[idx_lim]:,.1f} m³."
                )
            else:
                st.success(
                    f"✅ **Carretera completa construida en toda su longitud ({long:.1f} m).** "
                    f"Volumen total movido: {vol_tot[idx_lim]:,.1f} m³ "
                    f"(presupuesto disponible: {presupuesto:,} m³)."
                )

            # ── VISTA 3D ──────────────────────────────────────────
            st.divider()
            st.subheader("🏔️ Modelo 3D — Carretera tallada en el terreno")

            m = mesh
            fig = go.Figure()

            fig.add_trace(go.Surface(
                x=XI, y=YI, z=ZI,
                colorscale=[[0, "#3d2b1f"], [0.3, "#7a5c3a"], [0.6, "#a67c52"], [1.0, "#c4a882"]],
                opacity=0.55, showscale=False, hoverinfo="skip",
                contours={"z": {"show": True, "color": "rgba(255,255,255,0.18)",
                                "width": 1,
                                "size": (float(np.nanmax(ZI)) - float(np.nanmin(ZI))) / 10}},
                name="Terreno Natural",
            ))

            biz_x, biz_y, biz_z = m["calzada"]["x_izq"], m["calzada"]["y_izq"], m["calzada"]["z_izq"]
            bde_x, bde_y, bde_z = m["calzada"]["x_der"], m["calzada"]["y_der"], m["calzada"]["z_der"]
            n = m["n"]

            vx = np.concatenate([biz_x, bde_x])
            vy = np.concatenate([biz_y, bde_y])
            vz = np.concatenate([biz_z, bde_z])
            ii, jj, kk = [], [], []
            for p in range(n - 1):
                ii += [p, p + 1]
                jj += [p + 1, n + p]
                kk += [n + p, n + p + 1]
            fig.add_trace(go.Mesh3d(
                x=vx, y=vy, z=vz, i=ii, j=jj, k=kk,
                color="#222222", opacity=1.0, flatshading=False,
                showscale=False, name="Calzada",
            ))

            tc = m["talud_corte"]
            mask_c = tc["mask"]
            for suf in ["_izq", "_der"]:
                xb = tc[f"x{suf}_base"][mask_c]; yb = tc[f"y{suf}_base"][mask_c]; zb = tc[f"z{suf}_base"][mask_c]
                xt = tc[f"x{suf}_top"][mask_c]; yt = tc[f"y{suf}_top"][mask_c]; zt = tc[f"z{suf}_top"][mask_c]
                nc = len(xb)
                if nc < 2:
                    continue
                vx2 = np.concatenate([xb, xt])
                vy2 = np.concatenate([yb, yt])
                vz2 = np.concatenate([zb, zt])
                ii2, jj2, kk2 = [], [], []
                for p in range(nc - 1):
                    ii2 += [p, p + 1]
                    jj2 += [p + 1, nc + p]
                    kk2 += [nc + p, nc + p + 1]
                fig.add_trace(go.Mesh3d(
                    x=vx2, y=vy2, z=vz2, i=ii2, j=jj2, k=kk2,
                    color="#c1440e", opacity=0.85, flatshading=True,
                    showscale=False, name="Talud Corte",
                ))

            tr = m["talud_relleno"]
            mask_r = tr["mask"]
            for suf in ["_izq", "_der"]:
                xb = tr[f"x{suf}_base"][mask_r]; yb = tr[f"y{suf}_base"][mask_r]; zb = tr[f"z{suf}_base"][mask_r]
                xt = tr[f"x{suf}_top"][mask_r]; yt = tr[f"y{suf}_top"][mask_r]; zt = tr[f"z{suf}_top"][mask_r]
                nr = len(xb)
                if nr < 2:
                    continue
                vx3 = np.concatenate([xb, xt])
                vy3 = np.concatenate([yb, yt])
                vz3 = np.concatenate([zb, zt])
                ii3, jj3, kk3 = [], [], []
                for p in range(nr - 1):
                    ii3 += [p, p + 1]
                    jj3 += [p + 1, nr + p]
                    kk3 += [nr + p, nr + p + 1]
                fig.add_trace(go.Mesh3d(
                    x=vx3, y=vy3, z=vz3, i=ii3, j=jj3, k=kk3,
                    color="#d4a843", opacity=0.85, flatshading=True,
                    showscale=False, name="Talud Relleno",
                ))

            fig.add_trace(go.Scatter3d(
                x=m["xe"], y=m["ye"], z=m["zr"],
                mode="lines", line=dict(color="deepskyblue", width=5), name="Eje Construido",
            ))

            fig.add_trace(go.Scatter3d(
                x=m["xe"], y=m["ye"], z=m["zt_eje"],
                mode="lines", line=dict(color="yellow", width=3, dash="dot"), name="Eje Natural (Proyectado)",
            ))

            fig.add_trace(go.Scatter3d(
                x=biz_x, y=biz_y, z=biz_z,
                mode="lines", line=dict(color="orange", width=2, dash="dash"), name="Borde Izquierdo Vía",
            ))
            fig.add_trace(go.Scatter3d(
                x=bde_x, y=bde_y, z=bde_z,
                mode="lines", line=dict(color="orange", width=2, dash="dash"), name="Borde Derecho Vía",
            ))

            fig.add_trace(go.Scatter3d(
                x=[m["xe"][0]], y=[m["ye"][0]], z=[m["zr"][0]],
                mode="markers+text",
                marker=dict(size=10, color="magenta", symbol="diamond"),
                text=["0+000"], textposition="top center",
                textfont=dict(color="magenta", size=11),
                name="Estaca 0+000",
            ))

            fig.add_trace(go.Scatter3d(
                x=[m["xe"][-1]], y=[m["ye"][-1]], z=[m["zr"][-1]],
                mode="markers+text",
                marker=dict(size=12, color="red", symbol="x"),
                text=[f"K0+{long_real:.0f}"],
                textposition="top center",
                textfont=dict(color="red", size=11),
                name="Llegada Meta",
            ))

            fig.update_layout(
                scene=dict(
                    xaxis_title="Este (X)", yaxis_title="Norte (Y)", zaxis_title="Cota (Z)",
                    aspectmode="data", bgcolor="black",
                ),
                margin=dict(l=0, r=0, t=0, b=0),
                height=700,
                paper_bgcolor="black",
                font=dict(color="white"),
                legend=dict(orientation="h", x=0, y=-0.04, font=dict(size=10),
                            bgcolor="rgba(0,0,0,0.5)", bordercolor="gray"),
                showlegend=True,
            )
            st.plotly_chart(fig, use_container_width=True, config={
                "toImageButtonOptions": {"format": "png", "filename": "corte_relleno_3d", "scale": 3},
                "displaylogo": False,
            })

            # ── Perfil longitudinal ─────────────────────────────────
            st.divider()
            st.subheader("📊 Perfil Longitudinal — Terreno vs Rasante")

            n_lim = idx_lim + 1
            dist_plot = dist[:n_lim]

            fig_perf = go.Figure()
            fig_perf.add_trace(go.Scatter(
                x=dist_plot, y=z_ter[:n_lim], mode="lines", name="Terreno Natural",
                line=dict(color="#a67c52", width=2), fill=None,
            ))
            fig_perf.add_trace(go.Scatter(
                x=dist_plot, y=z_ras[:n_lim], mode="lines", name="Rasante (Diseño)",
                line=dict(color="deepskyblue", width=2.5), fill="tonexty", fillcolor="rgba(180,80,20,0.25)",
            ))
            fig_perf.add_trace(go.Scatter(
                x=dist_plot, y=z_ter[:n_lim], mode="lines", showlegend=False,
                line=dict(color="#a67c52", width=0),
            ))
            fig_perf.add_trace(go.Scatter(
                x=dist_plot, y=z_ras[:n_lim], mode="lines", showlegend=False,
                line=dict(color="deepskyblue", width=0), fill="tonexty", fillcolor="rgba(212,168,67,0.25)",
            ))

            if pk_lim is not None:
                fig_perf.add_vline(x=pk_lim, line_dash="dash", line_color="red",
                                   annotation_text=f"🛑 K0+{pk_lim:.1f}", annotation_position="top right")

            fig_perf.update_layout(
                xaxis_title="Distancia acumulada (m PK)", yaxis_title="Cota (m.s.n.m.)",
                legend=dict(orientation="h", y=-0.2),
                height=320, margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.05)",
            )
            st.plotly_chart(fig_perf, use_container_width=True)

            # ── Diagrama de masas ─────────────────────────────────
            st.subheader("📈 Curva de Volumen Acumulado (Diagrama de Masas)")

            fig_vol = go.Figure()
            fig_vol.add_trace(go.Scatter(
                x=dist[:n_lim], y=vc[:n_lim], mode="lines", name="Corte acumulado (m³)",
                line=dict(color="#c1440e", width=2),
            ))
            fig_vol.add_trace(go.Scatter(
                x=dist[:n_lim], y=vr[:n_lim], mode="lines", name="Relleno acumulado (m³)",
                line=dict(color="#d4a843", width=2),
            ))
            fig_vol.add_trace(go.Scatter(
                x=dist[:n_lim], y=vol_tot[:n_lim], mode="lines", name="TOTAL (m³)",
                line=dict(color="white", width=2.5, dash="dot"),
            ))
            fig_vol.add_hline(y=presupuesto, line_dash="dash", line_color="red",
                              annotation_text=f"Presupuesto: {presupuesto:,} m³",
                              annotation_position="bottom right")
            if pk_lim is not None:
                fig_vol.add_vline(x=pk_lim, line_dash="dash", line_color="red")

            fig_vol.update_layout(
                xaxis_title="PK (m)", yaxis_title="Volumen acumulado (m³)",
                legend=dict(orientation="h", y=-0.25),
                height=300, margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.05)",
            )
            st.plotly_chart(fig_vol, use_container_width=True)

            st.divider()
            if st.session_state.fase_completada[8]:
                st.success(
                    "🎉 **¡Obra completada!** El tractor terminó su trabajo. "
                    f"Se construyeron **K0+{long_real:.2f} m** de vía con "
                    f"**{vc_final:,.1f} m³ de corte** y **{vr_final:,.1f} m³ de relleno**."
                )
            if st.button("✅ Confirmar Fase 8 y pasar a Fase 9 (Archivero)", type="primary"):
                marcar_completada(8)
                avanzar_a(9)


# ==========================================
# FASE 9: ARCHIVERO DE DISEÑOS (SQLite)
# ==========================================
elif fase_seleccionada == fases_nombres[9]:
    if not st.session_state.fase_completada[8]:
        st.warning("⚠️ Primero completa la Fase 8 (Corte y Relleno).")
        if st.button("⬅️ Regresar a la Fase 8"):
            avanzar_a(8)
    else:
        vista_fase9()

# ==========================================
# FASE 10: MEMORIA DE CÁLCULO LEGAL (PDF)
# ==========================================
elif fase_seleccionada == fases_nombres[10]:
    if not st.session_state.fase_completada[9]:
        st.warning("⚠️ Primero completa la Fase 9 (Archivero de Diseños).")
        if st.button("⬅️ Regresar a la Fase 9"):
            avanzar_a(9)
    else:
        vista_fase10()
