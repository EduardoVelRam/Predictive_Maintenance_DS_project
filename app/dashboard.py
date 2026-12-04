"""Dashboard de diagnóstico y planificación exploratoria de mantenimiento."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from mantenimiento.datos import COLUMNAS
from mantenimiento.inferencia import cargar_modelo, inferir, registrar, feedback, historial

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title='Mantenimiento predictivo', layout='wide')
st.title('Mantenimiento predictivo de motores')
st.caption('Pronóstico de vida útil restante | C-MAPSS FD001 | Prototipo no certificado')
modo = st.sidebar.radio('Experimento', ['Demostración sintética', 'NASA FD001'], index=1)
carpeta = ROOT / 'reports' / ('demo' if modo.startswith('Demostración') else 'fd001')
if not (carpeta / 'metricas.json').exists():
    st.warning('No hay artefactos. Ejecución requerida: mantenimiento entrenar' + (' --demo' if modo.startswith('Demostración') else ''))
    st.stop()
meta = json.loads((carpeta / 'metricas.json').read_text(encoding='utf-8'))
if meta['origen'] == 'DEMO SINTÉTICA':
    st.warning('Datos artificiales de prueba de software.')
else:
    st.info('Datos de degradación simulada NASA; no corresponden a motores reales en operación.')


@st.cache_resource
def modelo(path: str, version: int):
    return cargar_modelo(Path(path))


bundle = modelo(str(carpeta / 'modelo.joblib'), (carpeta / 'modelo.joblib').stat().st_mtime_ns)
telemetria = pd.read_csv(carpeta / 'telemetria_test.csv')
resultados = pd.read_csv(carpeta / 'predicciones.csv')
cv = pd.read_csv(carpeta / 'validacion.csv')
db = ROOT / 'data' / ('feedback_demo.sqlite' if meta['origen'] == 'DEMO SINTÉTICA' else 'feedback_fd001.sqlite')
colores = {'Crítica': '#b42318', 'Preventiva': '#b7791f', 'Normal': '#23836b'}
t1, t2, t3, t4 = st.tabs(['Flota', 'Evaluación', 'Inferencia CSV', 'Retroalimentación'])
with t1:
    a, b, c, d = st.columns(4)
    a.metric('Motores', len(resultados))
    b.metric('Críticos', int((resultados.estado == 'Crítica').sum()))
    c.metric('Preventivos', int((resultados.estado == 'Preventiva').sum()))
    d.metric('RUL mediana', f'{resultados.rul_predicha.median():.1f} ciclos')
    st.plotly_chart(px.bar(resultados.sort_values('rul_predicha'), x='motor', y='rul_predicha',
                          color='estado', color_discrete_map=colores, title='RUL estimada por motor'), use_container_width=True)
    st.dataframe(resultados.sort_values('rul_predicha'), use_container_width=True, hide_index=True)
    motor = st.selectbox('Motor', sorted(telemetria.motor.unique()))
    sensor = st.selectbox('Canal de sensor', COLUMNAS[5:])
    unidad = telemetria.loc[telemetria.motor == motor]
    trayectoria = inferir(unidad, bundle, ultimo=False)
    fig = px.line(trayectoria, x='ciclo', y='rul_predicha', title='Evolución retrospectiva del pronóstico')
    fig.add_hline(y=meta['config']['alerta_critica'], line_dash='dash', line_color=colores['Crítica'])
    fig.add_hline(y=meta['config']['alerta_preventiva'], line_dash='dash', line_color=colores['Preventiva'])
    st.plotly_chart(fig, use_container_width=True)
    st.plotly_chart(px.line(unidad, x='ciclo', y=sensor, title='Historial de telemetría'), use_container_width=True)
with t2:
    st.subheader(f"Modelo seleccionado: {meta['modelo']}")
    cols = st.columns(4)
    for c, k in zip(cols, ['rmse', 'mae', 'r2', 'nasa_score']):
        c.metric(k.upper(), f"{meta['metricas_test'][k]:.2f}")
    st.dataframe(cv.groupby('modelo')[['rmse', 'mae', 'r2']].agg(['mean', 'std']), use_container_width=True)
    fig = px.scatter(resultados, x='rul_real', y='rul_predicha', color='estado', color_discrete_map=colores, hover_data=['motor'])
    lim = max(resultados.rul_real.max(), resultados.rul_predicha.max())
    fig.add_shape(type='line', x0=0, y0=0, x1=lim, y1=lim, line=dict(dash='dash'))
    st.plotly_chart(fig, use_container_width=True)
    st.plotly_chart(px.scatter(resultados, x='rul_predicha', y='error', hover_data=['motor'], title='Residuos'), use_container_width=True)
    st.caption('La selección utiliza exclusivamente la validación por motores. Las métricas finales se calculan en el último ciclo de cada motor de prueba.')
with t3:
    st.write('CSV con las 26 columnas del esquema y el historial completo de cada motor desde el ciclo 1.')
    st.download_button('Descargar ejemplo de telemetría', telemetria.head(telemetria.groupby('motor').size().iloc[0]).to_csv(index=False), 'ejemplo.csv', 'text/csv')
    archivo = st.file_uploader('Telemetría CSV', type=['csv'])
    if archivo is not None:
        try:
            tabla = inferir(pd.read_csv(archivo), bundle)
            st.dataframe(tabla, hide_index=True, use_container_width=True)
            st.download_button('Exportar pronósticos', tabla.to_csv(index=False), 'pronosticos.csv', 'text/csv')
            if st.button('Registrar pronósticos'):
                st.success(f'{registrar(db, tabla, meta)} eventos registrados.')
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            st.error(f'Entrada inválida: {exc}')
with t4:
    eventos = historial(db)
    if eventos.empty:
        st.info('Sin eventos de inferencia registrados.')
    else:
        pendientes = eventos.loc[eventos.rul_real.isna(), 'id'].tolist()
        if pendientes:
            with st.form('feedback'):
                evento = st.selectbox('Evento sin etiqueta', pendientes)
                real = st.number_input('RUL observada en el ciclo registrado', min_value=0.0)
                if st.form_submit_button('Guardar observación'):
                    feedback(db, int(evento), real)
                    st.rerun()
        etiquetados = eventos.dropna(subset=['rul_real'])
        if not etiquetados.empty:
            rmse = np.sqrt(np.mean((etiquetados.rul_predicha - etiquetados.rul_real) ** 2))
            st.metric('RMSE de eventos etiquetados', f'{rmse:.2f}')
            st.caption(f'{len(etiquetados)} observaciones; revisión manual antes de cualquier reentrenamiento.')
        st.dataframe(eventos, hide_index=True, use_container_width=True)
