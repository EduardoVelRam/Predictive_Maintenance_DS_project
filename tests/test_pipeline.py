"""Pruebas de contratos de datos, causalidad, evaluación e inferencia."""
from pathlib import Path
import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold
from sklearn.dummy import DummyRegressor

from mantenimiento.datos import ARCHIVOS, demo, validar, extraer
from mantenimiento.caracteristicas import caracteristicas, objetivo, columnas_modelo, cortes_validacion
from mantenimiento.metricas import evaluar, estado
from mantenimiento.inferencia import inferir, registrar, historial, feedback, cargar_modelo
from mantenimiento.pipeline import ejecutar, configuracion


@pytest.fixture(scope='module')
def datos():
    return demo(42)


def test_objetivo(datos):
    train, _, _ = datos
    y = objetivo(train)
    assert (y >= 0).all()
    assert (y.loc[train.groupby('motor').tail(1).index] == 0).all()


@pytest.mark.parametrize('defecto', ['duplicado', 'nan', 'columna', 'ciclo'])
def test_validacion(datos, defecto):
    df = datos[0].head(30).copy()
    if defecto == 'duplicado':
        df = pd.concat([df, df.head(1)])
    elif defecto == 'nan':
        df.loc[0, 'sensor_01'] = np.nan
    elif defecto == 'columna':
        df = df.drop(columns='sensor_01')
    else:
        df.loc[0, 'ciclo'] = 31
    with pytest.raises(ValueError):
        validar(df)


def test_causalidad(datos):
    train = datos[0]
    unidad = train[train.motor == 1]
    completa = caracteristicas(unidad, 10).head(40)
    parcial = caracteristicas(unidad.head(40), 10)
    pd.testing.assert_frame_equal(completa, parcial)


def test_aislamiento_entre_motores(datos):
    train = datos[0]
    conjunto = caracteristicas(train, 10)
    separado = caracteristicas(train[train.motor == 2], 10)
    pd.testing.assert_frame_equal(conjunto[conjunto.motor == 2].reset_index(drop=True), separado)


def test_grupos_y_cortes(datos):
    train = datos[0]
    for tr, va in GroupKFold(4).split(train, groups=train.motor):
        assert set(train.iloc[tr].motor).isdisjoint(train.iloc[va].motor)
        idx = cortes_validacion(train.iloc[va], [.45, .65, .85])
        assert len(idx) == 3 * train.iloc[va].motor.nunique()
        assert (objetivo(train).loc[idx] > 0).all()


def test_metricas():
    assert evaluar([10, 20], [10, 20])['rmse'] == 0
    assert evaluar([20, 40], [30, 50])['nasa_score'] > evaluar([20, 40], [10, 30])['nasa_score']
    assert estado(20, 20, 50) == 'Crítica'
    assert estado(50, 20, 50) == 'Preventiva'


def test_zip_anidado(tmp_path):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, 'w') as z:
        for nombre in ARCHIVOS:
            z.writestr('carpeta/' + nombre, 'contenido')
        z.writestr('../escape.txt', 'no extraer')
    exterior = io.BytesIO()
    with zipfile.ZipFile(exterior, 'w') as z:
        z.writestr('interno.zip', mem.getvalue())
    with zipfile.ZipFile(exterior) as z:
        assert extraer(z, tmp_path / 'datos')
    assert set(p.name for p in (tmp_path / 'datos').iterdir()) == set(ARCHIVOS)
    assert not (tmp_path / 'escape.txt').exists()


def test_inferencia_feedback(tmp_path, datos):
    train, test, _ = datos
    x = caracteristicas(train, 10)
    cols = columnas_modelo(x)
    model = DummyRegressor().fit(x[cols], objetivo(x))
    meta = {'modelo': 'dummy', 'origen': 'DEMO SINTÉTICA',
            'config': {'ventana': 10, 'alerta_critica': 20, 'alerta_preventiva': 50}}
    tabla = inferir(test, {'modelo': model, 'columnas': cols, 'metadata': meta})
    assert len(tabla) == test.motor.nunique()
    assert 'motor' not in cols
    db = tmp_path / 'events.sqlite'
    assert registrar(db, tabla, meta) == len(tabla)
    evento = int(historial(db).iloc[0].id)
    feedback(db, evento, 12)
    assert historial(db).loc[lambda x: x.id == evento, 'rul_real'].iloc[0] == 12
    with pytest.raises(ValueError):
        feedback(db, evento, 13)


def test_pipeline_integracion(tmp_path, monkeypatch):
    import mantenimiento.pipeline as pipeline
    monkeypatch.setattr(pipeline, 'candidatos', lambda c: {'baseline_mediana': DummyRegressor(strategy='median')})
    config = configuracion(Path('configs/default.yaml'))
    meta = ejecutar(config, tmp_path, tmp_path / 'out', True)
    assert meta['origen'] == 'DEMO SINTÉTICA'
    assert meta['mejora_rmse'] == 0
    bundle = cargar_modelo(tmp_path / 'out/modelo.joblib')
    telemetria = pd.read_csv(tmp_path / 'out/telemetria_test.csv')
    pred = inferir(telemetria, bundle)
    guardada = pd.read_csv(tmp_path / 'out/predicciones.csv')
    np.testing.assert_allclose(pred.rul_predicha, guardada.rul_predicha)
