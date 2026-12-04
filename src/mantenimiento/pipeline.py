"""Selección agrupada de modelos y evaluación independiente."""
import json
import logging
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from threadpoolctl import threadpool_limits

from .caracteristicas import caracteristicas, columnas_modelo, cortes_validacion, objetivo
from .datos import ARCHIVOS, cargar_fd001, demo, sha256
from .metricas import evaluar, estado
from .visualizacion import graficas

LOG = logging.getLogger(__name__)


def configuracion(path: Path) -> dict:
    c = yaml.safe_load(path.read_text())
    if not (c['ventana'] >= 2 and c['folds'] >= 2 and c['n_jobs'] >= 1
            and 0 <= c['alerta_critica'] < c['alerta_preventiva']
            and 0 < c['objetivo_mejora_rmse'] < 1 and c['fracciones_validacion']
            and all(0 < f < 1 for f in c['fracciones_validacion'])):
        raise ValueError('Configuración inválida')
    return c


def candidatos(c: dict) -> dict:
    return {
        'baseline_mediana': DummyRegressor(strategy='median'),
        **{f'ridge_{a}': make_pipeline(VarianceThreshold(), StandardScaler(), Ridge(alpha=a))
           for a in (1, 20, 100)},
        **{f'hist_gradient_{n}': HistGradientBoostingRegressor(max_iter=65, max_leaf_nodes=n,
            learning_rate=.08, l2_regularization=1, early_stopping=False,
            random_state=c['semilla']) for n in (15, 31)},
        'random_forest': RandomForestRegressor(n_estimators=30, max_depth=12,
            min_samples_leaf=5, max_features=.4, random_state=c['semilla'], n_jobs=c['n_jobs']),
    }


def predecir(modelo, x: pd.DataFrame) -> np.ndarray:
    return np.maximum(0, modelo.predict(x))


def ejecutar(c: dict, raw: Path, out: Path, modo_demo: bool = False) -> dict:
    """Selecciona por RMSE medio de validación; el test se usa solo al final."""
    out.mkdir(parents=True, exist_ok=True)
    train, test, rul = demo(c['semilla']) if modo_demo else cargar_fd001(raw)
    x = caracteristicas(train, c['ventana'])
    cols = columnas_modelo(x)
    y = objetivo(x)
    grupos = x.motor
    modelos = candidatos(c)
    filas, asignaciones = [], []
    for fold, (tr, va) in enumerate(GroupKFold(c['folds']).split(x, y, grupos), 1):
        assert set(grupos.iloc[tr]).isdisjoint(grupos.iloc[va])
        indices = cortes_validacion(x.iloc[va], c['fracciones_validacion'])
        asignaciones.extend({'fold': fold, 'motor': int(m)} for m in grupos.iloc[va].unique())
        for nombre, estimador in modelos.items():
            LOG.info('Fold %s: %s', fold, nombre)
            inicio = perf_counter()
            with threadpool_limits(limits=c['n_jobs']):
                modelo = clone(estimador).fit(x.iloc[tr][cols], y.iloc[tr])
                pred = predecir(modelo, x.loc[indices, cols])
            filas.append({'modelo': nombre, 'fold': fold, 'n_motores': int(grupos.iloc[va].nunique()),
                          'n_cortes': len(indices), **evaluar(y.loc[indices], pred),
                          'segundos': perf_counter() - inicio})
    cv = pd.DataFrame(filas)
    ranking = cv.groupby('modelo').rmse.mean().sort_values()
    ganador = str(ranking.index[0])
    LOG.info('Modelo seleccionado: %s', ganador)
    xt = caracteristicas(test, c['ventana']).groupby('motor', sort=True).tail(1)
    real = rul.reindex(xt.motor).to_numpy()
    with threadpool_limits(limits=c['n_jobs']):
        modelo = clone(modelos[ganador]).fit(x[cols], y)
        baseline = clone(modelos['baseline_mediana']).fit(x[cols], y)
        pred = predecir(modelo, xt[cols])
        base_pred = predecir(baseline, xt[cols])
    medidas, medidas_base = evaluar(real, pred), evaluar(real, base_pred)
    mejora = 1 - medidas['rmse'] / medidas_base['rmse'] if medidas_base['rmse'] else None
    meta = {'origen': 'DEMO SINTÉTICA' if modo_demo else 'NASA C-MAPSS FD001',
            'modelo': ganador, 'config': c, 'versiones': {'python': platform.python_version(),
            'sklearn': sklearn.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
            'datos': {'filas_train': len(train), 'filas_test': len(test),
                      'motores_train': int(train.motor.nunique()), 'motores_test': int(test.motor.nunique()),
                      'sha256': {} if modo_demo else {n: sha256(raw / n) for n in ARCHIVOS}},
            'metricas_test': medidas, 'baseline_test': medidas_base, 'mejora_rmse': mejora,
            'criterio_rmse_cumplido': bool(mejora is not None and mejora >= c['objetivo_mejora_rmse']),
            'rmse_cv': {str(k): float(v) for k, v in ranking.items()}}
    tabla = pd.DataFrame({'motor': xt.motor.to_numpy(), 'ciclo': xt.ciclo.to_numpy(), 'rul_real': real,
                          'rul_predicha': pred, 'rul_baseline': base_pred})
    tabla['estado'] = [estado(p, c['alerta_critica'], c['alerta_preventiva']) for p in pred]
    tabla['error'] = tabla.rul_predicha - tabla.rul_real
    cv.to_csv(out / 'validacion.csv', index=False)
    pd.DataFrame(asignaciones).to_csv(out / 'folds.csv', index=False)
    tabla.to_csv(out / 'predicciones.csv', index=False)
    train.describe().T.to_csv(out / 'estadistica_train.csv')
    test.to_csv(out / 'telemetria_test.csv', index=False)
    joblib.dump({'modelo': modelo, 'columnas': cols, 'metadata': meta}, out / 'modelo.joblib', compress=3)
    graficas(out, train, cv, tabla)
    (out / 'metricas.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    return meta
