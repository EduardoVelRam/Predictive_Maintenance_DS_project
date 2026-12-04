"""Inferencia por lote y registro local de retroalimentación."""
import math
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from .caracteristicas import caracteristicas
from .metricas import estado
from .pipeline import predecir


def cargar_modelo(path: Path) -> dict:
    """Carga artefactos locales de confianza; joblib puede ejecutar código."""
    bundle = joblib.load(path)
    if bundle['metadata']['versiones']['sklearn'] != sklearn.__version__:
        raise ValueError('Versión de scikit-learn incompatible; reentrenamiento requerido')
    return bundle


def inferir(df: pd.DataFrame, bundle: dict, ultimo: bool = True) -> pd.DataFrame:
    c = bundle['metadata']['config']
    x = caracteristicas(df, c['ventana'])
    if ultimo:
        x = x.groupby('motor', sort=True).tail(1)
    resultado = x[['motor', 'ciclo']].copy()
    resultado['rul_predicha'] = predecir(bundle['modelo'], x[bundle['columnas']])
    resultado['estado'] = [estado(p, c['alerta_critica'], c['alerta_preventiva'])
                           for p in resultado.rul_predicha]
    return resultado.reset_index(drop=True)


def registrar(path: Path, tabla: pd.DataFrame, metadata: dict) -> int:
    """Persiste eventos sin modificar el modelo desplegado."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS eventos (
            id INTEGER PRIMARY KEY, fecha TEXT DEFAULT CURRENT_TIMESTAMP,
            motor INTEGER, ciclo INTEGER, rul_predicha REAL, estado TEXT,
            modelo TEXT, origen TEXT, rul_real REAL CHECK(rul_real >= 0))''')
        valores = [(int(r.motor), int(r.ciclo), float(r.rul_predicha), r.estado,
                    metadata['modelo'], metadata['origen']) for r in tabla.itertuples()]
        conn.executemany('INSERT INTO eventos(motor,ciclo,rul_predicha,estado,modelo,origen) VALUES(?,?,?,?,?,?)', valores)
    return len(valores)


def feedback(path: Path, evento: int, rul_real: float) -> None:
    """Asocia la RUL observada posteriormente al evento original."""
    if not math.isfinite(rul_real) or rul_real < 0:
        raise ValueError('RUL real debe ser finita y no negativa')
    with sqlite3.connect(path) as conn:
        cursor = conn.execute('UPDATE eventos SET rul_real=? WHERE id=? AND rul_real IS NULL',
                              (rul_real, evento))
        if cursor.rowcount != 1:
            raise ValueError('Evento inexistente o ya etiquetado')


def historial(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    with sqlite3.connect(path) as conn:
        return pd.read_sql_query('SELECT * FROM eventos ORDER BY id DESC', conn)
