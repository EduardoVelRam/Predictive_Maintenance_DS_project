"""Transformaciones causales de series temporales por motor."""
import numpy as np
import pandas as pd

from .datos import COLUMNAS, validar


def caracteristicas(df: pd.DataFrame, ventana: int) -> pd.DataFrame:
    """Usa exclusivamente el historial disponible hasta el ciclo observado."""
    if ventana < 2:
        raise ValueError("La ventana debe ser >= 2")
    df = validar(df)
    sensores = COLUMNAS[5:]
    grupo = df.groupby("motor", sort=False)[sensores]
    media = grupo.rolling(ventana, min_periods=1).mean().reset_index(level=0, drop=True)
    desv = grupo.rolling(ventana, min_periods=1).std(ddof=0).reset_index(level=0, drop=True)
    delta = df[sensores] - grupo.shift(ventana - 1).fillna(grupo.transform("first"))
    return pd.concat([df, media.add_suffix("_media"), desv.add_suffix("_std"),
                      delta.add_suffix("_delta")], axis=1)


def objetivo(df: pd.DataFrame) -> pd.Series:
    """RUL no truncada, derivada de trayectorias completas de entrenamiento."""
    return df.groupby("motor").ciclo.transform("max") - df.ciclo


def cortes_validacion(df: pd.DataFrame, fracciones: list[float]) -> np.ndarray:
    """Simula censura de motores completos con puntos de corte predefinidos."""
    indices = []
    for _, motor in df.groupby("motor", sort=False):
        for f in fracciones:
            indices.append(motor.index[max(0, int(len(motor) * f) - 1)])
    return np.array(sorted(set(indices)), dtype=int)


def columnas_modelo(df: pd.DataFrame) -> list[str]:
    return [c for c in df if c != "motor"]
