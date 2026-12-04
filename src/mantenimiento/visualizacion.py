"""Figuras estáticas del análisis y la evaluación."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def guardar(fig, carpeta: Path, nombre: str) -> None:
    fig.tight_layout()
    fig.savefig(carpeta / nombre, dpi=150)
    plt.close(fig)


def graficas(out: Path, train: pd.DataFrame, cv: pd.DataFrame, pred: pd.DataFrame) -> None:
    carpeta = out / 'figures'
    carpeta.mkdir(exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(8, 4))
    train.groupby('motor').ciclo.max().hist(ax=ax, bins=15, color='#28677d')
    ax.set(xlabel='Ciclos hasta falla', ylabel='Motores', title='Duración de trayectorias de entrenamiento')
    guardar(fig, carpeta, 'duracion.png')
    fig, ax = plt.subplots(figsize=(8, 4))
    for _, unidad in train[train.motor.isin(train.motor.unique()[:5])].groupby('motor'):
        ax.plot(unidad.ciclo, unidad.sensor_02, label=f'Motor {unidad.motor.iloc[0]}')
    ax.set(xlabel='Ciclo', ylabel='Sensor 02', title='Ejemplos de trayectorias de sensores')
    ax.legend()
    guardar(fig, carpeta, 'trayectorias.png')
    resumen = cv.groupby('modelo').rmse.agg(['mean', 'std']).sort_values('mean')
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(resumen.index, resumen['mean'], xerr=resumen['std'], color='#28677d')
    ax.invert_yaxis()
    ax.set(xlabel='RMSE (ciclos)', title='Validación agrupada (media ± DE)')
    guardar(fig, carpeta, 'validacion.png')
    fig, ax = plt.subplots(figsize=(6, 5))
    limite = max(pred.rul_real.max(), pred.rul_predicha.max())
    ax.scatter(pred.rul_real, pred.rul_predicha, alpha=.7, color='#28677d')
    ax.plot([0, limite], [0, limite], '--', color='gray')
    ax.set(xlabel='RUL real (ciclos)', ylabel='RUL estimada (ciclos)', title='Evaluación final por motor')
    guardar(fig, carpeta, 'predicciones.png')
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(pred.rul_predicha, pred.rul_predicha - pred.rul_real, color='#28677d')
    ax.axhline(0, linestyle='--', color='gray')
    ax.set(xlabel='RUL estimada', ylabel='Error (estimada − real)', title='Análisis de residuos')
    guardar(fig, carpeta, 'residuos.png')
