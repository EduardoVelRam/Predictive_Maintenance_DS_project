"""Métricas de regresión y costo asimétrico de pronóstico."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluar(real, pred) -> dict[str, float]:
    error = np.asarray(pred) - np.asarray(real)
    score = np.expm1(np.where(error < 0, -error / 13, error / 10)).sum()
    return {"mae": float(mean_absolute_error(real, pred)),
            "rmse": float(np.sqrt(mean_squared_error(real, pred))),
            "r2": float(r2_score(real, pred)), "nasa_score": float(score),
            "sesgo": float(error.mean())}


def estado(rul: float, critica: int, preventiva: int) -> str:
    if rul <= critica:
        return "Crítica"
    if rul <= preventiva:
        return "Preventiva"
    return "Normal"
