"""Adquisición, validación de esquemas y generación de datos de demostración."""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNAS = ["motor", "ciclo"] + [f"cond_{i}" for i in range(1, 4)] + [
    f"sensor_{i:02d}" for i in range(1, 22)
]
ARCHIVOS = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
URLS = (
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extraer(archivo: zipfile.ZipFile, destino: Path, profundidad: int = 0) -> bool:
    """Extrae únicamente los tres miembros esperados, incluso en un ZIP anidado."""
    miembros = {Path(n).name: n for n in archivo.namelist()}
    if all(n in miembros for n in ARCHIVOS):
        destino.mkdir(parents=True, exist_ok=True)
        for nombre in ARCHIVOS:
            with archivo.open(miembros[nombre]) as origen, (destino / nombre).open("wb") as salida:
                shutil.copyfileobj(origen, salida)
        return True
    if profundidad < 2:
        for nombre in archivo.namelist():
            if nombre.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(archivo.read(nombre))) as interno:
                    if extraer(interno, destino, profundidad + 1):
                        return True
    return False


def descargar(destino: Path, zip_local: Path | None = None) -> None:
    """Obtiene FD001 desde un archivo local o las fuentes públicas documentadas."""
    import tempfile

    destino.mkdir(parents=True, exist_ok=True)
    errores = []
    fuentes = [str(zip_local)] if zip_local else URLS
    for fuente in fuentes:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                archivo = Path(tmp) / "dataset.zip"
                if zip_local:
                    shutil.copyfile(zip_local, archivo)
                else:
                    req = urllib.request.Request(fuente, headers={"User-Agent": "mantenimiento/1.0"})
                    with urllib.request.urlopen(req, timeout=60) as respuesta, archivo.open("wb") as f:
                        shutil.copyfileobj(respuesta, f)
                staging = Path(tmp) / "fd001"
                with zipfile.ZipFile(archivo) as z:
                    if not extraer(z, staging):
                        raise ValueError("No se encontraron los tres archivos FD001")
                cargar_fd001(staging)
                for nombre in ARCHIVOS:
                    shutil.copyfile(staging / nombre, destino / nombre)
                manifiesto = {"fuente": fuente, "sha256_zip": sha256(archivo),
                              "archivos": {n: sha256(destino / n) for n in ARCHIVOS}}
                (destino / "procedencia.json").write_text(json.dumps(manifiesto, indent=2))
                return
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            errores.append(f"{fuente}: {exc}")
    raise RuntimeError("No fue posible adquirir FD001. " + " | ".join(errores))


def validar(df: pd.DataFrame) -> pd.DataFrame:
    """Exige esquema completo, valores finitos y trayectorias desde ciclo 1."""
    if df.empty or set(df.columns) != set(COLUMNAS) or len(df.columns) != len(COLUMNAS):
        raise ValueError("Esquema inválido: se requieren las 26 columnas C-MAPSS")
    df = df[COLUMNAS].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Valores faltantes o no finitos")
    for col in ("motor", "ciclo"):
        if (df[col] < 1).any() or (df[col] % 1 != 0).any():
            raise ValueError(f"{col} debe ser entero positivo")
        df[col] = df[col].astype(int)
    df = df.sort_values(["motor", "ciclo"]).reset_index(drop=True)
    esperado = df.groupby("motor").cumcount() + 1
    if not df["ciclo"].eq(esperado).all():
        raise ValueError("Ciclos duplicados, faltantes o sin historial desde ciclo 1")
    return df


def leer(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNAS):
        raise ValueError(f"Número de columnas inválido en {path.name}")
    df.columns = COLUMNAS
    return validar(df)


def cargar_fd001(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    train, test = (leer(root / n) for n in ARCHIVOS[:2])
    rul = pd.read_csv(root / ARCHIVOS[2], sep=r"\s+", header=None)
    if (len(train) != 20631 or len(test) != 13096 or
            list(train.motor.unique()) != list(range(1, 101)) or
            list(test.motor.unique()) != list(range(1, 101)) or rul.shape != (100, 1)):
        raise ValueError("Dimensiones incompatibles con FD001 oficial")
    valores = rul.iloc[:, 0].to_numpy(dtype=float)
    if not np.isfinite(valores).all() or (valores < 0).any() or (valores % 1 != 0).any():
        raise ValueError("RUL oficial inválida")
    return train, test, pd.Series(valores, index=test.motor.unique(), name="rul_real")


def demo(semilla: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Genera trayectorias artificiales; no reproduce la física de C-MAPSS."""
    rng = np.random.default_rng(semilla)
    pendientes = rng.uniform(-2, 2, 21)
    pendientes[[0, 4, 9]] = 0
    bases = rng.uniform(5, 100, 21)

    def conjunto(n: int, truncar: bool):
        filas, etiquetas = [], {}
        for motor in range(1, n + 1):
            vida = int(rng.integers(100, 240))
            fin = int(rng.integers(35, vida)) if truncar else vida
            ciclos = np.arange(1, fin + 1)
            desgaste = (ciclos / vida) ** 2.5
            sensores = (bases + rng.normal(0, .12, 21) + desgaste[:, None] * pendientes
                        + rng.normal(0, .08, (fin, 21)))
            condiciones = rng.normal(0, .02, (fin, 3))
            filas.append(pd.DataFrame(np.column_stack([np.full(fin, motor), ciclos,
                                                       condiciones, sensores]), columns=COLUMNAS))
            etiquetas[motor] = vida - fin
        return validar(pd.concat(filas, ignore_index=True)), pd.Series(etiquetas, name="rul_real")

    train, _ = conjunto(60, False)
    test, rul = conjunto(25, True)
    return train, test, rul
