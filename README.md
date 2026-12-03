# Mantenimiento predictivo de motores turbofán

Sistema de ciencia de datos orientado a la estimación de vida útil restante (*Remaining Useful Life*, RUL) mediante telemetría multivariada. El caso de estudio utiliza el subconjunto FD001 de NASA C-MAPSS y adopta la metodología fundacional de ciencia de datos (FMDS) de IBM.

**Estado:** prototipo experimental. El repositorio contiene una ejecución reproducible con datos artificiales de demostración; la evaluación con FD001 queda pendiente de adquirir el conjunto original. No constituye una herramienta certificada para decisiones de mantenimiento aeronáutico.

## Objetivo industrial

Priorizar inspecciones y facilitar la programación de mantenimiento a partir de una estimación de los ciclos restantes antes de una falla. El modelo no diagnostica el componente averiado ni calcula una probabilidad de falla. Los estados de alerta son reglas operativas ilustrativas, no límites de seguridad.

## Arquitectura

```mermaid
flowchart LR
    A[Datos FD001] --> B[Validación de esquema]
    B --> C[Características causales]
    C --> D[Validación por motor]
    D --> E[Selección y ajuste final]
    E --> F[Evaluación independiente]
    E --> G[Modelo serializado]
    F --> H[Reportes]
    G --> I[Streamlit]
    H --> I
    I --> J[SQLite: eventos y etiquetas]
    J -. revisión manual .-> D
```

## Instalación

Python 3.11–3.14; recomendado 3.12 o 3.13. Ejecución en CPU. Desde la raíz del repositorio:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[app,dev]'
```

En Windows PowerShell, la activación equivalente es `.venv\Scripts\Activate.ps1`.

## Ejecución

### Demostración sin descarga de datos

```bash
mantenimiento entrenar --demo
streamlit run app/dashboard.py
```

La demostración incluida permite inspeccionar el dashboard sin volver a entrenar. Los artefactos se encuentran en `reports/demo/`. El generador sintético es exclusivamente una prueba de funcionamiento, no una aproximación validada a la física de turbofanes.

### Experimento NASA FD001

```bash
mantenimiento descargar
mantenimiento entrenar
streamlit run app/dashboard.py
```

La adquisición intenta la fuente NASA y el espejo PHM Society. Como alternativa:

```bash
mantenimiento descargar --zip-local /ruta/CMAPSSData.zip
```

También se admite la extracción manual de los tres TXT en `data/raw/`. En el dashboard se selecciona **NASA FD001**. No se sustituye automáticamente el dataset original por datos artificiales si la descarga falla. La configuración se encuentra en `configs/default.yaml`; los resultados oficiales se escriben en `reports/fd001/`.

## Metodología y diseño experimental

| FMDS | Implementación |
|---|---|
| Comprensión del negocio | Priorización de inspecciones y criterio de éxito |
| Enfoque analítico | Regresión supervisada de RUL |
| Requerimientos | Identificador, ciclo, condiciones, sensores y etiquetas |
| Adquisición | Descarga, validación y hashes SHA-256 |
| Comprensión | Notebook exploratorio y estadísticas de entrenamiento |
| Preparación | Ventanas retrospectivas y transformaciones dentro de cada fold |
| Modelado | Mediana, Ridge, Random Forest, HistGradientBoosting |
| Evaluación | GroupKFold, cortes censurados y prueba independiente |
| Despliegue | Dashboard, inferencia CSV y exportación |
| Retroalimentación | Registro SQLite, etiquetado diferido y RMSE de eventos |

La RUL de entrenamiento se define como `ciclo_final - ciclo_actual`. Se mantiene sin truncar. Las características incluyen ciclo, condiciones, sensores, medias, desviaciones y diferencias retrospectivas de 10 ciclos. No se utiliza el identificador como predictor. La partición agrupada evita compartir motores entre entrenamiento y validación; se simulan tres puntos de censura por motor de validación. Las transformaciones ajustables se entrenan solo dentro del fold correspondiente. Se selecciona el menor RMSE medio de validación; posteriormente se reajusta el ganador con todo el entrenamiento y se evalúa una vez en los últimos ciclos de los motores de prueba.

## Resultados disponibles

**Exclusivamente demostración sintética**, semilla 42, 60 motores de entrenamiento y 25 de prueba; 28 ajustes de validación (7 candidatos × 4 folds).

| Métrica de prueba | Random Forest | Mediana |
|---|---:|---:|
| MAE (ciclos) | 8.48 | 39.24 |
| RMSE (ciclos) | 11.32 | 44.17 |
| R² | 0.9204 | -0.2133 |
| NASA Score | 44.29 | 7913.50 |

Reducción de RMSE: 74.38 %. El umbral de éxito exploratorio del 15 % se supera únicamente en el escenario artificial. No es evidencia de desempeño con FD001 o equipos reales.

![Comparación de modelos en demostración sintética](reports/demo/figures/validacion.png)

![Predicciones en demostración sintética](reports/demo/figures/predicciones.png)

El NASA Score penaliza con mayor intensidad la sobreestimación de RUL. Su magnitud depende del número de motores; la comparación requiere el mismo conjunto de prueba. El detalle por fold, las predicciones, los residuos y las versiones de software se conservan en `reports/demo/`.

## Dashboard

- **Flota:** estimaciones, prioridad por estado, evolución retrospectiva y señales por motor.
- **Evaluación:** métricas, validación cruzada, dispersión y residuos.
- **Inferencia CSV:** carga de telemetría, validación estricta, predicción y exportación.
- **Retroalimentación:** registro de eventos y asociación posterior de RUL observada.

Las reglas de prioridad por defecto son crítica (≤20 ciclos), preventiva (>20 y ≤50) y normal (>50). Son configurables y no constituyen recomendaciones de seguridad. SQLite se utiliza para persistencia local; PostgreSQL sería pertinente en un despliegue concurrente con múltiples servicios.

## Estructura

```text
mantenimiento_predictivo/
├── app/dashboard.py
├── configs/default.yaml
├── data/raw/README.md
├── docs/                 # FMDS, contrato de datos y validación
├── notebooks/            # Análisis exploratorio reproducible
├── reports/demo/         # Artefactos de ejecución sintética
├── src/mantenimiento/    # Ingestión, características, modelos, evaluación e inferencia
├── tests/                # Pruebas de regresión y contratos
├── .github/workflows/ci.yml
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## Calidad y reproducción

```bash
pytest -q
ruff check src tests app
jupyter lab
```

Docker (opcional):

```bash
docker build -t mantenimiento-predictivo .
docker run --rm -p 8501:8501 mantenimiento-predictivo
```

La configuración de integración continua ejecuta pruebas y análisis estático. Los artefactos `joblib` solo deben cargarse desde fuentes locales confiables y con versiones compatibles. Las dependencias principales están fijadas; las dependencias opcionales usan intervalos compatibles. Para la trazabilidad se registran semilla, configuración, versiones, asignación de folds y métricas.

## Limitaciones y trabajo futuro

- Evaluación FD001 pendiente de ejecución con los datos originales.
- FD001 representa una condición de operación y un modo de falla simulado; la generalización a FD002–FD004 o equipos reales no está demostrada.
- El corte de validación basado en fracciones de vida completa solo se usa en evaluación offline; no está disponible durante inferencia.
- No se incluyen intervalos de incertidumbre, análisis de costo validado ni pruebas de cambio de distribución.
- El feedback local no activa reentrenamiento automático y requiere revisión humana. El dashboard no cuenta con autenticación ni gestión multiusuario.
- Docker, GitHub Actions y la interfaz Streamlit no fueron ejecutados en el entorno de construcción.

## Referencias

1. Saxena, A., & Goebel, K. (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Prognostics Data Repository. [NASA Open Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).
2. Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *International Conference on Prognostics and Health Management*.
3. Rollins, J. B. (2015). *Foundational Methodology for Data Science*. IBM Analytics. [Documento](https://tdwi.org/~/media/64511a895d86457e964174edc5c4c7b1).
4. [PHM Society, repositorio espejo NASA](https://data.phmsociety.org/nasa/).

Licencia MIT para el código; los datos de terceros conservan sus condiciones originales.
