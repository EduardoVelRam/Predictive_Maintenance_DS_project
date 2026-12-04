# Mantenimiento predictivo de motores turbofán

Sistema de ciencia de datos orientado a la estimación de vida útil restante (*Remaining Useful Life*, RUL) mediante telemetría multivariada. El caso de estudio utiliza el subconjunto FD001 de NASA C-MAPSS y adopta la metodología fundacional de ciencia de datos (FMDS) de IBM.

**Estado:** prototipo experimental evaluado con el benchmark NASA C-MAPSS FD001. Random Forest obtuvo un RMSE de prueba de 27.92 ciclos, frente a 49.82 ciclos del baseline de mediana (reducción del 43.97 %). Se conserva un modo sintético para comprobar el funcionamiento del pipeline. No constituye una herramienta certificada para decisiones de mantenimiento aeronáutico.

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

### Experimento NASA FD001

```bash
mantenimiento descargar
mantenimiento entrenar
python -m streamlit run app/dashboard.py
```

La adquisición intenta la fuente NASA y el espejo PHM Society. Si la descarga automática falla, se puede obtener el archivo ZIP del conjunto C-MAPSS desde un repositorio espejo e importarlo localmente:

```bash
mantenimiento descargar --zip-local /ruta/CMAPSSData.zip
mantenimiento entrenar
```

También se admite colocar directamente `train_FD001.txt`, `test_FD001.txt` y `RUL_FD001.txt` en `data/raw/`. El experimento se consulta mediante la opción **NASA FD001** del dashboard. No se sustituyen automáticamente los datos FD001 por datos artificiales si la descarga falla. La configuración se encuentra en `configs/default.yaml`; los artefactos del experimento se escriben en `reports/fd001/`.

### Demostración sin descarga de datos

```bash
mantenimiento entrenar --demo
python -m streamlit run app/dashboard.py
```

La demostración incluida permite inspeccionar el dashboard sin volver a entrenar. Los artefactos se encuentran en `reports/demo/`. El generador sintético es exclusivamente una prueba de funcionamiento, no una aproximación validada a la física de turbofanes. Sus resultados se mantienen separados de FD001.

## Conjunto de datos

NASA C-MAPSS FD001 contiene trayectorias multivariadas de degradación simulada de motores turbofán bajo una condición de operación y un modo de falla. El entrenamiento incluye trayectorias hasta el final de la vida simulada; la prueba contiene trayectorias censuradas y una etiqueta RUL de referencia por motor.

| Característica | Entrenamiento | Prueba |
|---|---:|---:|
| Motores | 100 | 100 |
| Observaciones de telemetría | 20,631 | 13,096 |
| Condiciones operativas (variables) | 3 | 3 |
| Canales de sensores | 21 | 21 |
| Etiquetas utilizadas en la evaluación final | — | 100 |

Cada observación contiene el identificador del motor, el ciclo, tres variables de condición operativa y 21 mediciones de sensores (26 columnas en total).

La ejecución reportada utilizó archivos FD001 obtenidos de un repositorio espejo de GitHub. El origen del benchmark es NASA; no se ha comprobado la igualdad criptográfica de estos archivos con una copia oficial. Los hashes SHA-256 registrados en `reports/fd001/metricas.json` identifican los archivos específicos empleados.

### Comprensión de los datos

![Distribución de la vida útil de entrenamiento](reports/fd001/figures/duracion.png)

![Trayectorias de sensores de entrenamiento](reports/fd001/figures/trayectorias.png)

Las estadísticas descriptivas de las 26 variables se conservan en `reports/fd001/estadistica_train.csv`.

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

## Resultados experimentales: NASA C-MAPSS FD001

### Configuración

Semilla 42, ventana retrospectiva de 10 ciclos, cuatro folds agrupados por motor y tres cortes de validación por motor (45 %, 65 % y 85 % de la longitud de su trayectoria). Se realizaron 28 ajustes de validación (7 candidatos × 4 folds); cada fold contiene 25 motores de validación y 75 cortes. La evaluación final utiliza una predicción por cada uno de los 100 motores de prueba.

### Comparación de modelos

| Modelo | MAE medio (ciclos) | RMSE medio (ciclos) | DE del RMSE (ciclos) | R² medio |
|---|---:|---:|---:|---:|
| **Random Forest** | 22.26 | 29.82 | 2.77 | 0.3833 |
| HistGradientBoosting (15 hojas) | 23.67 | 30.69 | 2.93 | 0.3465 |
| HistGradientBoosting (31 hojas) | 23.29 | 31.04 | 2.64 | 0.3326 |
| Ridge (α = 100) | 30.37 | 36.18 | 2.78 | 0.0941 |
| Ridge (α = 20) | 30.40 | 36.23 | 2.74 | 0.0914 |
| Ridge (α = 1) | 30.40 | 36.24 | 2.73 | 0.0909 |
| Baseline (mediana) | 41.00 | 48.69 | 0.23 | -0.6340 |

Los valores representan medias aritméticas por fold; DE es la desviación estándar muestral entre los cuatro folds, no un intervalo de confianza. Random Forest presenta el menor RMSE medio (29.82 ciclos). Su ventaja frente a HistGradientBoosting de 15 hojas es de 0.87 ciclos; dada la variabilidad entre folds, no se establece superioridad estadística.

![Comparación de modelos mediante validación agrupada](reports/fd001/figures/validacion.png)

### Evaluación sobre el conjunto de prueba independiente

| Métrica | Baseline (mediana) | Random Forest | Cambio |
|---|---:|---:|---:|
| MAE (ciclos) | 39.08 | 20.48 | −47.60 % |
| RMSE (ciclos) | 49.82 | 27.92 | −43.97 % |
| R² | −0.4373 | 0.5487 | +0.9860 puntos |
| NASA Score | 166,570.54 | 20,536.92 | −87.67 % |
| Sesgo medio (ciclos) | +27.48 | +10.14 | −17.34 ciclos |

El criterio de éxito exploratorio (reducción mínima del 15 % en RMSE respecto al baseline) se cumple. El R² de 0.5487 representa una mejora respecto a la referencia constante, aunque persiste una proporción importante de variabilidad no explicada por el modelo.

El NASA Score penaliza con mayor intensidad la sobreestimación de RUL. Su magnitud depende del número de motores; solo se compara entre modelos evaluados sobre el mismo conjunto.

![RUL estimada frente a RUL de referencia](reports/fd001/figures/predicciones.png)

### Análisis de errores

Se define el residuo como `RUL estimada − RUL de referencia`. Un residuo positivo representa una sobreestimación de la vida útil restante y puede retrasar una inspección.

| Indicador | Resultado |
|---|---:|
| Motores con RUL sobreestimada | 68 de 100 |
| Motores con RUL subestimada | 32 de 100 |
| Motores con error absoluto ≤ 20 ciclos | 59 de 100 |
| Mediana del error absoluto (ciclos) | 16.01 |
| Percentil 90 del error absoluto (ciclos) | 41.45 |
| Máxima sobreestimación (ciclos) | +94.52 |
| Máxima subestimación (ciclos) | −51.10 |

El modelo mantiene un sesgo positivo de 10.14 ciclos a pesar de la mejora respecto al baseline. El mayor error corresponde al motor 15: RUL de referencia de 83 ciclos frente a una estimación de 177.52 ciclos. La reducción del error agregado no garantiza pronósticos conservadores para cada motor.

![Residuos respecto a la RUL estimada](reports/fd001/figures/residuos.png)

### Evaluación de prioridades de mantenimiento

Se aplican las reglas del dashboard tanto a las etiquetas de referencia como a las predicciones: crítica (RUL ≤ 20), preventiva (20 < RUL ≤ 50) y normal (RUL > 50), en ciclos.

| Estado de referencia / Estado estimado | Crítica | Preventiva | Normal | Total |
|---|---:|---:|---:|---:|
| Crítica | 13 | 2 | 1 | 16 |
| Preventiva | 0 | 12 | 5 | 17 |
| Normal | 0 | 1 | 66 | 67 |
| Total | 13 | 15 | 72 | 100 |

La concordancia global es del 91 % (91 de 100 motores). Sin embargo, solo 13 de los 16 motores de referencia crítica se clasificaron como críticos (sensibilidad de 81.25 %); dos recibieron prioridad preventiva y uno prioridad normal. En términos industriales, estos tres casos merecen especial atención: el error de asignación puede retrasar una inspección.

Esta evaluación es descriptiva y posterior al entrenamiento. Las prioridades se derivan de un modelo de regresión, no de un clasificador entrenado específicamente para minimizar fallos de detección. Los umbrales son ilustrativos y no han sido validados mediante análisis de riesgo ni costos operativos.

### Interpretación y conclusiones

Random Forest mejora sustancialmente los indicadores del baseline y permite establecer una primera herramienta exploratoria de priorización sobre FD001. No obstante, el sesgo positivo, los errores extremos y los casos críticos omitidos impiden interpretar el sistema como un mecanismo autónomo de decisión industrial. Se requiere evaluar estrategias de pronóstico conservador, incertidumbre predictiva y costos asimétricos antes de su uso operativo.

Los resultados corresponden exclusivamente a este benchmark simulado y esta configuración experimental. No demuestran desempeño sobre motores reales.

### Trazabilidad de resultados

| Componente | Versión registrada |
|---|---|
| Python | 3.14.4 |
| scikit-learn | 1.8.0 |
| NumPy | 2.3.5 |
| Pandas | 2.3.3 |

Las métricas finales se verificaron recalculándolas a partir de las 100 predicciones exportadas. Las versiones, hashes, configuración, asignación de folds, estadísticas y predicciones se conservan en `reports/fd001/`. La versión de Pandas registrada en esta ejecución (2.3.3) difiere de la fijada en el `pyproject.toml` original (2.2.3); para reproducir exactamente el entorno experimental debe tenerse en cuenta esta diferencia.

El modo sintético permanece disponible como prueba de software; sus métricas no se mezclan ni se comparan directamente con las de FD001.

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
├── reports/
│   ├── demo/            # Artefactos de ejecución sintética
│   └── fd001/           # Resultados y figuras del benchmark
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

- La procedencia inmediata de los datos es un espejo de GitHub; no se ha comprobado su equivalencia criptográfica con los archivos oficiales de NASA.
- Se observa sobreestimación de RUL y omisión de tres estados críticos. La selección por RMSE no optimiza explícitamente el costo de esos errores.
- FD001 representa una condición de operación y un modo de falla simulado; la generalización a FD002–FD004 o equipos reales no está demostrada.
- El corte de validación basado en fracciones de vida completa solo se usa en evaluación offline; no está disponible durante inferencia.
- No se incluyen intervalos de incertidumbre, análisis de costo validado ni pruebas de cambio de distribución.
- El feedback local no activa reentrenamiento automático y requiere revisión humana. El dashboard no cuenta con autenticación ni gestión multiusuario.
- El dashboard se ha iniciado localmente; no se dispone de evidencia de pruebas de interfaz exhaustivas ni de ejecuciones de Docker o GitHub Actions.

## Referencias

1. Saxena, A., & Goebel, K. (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Prognostics Data Repository. [NASA Open Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).
2. Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *International Conference on Prognostics and Health Management*.
3. Rollins, J. B. (2015). *Foundational Methodology for Data Science*. IBM Analytics. [Documento](https://tdwi.org/~/media/64511a895d86457e964174edc5c4c7b1).
4. [PHM Society, repositorio espejo NASA](https://data.phmsociety.org/nasa/).

Licencia MIT para el código; los datos de terceros conservan sus condiciones originales.
