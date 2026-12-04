# Registro de verificación

Ejecución local: Python 3.13.5, scikit-learn 1.8.0, NumPy 2.3.5, Pandas 2.2.3, CPU.

- Pipeline sintético completo: ejecutado correctamente con 7 candidatos, 4 folds, reajuste final, serialización, gráficos y métricas.
- Pytest: 12 pruebas superadas; contratos de datos, causalidad, separación por motor, métricas, extracción ZIP, inferencia, registro y pipeline de integración.
- Dataset oficial: adquisición no ejecutada con éxito debido a restricciones de red. Las URLs fueron localizadas en los catálogos públicos, pero la descarga y evaluación FD001 no se verificaron.
- Streamlit: no instalado en el entorno de ejecución; el dashboard se comprobó a nivel sintáctico, no mediante navegación interactiva.
- GitHub Actions, Docker y Ruff: configuración proporcionada; no ejecutados en el entorno.

Los artefactos de `reports/demo/` son resultados medidos sobre datos generados por el módulo `datos.demo`. No representan resultados del benchmark NASA. Las pruebas de software tampoco certifican comportamiento industrial.
