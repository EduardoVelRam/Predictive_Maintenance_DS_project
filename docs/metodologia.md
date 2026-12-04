# Metodología FMDS

## 1. Comprensión del negocio

El problema es priorizar inspecciones de una flota de activos degradables con información de sensores. Los usuarios previstos son analistas de confiabilidad y planificadores. La salida es una estimación continua de ciclos restantes y un estado orientativo. El criterio técnico preliminar es reducir RMSE al menos 15 % respecto a la mediana de entrenamiento en la prueba independiente. Es una hipótesis de aceptación, no un umbral industrial validado. La sobreestimación merece revisión por su potencial impacto operativo.

## 2. Enfoque analítico

Regresión supervisada sobre series multivariadas transformadas en vectores causales. El enfoque permite comparar métodos clásicos interpretables y ensambles no lineales en CPU. La mediana funciona como referencia sin información de sensores. La selección se efectúa por RMSE medio de validación, no por desempeño en el test.

## 3. Requerimientos de datos

Se requieren trayectorias identificadas por motor, ciclos consecutivos y 24 variables de telemetría. Para aprender RUL se necesitan trayectorias hasta la falla; en inferencia basta el historial hasta el instante observado. El benchmark facilita etiquetas de los últimos ciclos de prueba. Véase `contrato_datos.md`.

## 4. Adquisición

La fuente primaria es NASA Open Data y la secundaria es el espejo de PHM Society. Se extraen solo archivos esperados incluso si el ZIP contiene otro ZIP. La validación comprueba dimensiones, finitud y consistencia. Los hashes permiten rastrear los archivos usados, no certificar su autenticidad. El modo sintético es independiente y explícito.

## 5. Comprensión de datos

El notebook examina distribución de duración, calidad de datos, dispersión por sensor, canales constantes, correlaciones con RUL y trayectorias de ejemplo. El análisis exploratorio se restringe a entrenamiento; se evita utilizar prueba para seleccionar variables o parámetros.

## 6. Preparación

La transformación conserva ciclo y señales originales y agrega media, desviación estándar poblacional y diferencia retrospectiva para cada sensor, con ventana configurable. Al inicio se usa el historial disponible. No existe mezcla de motores ni uso de ciclos futuros. La selección de varianza y estandarización de Ridge se ajustan dentro de cada partición. Los modelos de árboles reciben características sin escalar.

## 7. Modelado

Se comparan mediana, Ridge (tres valores de regularización), HistGradientBoosting (dos tamaños de hojas) y Random Forest (configuración fija). GroupKFold separa motores. Los modelos aprenden de todas las observaciones de los motores de entrenamiento; la validación usa tres cortes por motor. El criterio de selección y los hiperparámetros se fijan antes de evaluar prueba.

## 8. Evaluación

La RUL estimada se restringe al rango no negativo. El RMSE cuantifica errores grandes, MAE ofrece una interpretación en ciclos y R² compara varianza explicada. El NASA Score penaliza de forma asimétrica; sesgo positivo indica sobreestimación media. La prueba se realiza por último ciclo observado y se reportan errores individuales. Un resultado favorable en simulación artificial no habilita uso en producción.

## 9. Despliegue

Streamlit consume los artefactos de un experimento y comparte las funciones de características e inferencia con entrenamiento. La interfaz permite visualizar una flota de ejemplo y procesar CSV nuevos. El modelo se ejecuta localmente, sin servicios remotos. El despliegue es demostrativo y no incluye controles industriales de disponibilidad, seguridad o certificación.

## 10. Retroalimentación

SQLite registra cada predicción y admite una etiqueta observada a posteriori. El RMSE de eventos etiquetados sirve como señal descriptiva. Una degradación sostenida respecto al desempeño validado justificaría auditar datos, analizar cambios de distribución y repetir etapas 3–8 antes de publicar una nueva versión. No se mezclan registros sintéticos con NASA ni se reentrena automáticamente. La retroalimentación de campo permanece pendiente.
