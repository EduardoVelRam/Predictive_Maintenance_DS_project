# Contrato de datos

## FD001

NASA C-MAPSS, degradación simulada de turbofanes. FD001 contiene una condición operativa y un modo de falla. El entrenamiento presenta 100 motores y 20 631 filas; la prueba, 100 motores y 13 096 filas. Los identificadores de ambos conjuntos son independientes.

| Campo | Tipo | Descripción |
|---|---|---|
| motor | entero positivo | Identificador dentro del lote; excluido como predictor |
| ciclo | entero positivo | Ciclo consecutivo desde 1 |
| cond_1 a cond_3 | real | Tres variables operativas originales |
| sensor_01 a sensor_21 | real | Canales de telemetría en el orden original |
| rul_real | entero no negativo | Etiqueta separada para último ciclo de prueba; no se admite como entrada |

Los 26 campos de entrada deben estar presentes sin extras. Las unidades de cada sensor corresponden a la definición original de C-MAPSS; no se convierten ni se asumen unidades físicas para los datos artificiales. No se admiten valores faltantes, infinitos, duplicados ni saltos temporales. Los datos son ordenados por motor y ciclo. Para pronosticar desde un historial parcial, se requiere el prefijo desde ciclo 1; no se acepta una ventana aislada sin contexto.

## Características derivadas

Para cada sensor se calculan media, desviación estándar poblacional y diferencia entre el valor actual y el valor al inicio de la ventana retrospectiva. En prefijos menores que la ventana se utiliza el primer valor observado. Se agregan 63 características a los 25 predictores originales. No se incluye la RUL ni el identificador del motor.

## Etiquetas

En entrenamiento, RUL = máximo ciclo por motor menos ciclo actual. En prueba, el archivo de etiquetas se alinea por identificadores 1–100 y solo se utiliza en evaluación final. Los datos originales se descargan de las fuentes descritas en el README. El modo sintético genera 60 trayectorias completas y 25 truncadas, con canales de ruido y tendencias artificiales; no tiene equivalencia física con FD001.
