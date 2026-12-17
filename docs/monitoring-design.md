# Diseño de monitoreo de deriva (drift)

Propietario: MLOps & Monitoring. Co-revisión con Modeling.

## ¿Qué monitorear?

| Tipo | Qué detecta | Señales / métricas |
|------|-------------|---------------------|
| **Deriva de entrada (feature drift)** | Cambio en la distribución de las variables de entrada (carga, generación renovable, pronósticos eólico/solar). | Estadístico D de Kolmogorov-Smirnov o PSI con umbral fijo. |
| **Deriva de concepto (concept / target drift)** | Cambio en la relación entrada→salida (la demanda se comporta distinto para las mismas condiciones). | Desviación de error (MAE/RMSE) de referencia vs. ventana reciente; drift del residuo. |
| **Calibración** | Los intervalos predictivos ya no cubren la tasa nominal. | Tasa de cobertura empírica vs. nominal (ej. 80 %). |

## Reglas de alarma (corregidas)

1. **No usar el p-valor de KS como alarma.** Con datos cada 15 min el test siempre rechaza por tamaño de muestra. Usar el **estadístico D de KS** o **PSI con umbral fijo**.
2. **Estacionalidad:** comparar contra la misma semana/hora del año anterior, o quitar la estacionalidad antes de medir drift. Si no, todo parece deriva.
3. **Cobertura:** alarma si la cobertura sale de **[75 %, 85 %]** para intervalos del 80 % (no [80 %, 100 %]).

## Umbrales sugeridos

| Estado | Estadístico D (KS) | PSI | Cobertura (intervalo 80 %) |
|--------|--------------------|-----|------------------------------|
| Verde | D < 0.10 | PSI < 0.10 | dentro de [75 %, 85 %] |
| Amarillo | 0.10 ≤ D < 0.20 | 0.10 ≤ PSI < 0.25 | cerca de los bordes |
| Rojo | D ≥ 0.20 | PSI ≥ 0.25 | fuera de [75 %, 85 %] |

## Método propuesto

1. **Ventana de referencia:** distribución calculada sobre las últimas N semanas de entrenamiento (baseline).
2. **Ventana de análisis:** distribución móvil de los últimos 7–14 días de producción.
3. **Ajuste estacional:** alinear por misma semana/hora del año anterior o deseasonalizar antes de comparar.
4. **Frecuencia:** cada 24 h (o cada ejecución del pipeline).
5. **Acción ante Rojo:** abrir Issue, revisar calidad de datos de entrada y programar reentrenamiento del modelo.

## Dónde vivirá

Código bajo `src/monitoring/` (por crear). Resultados y alertas expuestos en el dashboard (Streamlit, fase de despliegue).

## Definición de Done del monitoreo

- Código reproducible desde cero.
- Prueba sintética de deriva que falle intencionalmente cuando se inyecta un shift.
- Revisada por pares (PR con al menos una aprobación).
- Documentada en este `docs/monitoring-design.md`.
