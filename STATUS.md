# STATUS — GridForecast

Estado actual y hoja de ruta de CI, pruebas y monitoreo de deriva.

## 1. CI y pruebas rápidas (esta semana)

- [x] `ci.yml` ejecuta `ruff check .` en push y PR a `main`.
- [x] Paso de pruebas con datos sintéticos agregado a `ci.yml` (job `tests`).
- [x] Test del modelo baseline con datos sintéticos: `tests/test_baseline_synthetic.py`.
- [ ] Ejecutar `pytest` localmente y verificar que pasa en la rama `feat/baseline-model`.

## 2. Monitoreo de deriva (semanas 8–10 del CHARTER.md)

Propietario: MLOps & Monitoring (Eliseo). Co-revisión con Modeling (Jalil).

### ¿Qué monitorear?

| Tipo | Qué detecta | Señales / métricas |
|------|-------------|---------------------|
| **Deriva de entrada (feature drift)** | Cambio en la distribución de las variables de entrada (carga, generación renovable, pronósticos eólico/solar). | Test de Kolmogorov-Smirnov, PSI (Population Stability Index), media/varianza por ventana deslizante. |
| **Deriva de concepto (concept / target drift)** | Cambio en la relación entrada→salida (la demanda se comporta distinto para las mismas condiciones). | Desviación de error (MAE/RMSE) de referencia vs. ventana reciente; drift del residuo. |
| **Calibración** | Los intervalos predictivos ya no cubren la tasa nominal. | Tasa de cobertura empírica vs. nominal (ej. 90 %); histograma PIT / diagrama de calibración. |

### Método propuesto

1. **Ventana de referencia:** distribución calculada sobre las últimas N semanas de entrenamiento (baseline).
2. **Ventana de análisis:** distribución móvil de los últimos 7–14 días de producción.
3. **Prueba:** comparar ambas ventanas cada 24 h (o cada ejecución del pipeline) con KS / PSI.
4. **Umbrales de alerta:**
   - Verde: KS p-valor > 0.05 y PSI < 0.10.
   - Amarillo: 0.01 < p-valor ≤ 0.05 o 0.10 ≤ PSI < 0.25.
   - Rojo: p-valor ≤ 0.01 o PSI ≥ 0.25, o cobertura fuera de [80 %, 100 %] para el intervalo del 90 %.
5. **Acción ante Rojo:** abrir Issue, revisar calidad de datos de entrada y programar reentrenamiento del modelo.

### Dónde vivirá

Código bajo `src/monitoring/` (por crear). Resultados y alertas expuestos en el dashboard (Streamlit, fase de despliegue).

### Definición de Done del monitoreo

- Código reproducible desde cero.
- Prueba sintética de deriva que falle intencionalmente cuando se inyecta un shift.
- Revisada por pares (PR con al menos una aprobación).
- Documentada en este `STATUS.md`.
