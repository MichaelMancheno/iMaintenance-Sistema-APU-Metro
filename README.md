# 🚆 iMaintenance APU: fiabilidad y mantenimiento basado en condición

Prototipo de **mantenimiento inteligente** para la unidad de producción de aire (APU) de un tren del Metro de Oporto, construido con datos reales del dataset **MetroPT** (2022). Combina ingeniería de fiabilidad (disponibilidad, MTBF, FMECA, FTA, indicadores UNE-EN 15341) con analítica y machine learning (detección de anomalías y gemelo de referencia) en un cuadro de mando interactivo hecho con Streamlit.

> **Estado:** prueba de concepto. El dataset contiene solo 3 averías de un único tren, por lo que los resultados del modelo ilustran el método y no constituyen una validación estadística (ver [Limitaciones](#limitaciones)).

<img width="958" height="503" alt="image" src="https://github.com/user-attachments/assets/32b25f57-6757-49e6-ac96-23475441ebe6" />

## Qué hace

| Módulo | Descripción |
|---|---|
| **Carga robusta de datos** | Detecta el formato real del archivo por su firma binaria (Parquet, Feather, HDF5 o CSV), aunque la extensión no coincida. Limpia, ordena y etiqueta los fallos a partir de los informes de mantenimiento. |
| **KPIs de fiabilidad** | Disponibilidad, episodios de fallo, MTBF sobre tiempo normal registrado, duración media de episodio y cobertura del registro. |
| **Indicadores UNE-EN 15341 (T1, T2)** | Disponibilidad ligada al mantenimiento y disponibilidad sobre el tiempo requerido, con supuestos explícitos y tiempo requerido configurable (todo el registro o tren en movimiento). |
| **Límites estadísticos por régimen** | Media ± k·s o mediana ± k·MAD, calculados por estado del compresor (apagado, descargado, en carga) para evitar cotas físicamente absurdas. Informa del % fuera de límites en normal (falsas alarmas) y en pre-fallo/fallo (sensibilidad). |
| **Detección temprana de anomalías** | Isolation Forest entrenado solo con datos normales. Evaluación **por eventos**: fallos detectados, antelación, ventaja sobre el aviso LPS del propio tren y falsas alarmas por día. |
| **Gemelo de referencia (digital shadow)** | Modelo que estima cuánto debería valer una variable dado el régimen de trabajo; el residuo real − esperado señala desviaciones. |
| **Mapa GPS** | Recorrido del tren en el rango elegido, coloreado por velocidad o por estado operativo, con filtro de coordenadas erróneas. |
| **Resumen del rango** | Media, desviación, percentiles y extremos de las señales principales, medias por régimen y ciclo de trabajo del compresor. |
| **Análisis de modos de fallo** | 5 porqués como hipótesis, evidencia en datos (desviación z previa al fallo), FMECA con RPN y árbol de fallos (FTA). |
| **Escenario económico** | Cálculo orientativo de ahorro frente a coste de inspecciones (coste de ciclo de vida). |

## Dataset

**MetroPT**: señales de la APU de un tren del Metro de Oporto durante 2022 (presiones, temperatura del aceite, corriente del motor, señales digitales y GPS), con tres averías documentadas por el operador:

| Modo de fallo | Inicio | Fin |
|---|---|---|
| Fuga de aire en clientes | 2022-02-28 21:53 | 2022-03-01 02:00 |
| Fuga de aire en el secador | 2022-03-23 14:54 | 2022-03-23 15:24 |
| Fuga de aceite en el compresor | 2022-05-30 12:00 | 2022-06-02 06:18 |

> El artículo publicado y el preprint de arXiv intercambian el componente de las dos primeras averías. Este proyecto sigue el artículo publicado; puedes cambiarlo en `FALLOS_REPORTADOS`.

**Los datos no se incluyen en el repositorio** por su tamaño. Descárgalos desde la fuente indicada en el artículo y colócalos en la carpeta `Data/`.

**Cita:** Veloso, B., Ribeiro, R. P., Pereira, P. M., Gama, J. (2022). The MetroPT dataset for predictive maintenance. *Scientific Data* 9:764. https://doi.org/10.1038/s41597-022-01877-3

## Instalación y uso

Requiere Python 3.10 o superior.

```bash
git clone <URL-de-tu-repositorio>
cd <nombre-del-repositorio>

python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

La app busca el primer archivo dentro de `Data/`. También puedes indicar otra ruta con la variable de entorno `IMAINT_DATA` o escribiéndola en la barra lateral:

```bash
# Linux/macOS
IMAINT_DATA=/ruta/al/archivo streamlit run app.py
# Windows (PowerShell)
$env:IMAINT_DATA="C:\ruta\al\archivo"; streamlit run app.py
```

## Estructura

```
.
├── app.py              # Aplicación Streamlit
├── requirements.txt
├── Data/               # Dataset MetroPT (no versionado)
└── docs/               # Capturas y documentación
```

## Metodología en breve

1. **Preparación:** conversión de `timestamp`, orden cronológico, eliminación de duplicados y etiquetado de fallos con los informes de mantenimiento. Cada registro se clasifica como *Normal*, *Pre_fallo* (2 h antes de un fallo) o *Fallo*.
2. **Regímenes del compresor:** apagado (corriente del motor por debajo de 0,5 A), descargado (señal COMP activa) o en carga. Es una regla propia que conviene validar con la ficha técnica del dataset.
3. **Modelo de anomalías:** resumen por minuto (media y desviación de cada señal más ciclo de trabajo del compresor), Isolation Forest entrenado con minutos normales hasta una fecha de corte, índice suavizado con mediana de 15 min, umbral por percentil y persistencia mínima de la alarma.
4. **Evaluación por eventos:** se mide antelación, comparación con el LPS del tren y falsas alarmas por día. Los fallos anteriores a la fecha de corte se marcan como *en entrenamiento* y no cuentan como validación.

## Hallazgos del análisis

- La temperatura del aceite, tomada sola, **no muestra una señal clara** durante la fuga de aceite a la escala analizada, lo que justifica un enfoque multivariable en lugar de un umbral simple.
- `Reservoirs` presenta un **cambio de nivel persistente** a finales de marzo sin avería registrada, mientras TP2, TP3 y la corriente del motor mantienen sus medias en carga. Es compatible con un cambio de sensor o de calibración (hipótesis, sin confirmar con órdenes de trabajo) y obliga a reentrenar los modelos tras intervenciones de mantenimiento.

## Limitaciones

- Solo 3 averías de un tren: no hay validación estadística.
- Sin órdenes de trabajo: la duración del episodio no es un MTTR real y la indisponibilidad por mantenimiento es una aproximación.
- Sin horarios de servicio: el tiempo requerido para T2 es una aproximación.
- Los valores de severidad, ocurrencia y detectabilidad del FMECA son estimaciones a validar con el histórico de mantenimiento.
- El gemelo de referencia está basado en datos; un gemelo digital físico requeriría modelar el circuito neumático y disponer de datos ambientales.
- Las definiciones de T1 y T2 siguen la formulación aportada por el autor; conviene contrastarlas con el texto oficial de la norma UNE-EN 15341.

## Próximos pasos

- Integrar órdenes de trabajo del CMMS para calcular un MTTR real y detectar cambios de línea base.
- Reentrenamiento automático tras eventos de mantenimiento.
- Validar con más trenes y más averías; estimación de vida útil restante (RUL).
- Despliegue con ingesta de señales (MVB/CAN) y generación de alertas.

## Tecnologías

Python · Streamlit · pandas · NumPy · Plotly · scikit-learn · PyArrow

## Autor

**Michael** · Ingeniero de Mantenimiento Industrial (ESPOCH)
[LinkedIn](https://www.linkedin.com/in/Michael-Mancheno) · [GitHub](https://github.com/MichaelMancheno)

## Licencia

Código bajo licencia MIT (ajusta según prefieras). Los datos de MetroPT se rigen por la licencia de sus autores.
