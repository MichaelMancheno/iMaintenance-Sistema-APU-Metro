# Mantenimiento Inteligente (iMaintenance) — Fiabilidad y Diagnóstico de Sistema APU Ferroviario

Prototipo interactivo desarrollado en **Python** y **Streamlit** para el análisis de fiabilidad, monitorización basada en condición (CBM) y diagnóstico de causa raíz sobre telemetría de una Unidad de Producción de Aire (**APU**) de tren (dataset **MetroPT**, muestreado a 10 s).

---

## Objetivo del Proyecto
Demostrar un flujo de trabajo completo de ingeniería de mantenimiento ferroviario orientado a reducir paradas no programadas:
1. **Evaluación de fiabilidad y disponibilidad** sobre registros operativos reales.
2. **Definición de límites estadísticos y robustos** diferenciando el estado operativo del compresor (*Cargado* vs. *Descargado*).
3. **Detección temprana de anomalías** mediante aprendizaje automático no supervisado (**Isolation Forest**) con validación cronológica estricta (sin *data leakage*).
4. **Análisis estructurado de causa raíz (RCA)** combinando **5 Porqués**, **FMECA** y **Árbol de Fallos (FTA)** respaldados por evidencia cuantitativa en sensores.

---

## Estructura del Repositorio

```text
imaintenance-apu-reliability-dashboard/
├── app.py                  # Aplicación principal en Streamlit (KPIs, ML, RCA, FMECA y FTA)
├── data/
│   └── data.csv            # Subconjunto remuestreado cada 10 s (formato Parquet/CSV)
├── requirements.txt        # Dependencias del proyecto
└── README.md               # Documentación técnica
