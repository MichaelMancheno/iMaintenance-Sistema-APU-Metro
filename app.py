App
 · PY
# -*- coding: utf-8 -*-
"""
iMaintenance APU — Fiabilidad, diagnóstico y detección temprana (MetroPT, Metro do Porto)
 
Ejecutar:   streamlit run app.py
Requisitos: pip install streamlit pandas numpy plotly pyarrow scikit-learn
 
Corrección principal respecto a la versión anterior:
  * Había DOS funciones cargar_datos(). La segunda (detección por firma binaria)
    sobrescribía a la primera y se saltaba toda la limpieza: no convertía timestamp,
    no creaba 'fallo' ni 'tipo_fallo' (que el parquet no trae) y fallaba después.
    Ahora hay una sola ruta: leer (detectando el formato real) -> limpiar -> etiquetar.
"""
 
import inspect
import os
from datetime import timedelta
from pathlib import Path
 
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
 
try:
    from sklearn.ensemble import IsolationForest
 
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False
 
 
# ============================================================
# 1. CONFIGURACIÓN
# ============================================================
 
st.set_page_config(
    page_title="iMaintenance APU — Fiabilidad y Diagnóstico",
    page_icon="🚆",
    layout="wide",
)
 
# Puedes cambiarla aquí, desde la barra lateral o con la variable IMAINT_DATA.
_DIR_REPO = Path(__file__).resolve().parent
_CANDIDATA_DATA = next(
    (p for p in sorted((_DIR_REPO / "Data").glob("*")) if p.is_file()),
    _DIR_REPO / "Data" / "data.parquet",
)
RUTA_POR_DEFECTO = os.environ.get("IMAINT_DATA", str(_CANDIDATA_DATA))
 
PASO_SEGUNDOS = 10.0        # frecuencia esperada
PRE_FALLO_HORAS = 2.0       # ventana "pre-fallo" excluida del entrenamiento
FACTOR_GAP = 3.0            # hueco = más de 3 muestras sin registro
GAP_EPISODIO_H = 6.0        # filas de fallo separadas más de 6 h = episodios distintos
HUECO_GRAFICO_MIN = 15      # corta la línea de las gráficas en los huecos de datos
UMBRAL_MOTOR_OFF = 0.5      # A: por debajo, compresor apagado
 
# Informes de mantenimiento (Veloso et al., Scientific Data 2022, 9:764).
# OJO: el preprint de arXiv intercambia el componente de los fallos 1 y 2
# (Secador <-> Clientes). Aquí se sigue el artículo publicado; si prefieres
# el otro criterio, intercambia las dos etiquetas.
FALLOS_REPORTADOS = [
    ("Fuga_Aire_Clientes", "2022-02-28 21:53", "2022-03-01 02:00"),
    ("Fuga_Aire_Secador", "2022-03-23 14:54", "2022-03-23 15:24"),
    ("Fuga_Aceite_Compresor", "2022-05-30 12:00", "2022-06-02 06:18"),
]
 
COLUMNAS_CANONICAS = [
    "timestamp", "TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
    "Oil_temperature", "Flowmeter", "Motor_current", "COMP", "DV_eletric",
    "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses",
    "gpsLong", "gpsLat", "gpsSpeed", "gpsQuality",
]
 
COLUMNAS_ANALISIS = ["TP2", "TP3", "Reservoirs", "Motor_current", "Oil_temperature"]
VARS_MODELO = [
    "TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
    "Oil_temperature", "Motor_current", "Flowmeter",
]
 
 
def _ancho(func):
    """Compatibilidad entre versiones de Streamlit (use_container_width está en desuso)."""
    p = inspect.signature(func).parameters
    if "width" in p and isinstance(p["width"].default, str):
        return {}                              # versiones nuevas: ya estira por defecto
    return {"use_container_width": True}       # versiones antiguas
 
 
ANCHO_PLOT = _ancho(st.plotly_chart)
ANCHO_DF = _ancho(st.dataframe)
 
 
# ============================================================
# 2. MODOS DE FALLO: RCA + FMECA (S/O/D orientativos 1-10)
# ============================================================
 
RCA_FMECA = {
    "Fuga_Aceite_Compresor": {
        "prioridad": "Alta",
        "efecto_tren": (
            "Pérdida de estanqueidad y lubricación en la unidad compresora. "
            "Posible sobrecalentamiento y parada prolongada."
        ),
        "senales_clave": "Oil_temperature, Motor_current, Oil_level",
        "accion_taller": (
            "Revisar juntas, retenes, nivel y estado del aceite, "
            "y limpieza del intercambiador térmico."
        ),
        "cinco_porques": [
            "1. ¿Por qué aparece la alerta? Por una posible pérdida de aceite.",
            "2. ¿Por qué se pierde aceite? Por una posible degradación de juntas o retenes.",
            "3. ¿Por qué se degradan? Por desgaste y condiciones de operación.",
            "4. ¿Qué puede acelerar el desgaste? Temperatura, vibraciones y ciclos de trabajo.",
            "5. ¿Cómo anticiparlo? Monitorizando temperatura, corriente y nivel de aceite.",
        ],
        # Detección difícil: el tren no tiene señal de aviso asociada al aceite.
        "S": 9, "O": 3, "D": 8,
    },
    "Fuga_Aire_Clientes": {
        "prioridad": "Media",
        "efecto_tren": (
            "Pérdida de presión en circuitos neumáticos auxiliares y posible "
            "incremento de la exigencia de funcionamiento del compresor."
        ),
        "senales_clave": "TP3, Reservoirs, COMP, Motor_current",
        "accion_taller": (
            "Realizar prueba de estanqueidad en ramales, racores y válvulas. "
            "Comprobar los ciclos de carga del compresor."
        ),
        "cinco_porques": [
            "1. ¿Por qué aparece el fallo? Por una posible fuga de aire.",
            "2. ¿Por qué disminuye la presión? Por pérdida de aire en el circuito.",
            "3. ¿Dónde puede originarse? En juntas, racores o válvulas.",
            "4. ¿Por qué puede pasar desapercibida? El compresor puede compensar temporalmente la pérdida.",
            "5. ¿Cómo anticiparlo? Analizando presión, frecuencia de carga y consumo eléctrico.",
        ],
        "S": 6, "O": 4, "D": 4,
    },
    "Fuga_Aire_Secador": {
        "prioridad": "Baja / Puntual",
        "efecto_tren": (
            "Pérdida de presión en la etapa de secado y posible degradación "
            "de la calidad del aire comprimido."
        ),
        "senales_clave": "TP2, DV_eletric, Towers, Flowmeter",
        "accion_taller": (
            "Inspeccionar válvulas de purga, conmutación de torres "
            "y estado del material desecante."
        ),
        "cinco_porques": [
            "1. ¿Por qué aparece el fallo? Por una posible fuga en el secador.",
            "2. ¿Por qué puede perder estanqueidad? Por desgaste o suciedad.",
            "3. ¿Qué puede favorecerlo? Condensados y arrastre de aceite.",
            "4. ¿Cómo afecta al sistema? Puede reducir la eficiencia del secado.",
            "5. ¿Cómo anticiparlo? Cruzando estados de válvulas, presión y caudal.",
        ],
        "S": 4, "O": 3, "D": 6,
    },
}
 
ARBOL_FALLOS = """
digraph FTA {
  rankdir=TB; node [shape=box, style=rounded, fontsize=11, fontname="Helvetica"];
  TOP [label="Pérdida de presión de aire\\n(APU no suministra)", style="rounded,filled", fillcolor="#fecaca"];
  OR1 [label="OR", shape=ellipse];
  A [label="Compresor inoperante"];
  B [label="Fuga de aire en clientes\\n(Fuga_Aire_Clientes)"];
  C [label="Fuga de aire en secador\\n(Fuga_Aire_Secador)"];
  OR2 [label="OR", shape=ellipse];
  A1 [label="Fuga de aceite\\n(Fuga_Aceite_Compresor)"];
  A2 [label="Otras causas\\n(no presentes en el dataset)", style="rounded,dashed"];
  TOP -> OR1; OR1 -> A; OR1 -> B; OR1 -> C;
  A -> OR2; OR2 -> A1; OR2 -> A2;
}
"""
 
 
# ============================================================
# 3. CARGA, LIMPIEZA Y ETIQUETADO
# ============================================================
 
def leer_archivo(ruta: Path):
    """Detecta el formato REAL por su firma binaria (no por la extensión)."""
    with open(ruta, "rb") as f:
        firma = f.read(8)
 
    if firma[:4] == b"PAR1":
        return pd.read_parquet(ruta), "Parquet"
    if firma[:6] == b"ARROW1":
        return pd.read_feather(ruta), "Feather/Arrow"
    if firma[:8] == b"\x89HDF\r\n\x1a\n":
        return pd.read_hdf(ruta), "HDF5"
    return pd.read_csv(ruta, sep=None, engine="python", encoding_errors="replace"), "CSV"
 
 
def clasificar_estados(df):
    """Normal / Pre_fallo (ventana previa) / Fallo."""
    df = df.copy()
    df["estado_operativo"] = np.where(df["fallo"] == 1, "Fallo", "Normal")
 
    inicios = df.loc[
        df["fallo"].eq(1) & df["fallo"].shift(fill_value=0).eq(0), "timestamp"
    ]
    for t_ini in inicios:
        mask = (
            (df["timestamp"] >= t_ini - pd.Timedelta(hours=PRE_FALLO_HORAS))
            & (df["timestamp"] < t_ini)
            & (df["fallo"] == 0)
        )
        df.loc[mask, "estado_operativo"] = "Pre_fallo"
    return df
 
 
def obtener_intervalo_muestreo(df):
    dif = df["timestamp"].diff().dt.total_seconds().dropna()
    dif = dif[dif > 0]
    return float(dif.median()) if not dif.empty else PASO_SEGUNDOS
 
 
# cache_resource: devuelve el mismo objeto sin copiarlo (el DataFrame es grande).
# Regla: nunca modificar el df devuelto; siempre .copy() antes de cambiarlo.
@st.cache_resource(show_spinner="Cargando y preparando datos…")
def preparar_datos(ruta: str, mtime: float):
    df, formato = leer_archivo(Path(ruta))
 
    df.columns = [str(c).strip() for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c.lower().startswith("unnamed")])
 
    # Normalizar mayúsculas/minúsculas de los nombres
    mapa = {c.lower(): c for c in df.columns}
    df = df.rename(columns={
        mapa[c.lower()]: c
        for c in COLUMNAS_CANONICAS
        if c not in df.columns and c.lower() in mapa
    })
 
    if "timestamp" not in df.columns:
        raise KeyError(f"No existe la columna 'timestamp'. Columnas: {list(df.columns)}")
 
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = (
        df.dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )
    if df.empty:
        raise ValueError("No hay registros con timestamp válido.")
 
    for c in COLUMNAS_CANONICAS[1:]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
 
    # Etiquetas: el parquet NO trae 'fallo' ni 'tipo_fallo' -> se crean con los informes.
    if not {"fallo", "tipo_fallo"}.issubset(df.columns):
        df["fallo"] = 0
        df["tipo_fallo"] = "Normal"
        for tipo, ini, fin in FALLOS_REPORTADOS:
            m = df["timestamp"].between(pd.Timestamp(ini), pd.Timestamp(fin))
            df.loc[m, "fallo"] = 1
            df.loc[m, "tipo_fallo"] = tipo
    else:
        df["fallo"] = pd.to_numeric(df["fallo"], errors="coerce").fillna(0).astype(int)
        df["tipo_fallo"] = df["tipo_fallo"].fillna("Normal").astype(str)
 
    # Estado de la máquina según corriente del motor y señal COMP
    # (COMP=1: sin admisión de aire -> compresor descargado). Verifica con la ficha del dataset.
    comp = df["COMP"] if "COMP" in df.columns else pd.Series(0, index=df.index)
    mc = df["Motor_current"]
    df["estado_maquina"] = np.select(
        [mc.isna(), mc < UMBRAL_MOTOR_OFF, comp == 1],
        ["Sin dato", "Apagado", "Descargado"],
        default="Carga",
    )
 
    df = clasificar_estados(df)
    return df, obtener_intervalo_muestreo(df), formato
 
 
# ============================================================
# 4. FIABILIDAD
# ============================================================
 
def construir_episodios(df, paso):
    cols = ["tipo_fallo", "inicio", "fin", "filas", "duracion_h", "duracion_min", "cobertura_pct"]
    f = df[df["fallo"] == 1]
    if f.empty:
        return pd.DataFrame(columns=cols)
 
    nuevo = (
        f["tipo_fallo"].ne(f["tipo_fallo"].shift())
        | (f["timestamp"].diff() > pd.Timedelta(hours=GAP_EPISODIO_H))
    )
    ep = (
        f.groupby(nuevo.cumsum())
        .agg(
            tipo_fallo=("tipo_fallo", "first"),
            inicio=("timestamp", "min"),
            fin=("timestamp", "max"),
            filas=("timestamp", "count"),
        )
        .reset_index(drop=True)
    )
    ep["duracion_h"] = ep["filas"] * paso / 3600
    ep["duracion_min"] = ep["duracion_h"] * 60
    calendario_h = (ep["fin"] - ep["inicio"]).dt.total_seconds() / 3600 + paso / 3600
    ep["cobertura_pct"] = (100 * ep["duracion_h"] / calendario_h).clip(upper=100)
    return ep
 
 
def calcular_fiabilidad(df, paso):
    h = paso / 3600
    t_total = len(df) * h
    t_fallo = df["fallo"].sum() * h
    t_normal = t_total - t_fallo
 
    ep = construir_episodios(df, paso)
 
    # MTBF: tiempo NORMAL REGISTRADO entre episodios (no el tiempo de calendario,
    # que incluiría los huecos sin datos e inflaría el resultado).
    ts = df["timestamp"].to_numpy()
    normal = df["fallo"].to_numpy() == 0
    tbf = []
    for i in range(1, len(ep)):
        m = normal & (ts > ep.loc[i - 1, "fin"].to_datetime64()) & (ts < ep.loc[i, "inicio"].to_datetime64())
        tbf.append(float(m.sum() * h))
 
    # Cobertura del registro
    dif = df["timestamp"].diff().dt.total_seconds()
    huecos = dif[dif > paso * FACTOR_GAP]
    calendario_h = (df["timestamp"].max() - df["timestamp"].min()).total_seconds() / 3600 + h
 
    return {
        "t_total_h": float(t_total),
        "t_normal_h": float(t_normal),
        "t_fallo_h": float(t_fallo),
        "disp_pct": float(t_normal / t_total * 100) if t_total > 0 else np.nan,
        "num_fallos": len(ep),
        "dur_media_min": float(ep["duracion_min"].mean()) if len(ep) else np.nan,
        "mtbf_obs_h": float(np.mean(tbf)) if tbf else np.nan,
        "cobertura_pct": float(min(100, t_total / calendario_h * 100)),
        "n_huecos": int(len(huecos)),
        "episodios": ep,
    }
 
 
# ============================================================
# 5. LÍMITES ESTADÍSTICOS (global o por estado de la máquina)
# ============================================================
 
def tabla_limites(df, columnas, k, robusto, por_estado):
    base = df[df["estado_operativo"] == "Normal"]
    if base.empty:
        return pd.DataFrame()
 
    if por_estado:
        grupos = [
            (e, base[base["estado_maquina"] == e])
            for e in ["Apagado", "Descargado", "Carga"]
        ]
    else:
        grupos = [("Todos", base)]
 
    filas = []
    for estado, g in grupos:
        total = df if estado == "Todos" else df[df["estado_maquina"] == estado]
        for col in columnas:
            if col not in df.columns:
                continue
            v = g[col].dropna()
            if len(v) < 100:
                continue
            if robusto:   # mediana ± k·MAD (insensible a valores atípicos)
                centro = v.median()
                escala = 1.4826 * (v - centro).abs().median()
            else:         # media ± k·s
                centro = v.mean()
                escala = v.std(ddof=1)
            if not escala > 0:
                continue
 
            lim_inf, lim_sup = centro - k * escala, centro + k * escala
            x = total[[col, "estado_operativo"]].dropna()
            fuera = (x[col] < lim_inf) | (x[col] > lim_sup)
            es_normal = x["estado_operativo"] == "Normal"
            filas.append({
                "Estado máquina": estado,
                "Variable": col,
                "Centro": round(float(centro), 3),
                "Escala": round(float(escala), 3),
                "Límite inf.": round(float(lim_inf), 3),
                "Límite sup.": round(float(lim_sup), 3),
                "% fuera (Normal)": round(float(fuera[es_normal].mean() * 100), 2),
                "% fuera (Pre_fallo+Fallo)": (
                    round(float(fuera[~es_normal].mean() * 100), 2)
                    if (~es_normal).any() else np.nan
                ),
            })
    return pd.DataFrame(filas)
 
 
# ============================================================
# 6. DETECCIÓN TEMPRANA DE ANOMALÍAS (ML)
# ============================================================
 
@st.cache_resource(show_spinner="Construyendo variables por minuto…")
def construir_features(_df, clave):
    """Resumen por minuto: media y desviación de cada señal + ciclo de trabajo del compresor."""
    cols = [c for c in VARS_MODELO if c in _df.columns]
    d = _df.set_index("timestamp")
 
    agg = d[cols].resample("1min").agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["duty_on"] = (d["Motor_current"] >= UMBRAL_MOTOR_OFF).astype(float).resample("1min").mean()
    agg["duty_carga"] = (d["estado_maquina"] == "Carga").astype(float).resample("1min").mean()
 
    cod = d["estado_operativo"].map({"Normal": 0, "Pre_fallo": 1, "Fallo": 2})
    agg["estado_operativo"] = cod.resample("1min").max().map({0: "Normal", 1: "Pre_fallo", 2: "Fallo"})
    if "LPS" in d.columns:
        agg["LPS"] = d["LPS"].resample("1min").max()
 
    agg = agg.dropna(subset=[f"{cols[0]}_mean", "estado_operativo"])
    std_cols = [c for c in agg.columns if c.endswith("_std")]
    agg[std_cols] = agg[std_cols].fillna(0)
    return agg.reset_index()
 
 
@st.cache_resource(show_spinner="Entrenando el modelo de anomalías…")
def entrenar_y_puntuar(_feat, clave, corte_iso):
    """Isolation Forest entrenado SOLO con datos normales hasta la fecha de corte."""
    feat = _feat.copy()
    cols = [c for c in feat.columns if c not in ("timestamp", "estado_operativo", "LPS")]
    corte = pd.Timestamp(corte_iso)
 
    entrena = ((feat["timestamp"] <= corte) & (feat["estado_operativo"] == "Normal")).to_numpy()
    if entrena.sum() < 500:
        return None
 
    modelo = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1)
    modelo.fit(feat.loc[entrena, cols])
 
    feat["score"] = -modelo.score_samples(feat[cols])
    feat["score_s"] = (
        feat.set_index("timestamp")["score"].rolling("15min").median().to_numpy()
    )
    feat["entrena"] = entrena
 
    z_cols = [c for c in cols if c.endswith("_mean") or c.startswith("duty")]
    base = feat.loc[entrena, z_cols]
    return feat, base.mean(), base.std()
 
 
def evaluar_alarmas(res, ep_all, umbral, persist, ventana_h, corte):
    """Evaluación POR EVENTOS: antelación, ventaja sobre el LPS del tren y falsas alarmas."""
    res = res.copy()
    raw = (res["score_s"] > umbral).astype(int)
    res["alarma"] = raw.rolling(persist, min_periods=persist).sum().eq(persist)
 
    bloque = (res["alarma"] != res["alarma"].shift()).cumsum()
    sel = res["alarma"]
    eventos = (
        res[sel].groupby(bloque[sel])
        .agg(inicio=("timestamp", "min"), fin=("timestamp", "max"))
        .reset_index(drop=True)
    )
 
    filas, ventanas = [], []
    for _, e in ep_all.iterrows():
        v0 = e["inicio"] - pd.Timedelta(hours=ventana_h)
        ventanas.append((v0, e["fin"]))
 
        ev = eventos[(eventos["inicio"] >= v0) & (eventos["inicio"] <= e["fin"])]
        t_al = ev["inicio"].min() if not ev.empty else pd.NaT
 
        t_lps = pd.NaT
        if "LPS" in res.columns:
            w = res[(res["timestamp"] >= v0) & (res["timestamp"] <= e["fin"]) & (res["LPS"] == 1)]
            if not w.empty:
                t_lps = w["timestamp"].min()
 
        filas.append({
            "Modo de fallo": e["tipo_fallo"],
            "Inicio del fallo": e["inicio"],
            "Primera alarma": t_al,
            "Antelación (h)": (e["inicio"] - t_al).total_seconds() / 3600 if pd.notna(t_al) else np.nan,
            "Aviso LPS del tren": t_lps,
            "Ventaja sobre LPS (h)": (
                (t_lps - t_al).total_seconds() / 3600
                if pd.notna(t_al) and pd.notna(t_lps) else np.nan
            ),
            "Detectado": bool(pd.notna(t_al)),
            "En entrenamiento": bool(e["inicio"] <= corte),
        })
 
    def fuera_de_ventanas(t):
        return not any(v0 <= t <= v1 for v0, v1 in ventanas)
 
    if eventos.empty:
        falsas = eventos
    else:
        mask = eventos["inicio"].map(fuera_de_ventanas).astype(bool) & (eventos["inicio"] > corte)
        falsas = eventos[mask]
 
    en_ventana = pd.Series(False, index=res.index)
    for v0, v1 in ventanas:
        en_ventana |= (res["timestamp"] >= v0) & (res["timestamp"] <= v1)
    dias_test = int(((res["timestamp"] > corte) & ~en_ventana).sum()) / 1440
 
    return pd.DataFrame(filas), eventos, falsas, res, dias_test
 
 
def evidencia_precursora(res, mu, sd, t_inicio, horas=6):
    """Desviación (z) de cada variable en las horas previas al fallo vs. baseline normal."""
    w = res[
        (res["timestamp"] >= t_inicio - pd.Timedelta(hours=horas))
        & (res["timestamp"] < t_inicio)
    ]
    if len(w) < 10:
        return None
    z = ((w[mu.index].mean() - mu) / sd.replace(0, np.nan)).dropna()
    return z.reindex(z.abs().sort_values(ascending=False).index).head(8)
 
 
def romper_huecos(serie_t, serie_y):
    """Pone NaN tras un hueco de datos para que la línea no una periodos sin registro."""
    y = serie_y.astype(float).copy()
    y[serie_t.diff() > pd.Timedelta(minutes=HUECO_GRAFICO_MIN)] = np.nan
    return y
 
 
 
# ============================================================
# 6b. INDICADORES UNE-EN 15341, GPS, RESUMEN DEL RANGO, GEMELO DE REFERENCIA
# ============================================================
 
def calcular_en15341(df, paso, regla, horas_mtto_prog):
    """
    T1 = tiempo de funcionamiento / (tiempo de funcionamiento + indisponibilidad por mantenimiento) x 100
    T2 = tiempo disponible durante el tiempo requerido / tiempo requerido x 100
    Supuestos (el dataset no trae órdenes de trabajo): indisponibilidad = tiempo en fallo (+ mtto
    programado que indiques); tiempo requerido = todo el registro o solo con el tren en movimiento.
    """
    h = paso / 3600
    ok = df["fallo"] == 0
    t_func = float(ok.sum() * h)
    t_indisp = float(df["fallo"].sum() * h + horas_mtto_prog)
    t1 = t_func / (t_func + t_indisp) * 100 if (t_func + t_indisp) > 0 else np.nan
 
    if regla.startswith("Tren en movimiento") and "gpsSpeed" in df.columns:
        req = df["gpsSpeed"] > 0
    else:
        req = pd.Series(True, index=df.index)
    t_req = float(req.sum() * h)
    t_disp = float((req & ok).sum() * h)
    t2 = t_disp / t_req * 100 if t_req > 0 else np.nan
    return {"T1": t1, "T2": t2, "t_func_h": t_func, "t_indisp_h": t_indisp,
            "t_req_h": t_req, "t_disp_req_h": t_disp}
 
 
RADIO_GPS_KM = 50.0   # puntos a más de esta distancia de la posición habitual se consideran GPS erróneo
 
 
@st.cache_resource(show_spinner=False)
def centro_gps(_df, clave):
    """Posición habitual del tren (mediana de todo el dataset; robusta a coordenadas erróneas)."""
    g = _df[["gpsLat", "gpsLong"]].dropna()
    g = g[(g["gpsLat"].abs() > 1e-6) & (g["gpsLong"].abs() > 1e-6)]
    return (float(g["gpsLat"].median()), float(g["gpsLong"].median())) if len(g) else (np.nan, np.nan)
 
 
def datos_gps(df, centro):
    """Puntos GPS válidos. Descarta vacíos, (0,0) y fixes erróneos lejos de la zona de operación."""
    if not {"gpsLat", "gpsLong"}.issubset(df.columns):
        return pd.DataFrame(), 0
    cols = ["timestamp", "gpsLat", "gpsLong", "estado_operativo"]
    if "gpsSpeed" in df.columns:
        cols.append("gpsSpeed")
    g = df[cols].dropna(subset=["gpsLat", "gpsLong"])
    g = g[
        (g["gpsLat"].abs() > 1e-6) & (g["gpsLong"].abs() > 1e-6)
        & (g["gpsLat"].abs() <= 90) & (g["gpsLong"].abs() <= 180)
    ]
    n_antes = len(g)
    lat0, lon0 = centro
    if pd.notna(lat0) and len(g):
        lat = np.radians(g["gpsLat"].to_numpy())
        a = (np.sin((lat - np.radians(lat0)) / 2) ** 2
             + np.cos(np.radians(lat0)) * np.cos(lat)
             * np.sin(np.radians(g["gpsLong"].to_numpy() - lon0) / 2) ** 2)
        dist = 6371.0 * 2 * np.arcsin(np.sqrt(a))
        g = g[dist <= RADIO_GPS_KM]
    return g, n_antes - len(g)
 
 
def distancia_km(g):
    """Distancia recorrida (haversine) entre muestras consecutivas, ignorando saltos GPS."""
    if len(g) < 2:
        return 0.0
    lat = np.radians(g["gpsLat"].to_numpy())
    lon = np.radians(g["gpsLong"].to_numpy())
    dt = g["timestamp"].diff().dt.total_seconds().to_numpy()[1:]
    a = (np.sin(np.diff(lat) / 2) ** 2
         + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(np.diff(lon) / 2) ** 2)
    d = 6371.0 * 2 * np.arcsin(np.sqrt(a))
    return float(d[(dt <= 60) & (d < 1.0)].sum())
 
 
def figura_mapa(g, colorear):
    n = max(1, len(g) // 5000)
    p = g.iloc[::n]
    nuevo = hasattr(go, "Scattermap")          # plotly >= 5.24; si no, Scattermapbox
    Traza = go.Scattermap if nuevo else go.Scattermapbox
 
    lat_c = float((p["gpsLat"].min() + p["gpsLat"].max()) / 2)
    lon_c = float((p["gpsLong"].min() + p["gpsLong"].max()) / 2)
    span = max(float(p["gpsLat"].max() - p["gpsLat"].min()),
               float(p["gpsLong"].max() - p["gpsLong"].min()) * np.cos(np.radians(lat_c)), 1e-3)
    zoom = float(np.clip(np.log2(360 / span) + 0.3, 2, 16))
 
    fig = go.Figure()
    fig.add_trace(Traza(lat=romper_huecos(p["timestamp"], p["gpsLat"]), lon=p["gpsLong"],
                        mode="lines", line=dict(width=2, color="#94a3b8"),
                        hoverinfo="skip", name="Recorrido"))
    hover = p["timestamp"].dt.strftime("%H:%M:%S")
    if colorear == "Velocidad" and "gpsSpeed" in p.columns:
        fig.add_trace(Traza(lat=p["gpsLat"], lon=p["gpsLong"], mode="markers", text=hover,
                            marker=dict(size=6, color=p["gpsSpeed"], colorscale="Turbo",
                                        showscale=True, colorbar=dict(title="gpsSpeed")),
                            name="Velocidad"))
    else:
        for estado, color in {"Normal": "#16a34a", "Pre_fallo": "#f59e0b", "Fallo": "#dc2626"}.items():
            q = p[p["estado_operativo"] == estado]
            if not q.empty:
                fig.add_trace(Traza(lat=q["gpsLat"], lon=q["gpsLong"], mode="markers",
                                    text=q["timestamp"].dt.strftime("%H:%M:%S"),
                                    marker=dict(size=6, color=color), name=estado))
    for etiqueta, fila, color in [("Inicio", g.iloc[0], "#2563eb"), ("Fin", g.iloc[-1], "#000000")]:
        fig.add_trace(Traza(lat=[fila["gpsLat"]], lon=[fila["gpsLong"]], mode="markers",
                            marker=dict(size=13, color=color), name=etiqueta,
                            text=[fila["timestamp"].strftime("%Y-%m-%d %H:%M:%S")]))
 
    capa = dict(style="open-street-map", center=dict(lat=lat_c, lon=lon_c), zoom=zoom)
    fig.update_layout(**({"map": capa} if nuevo else {"mapbox": capa}),
                      height=520, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h", y=1.02))
    return fig
 
 
def resumen_variables(df, cols):
    filas = []
    for c in cols:
        if c in df.columns:
            v = df[c].dropna()
            if not v.empty:
                filas.append({
                    "Variable": c, "Media": v.mean(), "Desv. est.": v.std(), "Mín": v.min(),
                    "P5": v.quantile(0.05), "Mediana": v.median(), "P95": v.quantile(0.95),
                    "Máx": v.max(),
                })
    return pd.DataFrame(filas).round(3)
 
 
@st.cache_resource(show_spinner="Entrenando el gemelo de referencia…")
def entrenar_gemelo(_res, clave, corte_iso, objetivo):
    """
    Gemelo de referencia (digital shadow): modelo de datos que predice la variable objetivo
    SOLO a partir de las condiciones de operación (corriente, ciclo de trabajo del compresor y su
    historia de 30 min). Entrenado con datos normales; el residuo (real - predicho) es el indicador.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
 
    r = _res.copy()
    tgt = f"{objetivo}_mean"
    if tgt not in r.columns:
        return None
    idx = r.set_index("timestamp")
    r["duty_on_30m"] = idx["duty_on"].rolling("30min").mean().to_numpy()
    r["duty_carga_30m"] = idx["duty_carga"].rolling("30min").mean().to_numpy()
    pred = [c for c in ["Motor_current_mean", "duty_on", "duty_carga", "duty_on_30m", "duty_carga_30m"]
            if c in r.columns]
    ent = r["entrena"].to_numpy()
    if ent.sum() < 500 or not pred:
        return None
 
    modelo = HistGradientBoostingRegressor(max_iter=200, random_state=42)
    modelo.fit(r.loc[ent, pred], r.loc[ent, tgt])
    r["real"] = r[tgt]
    r["predicho"] = modelo.predict(r[pred])
    r["residuo"] = r["real"] - r["predicho"]
    r["residuo_s"] = r.set_index("timestamp")["residuo"].rolling("30min").mean().to_numpy()
    sigma = float(r.loc[ent, "residuo_s"].std())
    return r[["timestamp", "estado_operativo", "entrena", "real", "predicho", "residuo", "residuo_s"]], sigma
 
 
# ============================================================
# 7. BARRA LATERAL Y CARGA
# ============================================================
 
st.sidebar.header("Filtros y parámetros")
 
ruta_txt = st.sidebar.text_input("Ruta del archivo de datos", RUTA_POR_DEFECTO)
ruta = Path(ruta_txt.strip().strip('"'))
 
try:
    df, paso_real, formato = preparar_datos(str(ruta), ruta.stat().st_mtime)
except Exception as error:
    st.error(f"Error cargando los datos: {error}")
    st.stop()
 
clave = f"{ruta}|{ruta.stat().st_mtime}"
st.sidebar.caption(
    f"Formato detectado: **{formato}**"
    + (f" (la extensión es «{ruta.suffix}»)" if ruta.suffix.lower() != ".parquet" and formato == "Parquet" else "")
)
 
f_min = df["timestamp"].min().date()
f_max = df["timestamp"].max().date()
 
if "rango" not in st.session_state:
    st.session_state["rango"] = (f_min, f_max)
 
 
def ir_ultimo_dia():
    st.session_state["rango"] = (f_max, f_max)
 
 
st.sidebar.button(f"Ir al último día ({f_max})", on_click=ir_ultimo_dia)
rango = st.sidebar.date_input("Rango de fechas", min_value=f_min, max_value=f_max, key="rango")
 
if isinstance(rango, (tuple, list)):
    f_ini, f_fin = (rango[0], rango[1]) if len(rango) == 2 else (rango[0], rango[0])
else:
    f_ini = f_fin = rango
if f_ini > f_fin:
    f_ini, f_fin = f_fin, f_ini
 
tipos_disponibles = sorted(df["tipo_fallo"].unique().tolist())
tipos_sel = st.sidebar.multiselect(
    "Tipos de fallo a resaltar",
    options=tipos_disponibles,
    default=[t for t in tipos_disponibles if t != "Normal"],
)
 
k_factor = st.sidebar.slider("Factor k para límites", 1.5, 4.0, 2.5, 0.5)
robusto = st.sidebar.checkbox("Límites robustos (mediana ± k·MAD)", value=False)
por_estado = st.sidebar.checkbox("Límites por estado de la máquina", value=True)
 
candidatas = [
    c for c in ["TP3", "TP2", "Reservoirs", "Motor_current", "Oil_temperature", "Flowmeter"]
    if c in df.columns
]
variable_serie = st.sidebar.selectbox("Variable principal en serie temporal", candidatas)
 
st.sidebar.divider()
st.sidebar.subheader("Detección temprana (ML)")
corte_def = f_min + timedelta(days=int((f_max - f_min).days * 0.6))
corte_fecha = st.sidebar.date_input(
    "Entrenar con datos normales hasta",
    value=corte_def, min_value=f_min, max_value=f_max, key="corte",
)
percentil = st.sidebar.slider("Percentil del umbral (sobre entrenamiento)", 99.0, 99.99, 99.5, 0.01)
persist = st.sidebar.slider("Persistencia mínima de la alarma (min)", 1, 60, 10)
ventana_h = st.sidebar.slider("Ventana de búsqueda antes del fallo (h)", 1, 72, 24)
 
st.sidebar.divider()
st.sidebar.subheader("Indicadores UNE-EN 15341")
opciones_req = ["Todo el registro"] + (["Tren en movimiento (gpsSpeed > 0)"] if "gpsSpeed" in df.columns else [])
regla_req = st.sidebar.selectbox("Tiempo requerido", opciones_req)
h_mtto = st.sidebar.number_input("Mantenimiento programado en el rango (h)", 0.0, 10000.0, 0.0, 0.5)
 
 
# ============================================================
# 8. FILTRADO Y KPIs
# ============================================================
 
t_ini = pd.Timestamp(f_ini)
t_fin = pd.Timestamp(f_fin) + pd.Timedelta(days=1)      # día final INCLUIDO
df_view = df[(df["timestamp"] >= t_ini) & (df["timestamp"] < t_fin)].copy()
 
if df_view.empty:
    st.warning("No existen registros en el rango seleccionado.")
    st.stop()
 
kpis = calcular_fiabilidad(df_view, paso_real)
episodios = kpis["episodios"]
episodios_todos = construir_episodios(df, paso_real)
 
 
# ============================================================
# 9. CABECERA E INDICADORES
# ============================================================
 
st.title("🚆 Mantenimiento Inteligente (iMaintenance) — Sistema APU Metro")
st.caption(
    f"Periodo: {f_ini} — {f_fin} | Registros: {len(df_view):,} | "
    f"Frecuencia mediana: {paso_real:.1f} s | Dataset MetroPT (Metro do Porto, 2022)"
)
 
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "Disponibilidad del registro",
    f"{kpis['disp_pct']:.2f}%" if pd.notna(kpis["disp_pct"]) else "N/A",
    f"{kpis['t_normal_h']:.1f} h sin fallo",
)
c2.metric("Episodios de fallo", kpis["num_fallos"], f"{kpis['t_fallo_h']:.1f} h en fallo")
c3.metric(
    "MTBF observado",
    f"{kpis['mtbf_obs_h']:.1f} h" if pd.notna(kpis["mtbf_obs_h"]) else "N/A",
)
c4.metric(
    "Duración media del episodio",
    f"{kpis['dur_media_min'] / 60:.2f} h" if pd.notna(kpis["dur_media_min"]) else "N/A",
)
c5.metric("Cobertura del registro", f"{kpis['cobertura_pct']:.1f}%", f"{kpis['n_huecos']} huecos de datos")
 
st.info(
    "Nota metodológica: la duración del episodio es el tiempo registrado en fallo, no el MTTR real "
    "(requiere órdenes de trabajo con inicio y fin de reparación). El MTBF usa solo tiempo normal "
    "registrado entre episodios, sin contar huecos sin datos. Con 3 fallos, todos los KPIs de "
    "fiabilidad son orientativos."
)
st.divider()
 
 
# ============================================================
# 9b. INDICADORES TÉCNICOS UNE-EN 15341 (T1, T2)
# ============================================================
 
st.subheader("Indicadores técnicos de mantenimiento (UNE-EN 15341)")
en = calcular_en15341(df_view, paso_real, regla_req, h_mtto)
 
 
def pct(x):
    return f"{x:.2f}%" if pd.notna(x) else "N/A"
 
 
k1, k2, k3, k4 = st.columns(4)
k1.metric("T1 · Disponibilidad ligada al mantenimiento", pct(en["T1"]),
          f"{en['t_func_h']:.1f} h de funcionamiento")
k2.metric("T2 · Disponibilidad sobre tiempo requerido", pct(en["T2"]),
          f"{en['t_disp_req_h']:.1f} h de {en['t_req_h']:.1f} h")
k3.metric("Indisponibilidad considerada", f"{en['t_indisp_h']:.1f} h")
k4.metric("Tiempo requerido", f"{en['t_req_h']:.1f} h")
 
with st.expander("Fórmulas y supuestos"):
    st.latex(r"T_1 = \frac{TF}{TF + TI}\times 100 \qquad T_2 = \frac{TD}{TR}\times 100")
    st.markdown(
        """
        - **TF**: tiempo total de funcionamiento (registros sin fallo).
        - **TI**: tiempo de indisponibilidad por mantenimiento. Aquí se aproxima con el tiempo en fallo
          más el mantenimiento programado que indiques en la barra lateral.
        - **TR**: tiempo requerido, intervalo en que el usuario demanda que el elemento cumpla su función.
          El dataset no trae horarios de servicio: elige «todo el registro» o «tren en movimiento».
        - **TD**: tiempo disponible conseguido dentro del tiempo requerido.
        - El dataset no incluye órdenes de trabajo, así que son indicadores aproximados. Comprueba la
          numeración y redacción exactas (T1, T2) en el texto de la norma.
        """
    )
st.divider()
 
 
# ============================================================
# 10. SERIE TEMPORAL E IMPACTO POR MODO DE FALLO
# ============================================================
 
col_izq, col_der = st.columns([2.2, 1])
 
with col_izq:
    st.subheader(f"Serie temporal: {variable_serie}")
 
    salto = max(1, len(df_view) // 20000)
    df_plot = df_view.iloc[::salto][["timestamp", variable_serie]].copy()
    df_plot[variable_serie] = romper_huecos(df_plot["timestamp"], df_plot[variable_serie])
 
    fig_ts = go.Figure(
        go.Scattergl(x=df_plot["timestamp"], y=df_plot[variable_serie], mode="lines",
                     name=variable_serie, line=dict(width=1.2))
    )
    colores = {
        "Fuga_Aceite_Compresor": "rgba(220,38,38,0.25)",
        "Fuga_Aire_Clientes": "rgba(245,158,11,0.28)",
        "Fuga_Aire_Secador": "rgba(37,99,235,0.25)",
    }
    for _, e in episodios.iterrows():
        if e["tipo_fallo"] in tipos_sel:
            fig_ts.add_vrect(
                x0=e["inicio"], x1=e["fin"] + pd.Timedelta(seconds=paso_real),
                fillcolor=colores.get(e["tipo_fallo"], "rgba(255,0,0,0.2)"),
                layer="below", line_width=0,
                annotation_text=e["tipo_fallo"], annotation_position="top left",
            )
    fig_ts.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10),
                         hovermode="x unified", xaxis_title="Fecha", yaxis_title=variable_serie)
    st.plotly_chart(fig_ts, **ANCHO_PLOT)
 
with col_der:
    st.subheader("Impacto por tipo de fallo (horas)")
    if not episodios.empty:
        resumen = (
            episodios.groupby("tipo_fallo", as_index=False)["duracion_h"].sum()
            .sort_values("duracion_h")
        )
        fig_bar = px.bar(resumen, x="duracion_h", y="tipo_fallo", orientation="h",
                         text_auto=".2f", labels={"duracion_h": "Horas en fallo", "tipo_fallo": "Modo de fallo"})
        fig_bar.update_layout(height=400, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
        st.plotly_chart(fig_bar, **ANCHO_PLOT)
    else:
        st.success("No hay episodios de fallo en el periodo seleccionado.")
 
st.divider()
 
 
# ============================================================
# 10b. MAPA GPS Y RESUMEN DEL RANGO
# ============================================================
 
st.subheader("Recorrido GPS del tren en el rango seleccionado")
gps, n_descartados = datos_gps(df_view, centro_gps(df, clave))
if gps.empty:
    st.info("No hay coordenadas GPS válidas en este rango (vacías, en 0,0 o fuera de la zona habitual).")
else:
    cm1, cm2, cm3, cm4 = st.columns(4)
    cm1.metric("Puntos GPS válidos", f"{len(gps):,}")
    cm2.metric("Distancia estimada", f"{distancia_km(gps):.1f} km")
    if "gpsSpeed" in gps.columns:
        mov = gps.loc[gps["gpsSpeed"] > 0, "gpsSpeed"]
        cm3.metric("Velocidad media en movimiento", f"{mov.mean():.1f}" if len(mov) else "N/A")
        cm4.metric("Velocidad máxima", f"{gps['gpsSpeed'].max():.0f}")
    opciones_color = ["Estado operativo"] + (["Velocidad"] if "gpsSpeed" in gps.columns else [])
    colorear = st.radio("Colorear el recorrido por", opciones_color, horizontal=True)
    st.plotly_chart(figura_mapa(gps, colorear), **ANCHO_PLOT)
    st.caption("El mapa usa las coordenadas del dataset; si el rango es largo se muestrea para ir fluido. "
               f"La distancia suma tramos entre muestras consecutivas e ignora saltos GPS. "
               f"Se descartaron {n_descartados:,} puntos con coordenadas erróneas (a más de {RADIO_GPS_KM:.0f} km de la zona habitual).")
 
st.subheader("Resumen de variables en el rango")
vars_res = [c for c in ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature",
                        "Motor_current", "Flowmeter"] if c in df_view.columns]
st.dataframe(resumen_variables(df_view, vars_res), hide_index=True, **ANCHO_DF)
 
cr1, cr2 = st.columns([1.3, 1])
with cr1:
    st.markdown("**Media por estado de la máquina** (el promedio global mezcla regímenes distintos)")
    por_estado_df = (
        df_view[df_view["estado_maquina"] != "Sin dato"]
        .groupby("estado_maquina")[vars_res].mean().T.round(3).reset_index()
        .rename(columns={"index": "Variable"})
    )
    st.dataframe(por_estado_df, hide_index=True, **ANCHO_DF)
with cr2:
    st.markdown("**Operación del compresor**")
    est = df_view["estado_maquina"]
    h_reg = len(df_view) * paso_real / 3600
    encendido = float((est.isin(["Descargado", "Carga"])).mean() * 100)
    carga_pct = float((est == "Carga").mean() * 100)
    ciclos = int(((est == "Carga") & (est.shift() != "Carga")).sum())
    st.metric("Compresor encendido", f"{encendido:.1f}% del tiempo")
    st.metric("En carga", f"{carga_pct:.1f}% del tiempo")
    st.metric("Ciclos de carga", f"{ciclos}", f"{ciclos / h_reg:.1f} por hora" if h_reg > 0 else None)
st.caption("El ciclo de trabajo (% en carga y ciclos por hora) sube cuando hay fugas de aire: "
           "el compresor trabaja más para mantener la presión.")
st.divider()
 
 
# ============================================================
# 11. TABLA DE EPISODIOS
# ============================================================
 
st.subheader("Histórico de episodios de fallo")
if not episodios.empty:
    tabla_ep = episodios.copy()
    for c in ["inicio", "fin"]:
        tabla_ep[c] = tabla_ep[c].dt.strftime("%Y-%m-%d %H:%M:%S")
    tabla_ep = tabla_ep.round({"duracion_h": 3, "duracion_min": 2, "cobertura_pct": 1})
    st.dataframe(tabla_ep, hide_index=True, **ANCHO_DF)
else:
    st.write("No existen episodios registrados en este periodo.")
st.divider()
 
 
# ============================================================
# 12. LÍMITES ESTADÍSTICOS
# ============================================================
 
st.subheader(
    f"Límites de referencia ({'mediana ± ' if robusto else 'media ± '}{k_factor}"
    f"{'·MAD' if robusto else '·s'}, sobre datos Normales)"
)
df_lim = tabla_limites(df_view, COLUMNAS_ANALISIS, k_factor, robusto, por_estado)
if not df_lim.empty:
    st.dataframe(df_lim, hide_index=True, **ANCHO_DF)
else:
    st.warning("No hay suficientes registros normales para calcular límites.")
st.caption(
    "El compresor trabaja en tres regímenes (apagado, descargado, en carga), por eso un límite global "
    "mezcla poblaciones y produce cotas físicamente absurdas (p. ej. negativas). Con «por estado» cada "
    "régimen tiene su propio límite. «% fuera (Pre_fallo+Fallo)» es la sensibilidad del límite; "
    "«% fuera (Normal)» es su tasa de falsas alarmas."
)
st.divider()
 
 
# ============================================================
# 13. DETECCIÓN TEMPRANA DE ANOMALÍAS
# ============================================================
 
st.subheader("Detección temprana de anomalías (Isolation Forest)")
res = mu = sd = None
 
if not SKLEARN_OK:
    st.info("Instala scikit-learn para activar esta sección:  `pip install scikit-learn`")
else:
    corte = pd.Timestamp(corte_fecha) + pd.Timedelta(days=1)
    feat = construir_features(df, clave)
    salida = entrenar_y_puntuar(feat, clave, corte.isoformat())
 
    if salida is None:
        st.warning("Hay muy pocos minutos normales antes de la fecha de corte. Mueve la fecha de entrenamiento.")
    else:
        res, mu, sd = salida
        umbral = float(np.percentile(res.loc[res["entrena"], "score_s"], percentil))
        tabla_ev, eventos, falsas, res_al, dias_test = evaluar_alarmas(
            res, episodios_todos, umbral, persist, ventana_h, corte
        )
        test_ev = tabla_ev[~tabla_ev["En entrenamiento"]] if not tabla_ev.empty else tabla_ev
 
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fallos detectados (test)", f"{int(test_ev['Detectado'].sum())} / {len(test_ev)}" if len(test_ev) else "N/A")
        m2.metric(
            "Antelación mediana (h)",
            f"{test_ev['Antelación (h)'].median():.1f}"
            if len(test_ev) and test_ev["Antelación (h)"].notna().any() else "N/A",
        )
        m3.metric("Falsas alarmas / día (test)", f"{len(falsas) / dias_test:.2f}" if dias_test > 0 else "N/A")
        m4.metric("Umbral de anomalía", f"{umbral:.3f}")
 
        rv = res_al[(res_al["timestamp"] >= t_ini) & (res_al["timestamp"] < t_fin)]
        fig_ml = go.Figure(
            go.Scattergl(x=rv["timestamp"], y=romper_huecos(rv["timestamp"], rv["score_s"]),
                         mode="lines", name="Índice de anomalía (mediana 15 min)", line=dict(width=1.2))
        )
        fig_ml.add_hline(y=umbral, line_dash="dash", line_color="orange", annotation_text="Umbral")
        al = rv[rv["alarma"]]
        if not al.empty:
            fig_ml.add_trace(go.Scattergl(x=al["timestamp"], y=al["score_s"], mode="markers",
                                          marker=dict(color="red", size=4), name="Alarma"))
        for _, e in episodios.iterrows():
            fig_ml.add_vrect(x0=e["inicio"], x1=e["fin"] + pd.Timedelta(seconds=paso_real),
                             fillcolor=colores.get(e["tipo_fallo"], "rgba(255,0,0,0.2)"),
                             layer="below", line_width=0)
        if t_ini <= corte <= t_fin:
            fig_ml.add_shape(type="line", x0=corte, x1=corte, y0=0, y1=1, yref="paper",
                             line=dict(dash="dot", color="gray"))
            fig_ml.add_annotation(x=corte, y=1, yref="paper", text="Fin del entrenamiento",
                                  showarrow=False, yanchor="bottom")
        fig_ml.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                             hovermode="x unified", xaxis_title="Fecha", yaxis_title="Índice de anomalía")
        st.plotly_chart(fig_ml, **ANCHO_PLOT)
 
        if not tabla_ev.empty:
            t_show = tabla_ev.copy()
            for c in ["Inicio del fallo", "Primera alarma", "Aviso LPS del tren"]:
                t_show[c] = t_show[c].dt.strftime("%Y-%m-%d %H:%M")
            st.dataframe(t_show.round({"Antelación (h)": 2, "Ventaja sobre LPS (h)": 2}),
                         hide_index=True, **ANCHO_DF)
 
        st.caption(
            "Modelo no supervisado: aprende el comportamiento normal (resumen por minuto: media/desviación de "
            "cada señal y ciclo de trabajo del compresor) y puntúa cuánto se aleja. Se evalúa por eventos, no por "
            "accuracy. Antelación > 0: alarma antes del inicio del fallo. «Ventaja sobre LPS»: horas de adelanto "
            "frente al aviso del propio tren. Los fallos marcados «En entrenamiento» ocurren antes de la fecha de "
            "corte y NO cuentan como validación. Con solo 3 fallos, los resultados son una prueba de concepto, "
            "no una validación estadística."
        )
 
        with st.expander("Escenario económico orientativo (CBM frente a correctivo)"):
            e1, e2, e3 = st.columns(3)
            coste_fallo = e1.number_input("Coste de un fallo no anticipado (€)", 0, 10_000_000, 20_000, 1_000)
            coste_insp = e2.number_input("Coste de inspección por alarma (€)", 0, 100_000, 300, 50)
            pct_evita = e3.slider("% de fallos detectados que se evitan", 0, 100, 70)
 
            n_det = int(test_ev["Detectado"].sum()) if len(test_ev) else 0
            ahorro = n_det * pct_evita / 100 * coste_fallo
            gasto = (n_det + len(falsas)) * coste_insp
            x1, x2, x3 = st.columns(3)
            x1.metric("Ahorro estimado", f"{ahorro:,.0f} €")
            x2.metric("Coste de inspecciones", f"{gasto:,.0f} €")
            x3.metric("Balance", f"{ahorro - gasto:,.0f} €")
            st.caption("Valores de ejemplo para ilustrar el razonamiento de coste del ciclo de vida; "
                       "sustitúyelos por datos reales del operador. Solo cuenta fallos del periodo de test.")
st.divider()
 
 
# ============================================================
# 13b. GEMELO DE REFERENCIA (digital shadow)
# ============================================================
 
st.subheader("Gemelo de referencia: ¿qué valor debería tener la variable?")
if res is None or not SKLEARN_OK:
    st.info("Requiere scikit-learn y suficientes datos normales antes de la fecha de corte.")
else:
    objetivo = st.selectbox("Variable a modelar", [c for c in ["Oil_temperature", "TP3", "Reservoirs"]
                                                   if f"{c}_mean" in res.columns])
    salida_g = entrenar_gemelo(res, clave, corte.isoformat(), objetivo)
    if salida_g is None:
        st.warning("No se pudo entrenar el gemelo con los datos disponibles.")
    else:
        gem, sigma = salida_g
        gv = gem[(gem["timestamp"] >= t_ini) & (gem["timestamp"] < t_fin)]
        test = gem[(~gem["entrena"]) & (gem["estado_operativo"] == "Normal")]
        rmse_ent = float(np.sqrt((gem.loc[gem["entrena"], "residuo"] ** 2).mean()))
        rmse_test = float(np.sqrt((test["residuo"] ** 2).mean())) if len(test) else np.nan
 
        g1, g2, g3 = st.columns(3)
        g1.metric("Error (RMSE) en entrenamiento", f"{rmse_ent:.3f}")
        g2.metric("Error (RMSE) en test normal", f"{rmse_test:.3f}" if pd.notna(rmse_test) else "N/A")
        g3.metric("Banda de alarma (3σ del residuo)", f"± {3 * sigma:.3f}")
 
        fig_g = go.Figure()
        fig_g.add_trace(go.Scattergl(x=gv["timestamp"], y=romper_huecos(gv["timestamp"], gv["real"]),
                                     mode="lines", name="Real", line=dict(width=1.2)))
        fig_g.add_trace(go.Scattergl(x=gv["timestamp"], y=romper_huecos(gv["timestamp"], gv["predicho"]),
                                     mode="lines", name="Gemelo (esperado)", line=dict(width=1.2, dash="dot")))
        fig_g.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                            yaxis_title=objetivo)
        st.plotly_chart(fig_g, **ANCHO_PLOT)
 
        fig_r = go.Figure(go.Scattergl(x=gv["timestamp"], y=romper_huecos(gv["timestamp"], gv["residuo_s"]),
                                       mode="lines", name="Residuo suavizado (30 min)"))
        fig_r.add_hline(y=3 * sigma, line_dash="dash", line_color="orange")
        fig_r.add_hline(y=-3 * sigma, line_dash="dash", line_color="orange")
        for _, e in episodios.iterrows():
            fig_r.add_vrect(x0=e["inicio"], x1=e["fin"] + pd.Timedelta(seconds=paso_real),
                            fillcolor=colores.get(e["tipo_fallo"], "rgba(255,0,0,0.2)"),
                            layer="below", line_width=0)
        fig_r.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                            yaxis_title="Real − esperado")
        st.plotly_chart(fig_r, **ANCHO_PLOT)
 
        res_estado = (gem[~gem["entrena"]].groupby("estado_operativo")["residuo"].mean().round(3)
                      .reset_index().rename(columns={"residuo": "Residuo medio (test)"}))
        st.dataframe(res_estado, hide_index=True, **ANCHO_DF)
        st.caption(
            "Esto es un gemelo de referencia (digital shadow) basado en datos, no un gemelo digital físico. "
            "Aprende cuánto debería valer la variable dado el régimen de trabajo del compresor, y el residuo "
            "mide la desviación. Un gemelo físico exigiría un modelo termodinámico del compresor y del circuito "
            "neumático (volúmenes, curvas, caudales de consumo, temperatura ambiente) que este dataset no aporta."
        )
st.divider()
 
 
# ============================================================
# 14. CAUSA RAÍZ, EVIDENCIA, FMECA Y ÁRBOL DE FALLOS
# ============================================================
 
st.subheader("Análisis de causa raíz (5 porqués), FMECA y árbol de fallos")
 
modos = [m for m in RCA_FMECA if m in tipos_disponibles] or list(RCA_FMECA)
modo_rca = st.selectbox("Selecciona el modo de fallo", modos)
info = RCA_FMECA[modo_rca]
 
c_a, c_b = st.columns([1.2, 1])
with c_a:
    st.markdown(f"**Prioridad técnica orientativa:** {info['prioridad']}")
    st.markdown(f"**Efecto potencial en el tren:** {info['efecto_tren']}")
    st.markdown(f"**Señales clave (hipótesis):** `{info['senales_clave']}`")
    st.markdown(f"**Acción recomendada en taller:** {info['accion_taller']}")
with c_b:
    st.markdown("**Análisis de los 5 porqués:**")
    for paso in info["cinco_porques"]:
        st.write(paso)
 
st.warning(
    "Los 5 porqués son hipótesis técnicas. Su confirmación requiere inspección física, "
    "documentación de mantenimiento y validación del personal responsable."
)
 
# Evidencia en datos: ¿qué señales se desviaron antes del fallo?
if res is not None:
    ep_modo = episodios_todos[episodios_todos["tipo_fallo"] == modo_rca]
    if not ep_modo.empty:
        z = evidencia_precursora(res, mu, sd, ep_modo.iloc[0]["inicio"])
        if z is not None and not z.empty:
            st.markdown("**Evidencia en los datos:** desviación (z) de cada señal en las 6 h previas al fallo "
                        "respecto al comportamiento normal de entrenamiento.")
            fig_z = px.bar(x=z.values[::-1], y=z.index[::-1], orientation="h",
                           labels={"x": "z (desviaciones típicas)", "y": ""})
            fig_z.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_z, **ANCHO_PLOT)
            st.caption("Úsalo para contrastar «señales clave»: si las señales que más se desvían no coinciden "
                       "con las hipótesis, hay que revisar la hipótesis.")
 
st.markdown("**FMECA simplificado** (S, O, D en escala 1-10: estimaciones propias del caso, a validar con histórico)")
fmeca = pd.DataFrame([
    {"Modo de fallo": m, "S": v["S"], "O": v["O"], "D": v["D"], "RPN": v["S"] * v["O"] * v["D"],
     "Señales de detección": v["senales_clave"]}
    for m, v in RCA_FMECA.items()
]).sort_values("RPN", ascending=False)
st.dataframe(fmeca, hide_index=True, **ANCHO_DF)
 
st.markdown("**Árbol de fallos (FTA) simplificado**")
st.graphviz_chart(ARBOL_FALLOS)
st.divider()
 
 
# ============================================================
# 15. RESUMEN TÉCNICO
# ============================================================
 
st.subheader("Resumen técnico del periodo")
if not episodios.empty:
    por_tipo = episodios.groupby("tipo_fallo")["duracion_h"].sum()
    st.markdown(
        f"""
        - Se han identificado **{len(episodios)} episodios** de fallo en el periodo analizado.
        - El tiempo registrado en fallo es de **{kpis['t_fallo_h']:.2f} h**.
        - El modo con mayor duración acumulada es **{por_tipo.idxmax()}** ({por_tipo.max():.2f} h).
        - La disponibilidad estimada sobre los registros es **{kpis['disp_pct']:.2f}%**
          (cobertura del registro: {kpis['cobertura_pct']:.1f}%).
        """
    )
else:
    st.write("No se han registrado episodios de fallo durante el periodo.")
 
st.caption("iMaintenance APU | Prototipo de fiabilidad y mantenimiento basado en condición.")
 
