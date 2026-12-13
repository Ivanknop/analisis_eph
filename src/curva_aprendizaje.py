"""Bloque B (notebook 13b): GB de X_PRINCIPAL con train del universo 2016+, de 2003–2025 o
submuestreado por vivienda (U3 y curva de aprendizaje), y evaluación pareada sobre las mismas
filas de test con bootstrap por vivienda y banda de ruido."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import constantes as cte
import modelos as mo
import universo_entrenamiento as ue
import validacion as va
from features import CLAVE_PAR

UNIVERSO_COMPLETO = "universo_2003_2025"
UNIVERSO_RECIENTE = "universo_2016_2025"
FRACCIONES = (0.1, 0.25, 0.5)
EXTRACCIONES = (0, 1, 2)
SEMILLA_SUBMUESTREO = 20261212
# h=1: 2019 es el U1 más chico de los folds comparables, 2022 el más grande y más reciente
# (el más parecido al GB final de U1 que va al 14). Preregistro del bloque B.
FOLDS_SENSIBILIDAD = (2019, 2022)
FRACCION_SENSIBILIDAD = 0.1
MIN_FOLDS_REGLA = 3
METRICAS_MAYOR_ES_MEJOR = ("auc_roc",)
# La media predicha − observada con signo no tiene una dirección "mejor": un Δ negativo puede alejar la predicción
# de la tasa. Se reporta sin marca; la calibración de nivel se marca con su valor absoluto.
METRICA_SESGO = "diferencia_media_predicha"
METRICA_SESGO_ABSOLUTO = "sesgo_nivel_absoluto"
SIN_DIRECCION = "sin_direccion"
EPS_PROBABILIDAD = 1e-15


def configuracion_x_principal(objetivo_modelado: str, h: int) -> mo.Configuracion:
    """GB de X_PRINCIPAL con K = 5 del bloque D (el de `07_predicciones` y del modelo final)."""
    return mo.configuracion_bloque_d(objetivo_modelado, h, mo.X_PRINCIPAL_VERSION[(objetivo_modelado, h)],
                                     mo.SEMILLAS_X_PRINCIPAL)


@va.solo_train
def datos_fold_universo(pares: pd.DataFrame, anio_test: int, configuracion: mo.Configuracion,
                        universo: str = UNIVERSO_COMPLETO) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train del fold restringido a `universo` (por año de origen) y test completo del fold."""
    if universo not in cte.UNIVERSOS:
        raise ValueError(f"universo desconocido: {universo}")
    train, test = mo.datos_fold_configuracion(pares, anio_test, configuracion)
    return train[ue.en_universo(train, universo)], test


def uniforme_vivienda(tabla: pd.DataFrame, extraccion: int, semilla: int = SEMILLA_SUBMUESTREO) -> pd.Series:
    """Uniforme en [0, 1) fijo por vivienda (`CLAVE_VIVIENDA`), semilla y extracción, igual en cualquier fold."""
    # Hash y no un generador: el valor de una vivienda no depende de qué otras están en la tabla,
    # así las muestras quedan anidadas entre fracciones y coinciden entre folds.
    claves = va.clave_texto(tabla, va.CLAVE_VIVIENDA)
    unicas = claves.unique()
    valores = {c: int.from_bytes(hashlib.sha256(f"{semilla}|{extraccion}|{c}".encode()).digest()[:8], "big") / 2**64
               for c in unicas}
    return claves.map(valores).astype(float)


def submuestra_fraccion(train: pd.DataFrame, fraccion: float, extraccion: int,
                        semilla: int = SEMILLA_SUBMUESTREO) -> pd.DataFrame:
    """Pares de las viviendas con uniforme < `fraccion`: viviendas enteras, anidadas entre fracciones."""
    if not 0 < fraccion <= 1:
        raise ValueError(f"fracción fuera de (0, 1]: {fraccion}")
    return train[uniforme_vivienda(train, extraccion, semilla) < fraccion]


def submuestra_n(train: pd.DataFrame, n: int, extraccion: int, semilla: int = SEMILLA_SUBMUESTREO) -> pd.DataFrame:
    """Viviendas en orden de su uniforme hasta juntar al menos `n` pares (se pasa a lo sumo por una vivienda)."""
    if not 0 < n <= len(train):
        raise ValueError(f"n = {n} fuera de (0, {len(train)}]")
    u = uniforme_vivienda(train, extraccion, semilla)
    por_vivienda = u.groupby(u).size().sort_index()
    corte = por_vivienda.index[int(np.searchsorted(por_vivienda.cumsum().to_numpy(), n))]
    return train[u <= corte]


def desvio_trimestre(train: pd.DataFrame, muestra: pd.DataFrame) -> pd.DataFrame:
    """Participación de cada trimestre de origen en `muestra` contra `train`, y su diferencia en pp."""
    claves = ["ANO4_t", "TRIMESTRE_t"]
    tabla = pd.concat({"train": train.groupby(claves).size() / len(train),
                       "muestra": muestra.groupby(claves).size() / len(muestra)}, axis=1).fillna(0.0)
    tabla["diferencia_pp"] = 100 * (tabla["muestra"] - tabla["train"])
    return tabla.reset_index()


@va.solo_train
def folds_comparables(pares: pd.DataFrame, folds: list[int], objetivos: list[str], h: int) -> pd.DataFrame:
    """Por (objetivo, fold): tamaños del train de cada universo y si el de 2016+ tiene validación interna
    utilizable (`modelos.validacion_utilizable`, la regla vigente)."""
    filas = []
    for objetivo in objetivos:
        configuracion = configuracion_x_principal(objetivo, h)
        for anio in folds:
            fila = {"objetivo_modelado": objetivo, "h": h, "anio_test": anio}
            for universo in cte.UNIVERSOS:
                train, test = datos_fold_universo(pares, anio, configuracion, universo)
                etiqueta = universo.removeprefix("universo_")
                fila[f"n_train_{etiqueta}"] = len(train)
                utilizable = False
                if len(train):
                    mascara_es, mascara_val, _ = mo.particion_validacion_interna(train, configuracion.variable)
                    utilizable = mo.validacion_utilizable(train, mascara_es, mascara_val)
                    fila[f"n_es_{etiqueta}"] = int(mascara_es.sum())
                    fila[f"n_validacion_{etiqueta}"] = int(mascara_val.sum())
                fila[f"utilizable_{etiqueta}"] = utilizable
            fila["n_test_limpio"] = int(va.mascara_evaluacion(test, configuracion.variable).sum())
            fila["comparable"] = fila["utilizable_2016_2025"] and fila["utilizable_2003_2025"]
            filas.append(fila)
    return pd.DataFrame(filas)


def parametros_variante(configuracion: mo.Configuracion, universo: str = UNIVERSO_COMPLETO,
                        submuestra: dict | None = None, sensibilidad: str | None = None) -> dict:
    """Parámetros del manifest de una variante: los de `configuracion` con `universo` y, si hay, `submuestra`
    y `sensibilidad` (el id es su hash)."""
    parametros = {**configuracion.parametros(), "universo": universo}
    if submuestra:
        parametros["submuestra"] = dict(submuestra)
    if sensibilidad:
        parametros["sensibilidad"] = sensibilidad
    return parametros


def directorio_variante(raiz: Path, parametros: dict) -> Path:
    """`raiz/{objetivo}/h={h}/configuracion={id}/`, con id = hash de `parametros`."""
    return va.ruta_predicciones(raiz, parametros["objetivo_modelado"], parametros["h"],
                                va.id_parametros(parametros)).parent


def _escribir_json(ruta: Path, contenido: dict) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(contenido, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


@va.solo_train
def correr_variante(pares: pd.DataFrame, anio_test: int, configuracion: mo.Configuracion, parametros: dict,
                    train: pd.DataFrame, test: pd.DataFrame, raiz: Path, repo: Path, notebook_origen: str,
                    estado_git: dict | None = None) -> dict:
    """Ajusta `configuracion` sobre `train`, predice `test` y escribe el fold (float32, zstd) con su
    `ajuste.json`; reanuda si ya está completo. Devuelve el registro del ajuste."""
    directorio = directorio_variante(raiz, parametros)
    base = {"configuracion_id": directorio.name.removeprefix("configuracion="), "anio_test": anio_test}
    if mo.fold_completo(directorio, anio_test):
        return {**base, **mo.leer_ajuste(directorio, anio_test), "reanudado": True}
    va.exigir_sin_holdout(train)
    if not (directorio / "manifest.json").exists():
        _escribir_json(directorio / "manifest.json",
                       va.manifest_configuracion(parametros, repo, notebook_origen, configuracion.nombre))
    modelo = mo.entrenar_fold(train, configuracion)
    if modelo is None:
        return {**base, "omitido": "sin_validacion_interna", "reanudado": False}
    tabla = mo.tabla_predicciones(test, train, mo.predecir(modelo, test), configuracion, anio_test)
    va.verificar_predicciones_fuera_de_muestra(tabla)
    ruta = mo.ruta_fold(directorio, anio_test)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla.astype({"prediccion": "float32", "y_observado": "float32"}).to_parquet(ruta, index=False,
                                                                               compression="zstd")
    ajuste = {**modelo.info, "n_train": len(train), "fraccion_historica_train": float((train["era"] == "historica").mean()),
              "n_test_limpio": int((tabla["conjunto_evaluacion"] == "limpio").sum()), **(estado_git or {})}
    _escribir_json(ruta.parent / "ajuste.json", ajuste)
    return {**base, **ajuste, "reanudado": False}


def leer_variante(raiz: Path, parametros: dict, conjunto: str = "limpio") -> pd.DataFrame:
    """Predicciones escritas de la variante (todos los folds), verificadas, del `conjunto` pedido."""
    directorio = directorio_variante(raiz, parametros)
    partes = [pd.read_parquet(r) for r in sorted(directorio.glob("fold=*/data.parquet"))]
    if not partes:
        return pd.DataFrame(columns=va.COLUMNAS_PREDICCIONES)
    tabla = pd.concat(partes, ignore_index=True)
    va.verificar_predicciones_fuera_de_muestra(tabla)
    return tabla[tabla["conjunto_evaluacion"] == conjunto].reset_index(drop=True)


def alinear_variantes(tablas: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Una columna de predicción por variante sobre las mismas filas (`CLAVE_PAR`) más `y_observado`;
    falla si alguna variante no tiene exactamente las mismas filas o el mismo `y`."""
    nombres = list(tablas)
    referencia = tablas[nombres[0]].set_index(CLAVE_PAR).sort_index()
    if referencia.index.has_duplicates:
        raise ValueError(f"{nombres[0]}: filas de test duplicadas")
    salida = referencia[["y_observado"]].astype(float).copy()
    for nombre in nombres:
        tabla = tablas[nombre].set_index(CLAVE_PAR).sort_index()
        if not tabla.index.equals(referencia.index):
            raise ValueError(f"{nombre}: filas de test distintas de {nombres[0]}")
        if not np.allclose(tabla["y_observado"].astype(float), salida["y_observado"], atol=1e-6, equal_nan=True):
            raise ValueError(f"{nombre}: y_observado distinto de {nombres[0]}")
        salida[nombre] = tabla["prediccion"].astype(float)
    return salida.reset_index()


def metricas_variante(objetivo_modelado: str, y: np.ndarray, prediccion: np.ndarray, peso: np.ndarray) -> dict:
    """RMSE (trayectoria) o log loss y AUC (clasificación), más media predicha − observada con signo y en valor
    absoluto, ponderadas."""
    total = peso.sum()
    diferencia_media = float(np.sum(peso * (prediccion - y)) / total)
    sesgo = {METRICA_SESGO: diferencia_media, METRICA_SESGO_ABSOLUTO: abs(diferencia_media)}
    if not va.es_clasificacion(objetivo_modelado):
        return {"rmse": float(np.sqrt(np.sum(peso * (y - prediccion) ** 2) / total)), **sesgo}
    p = np.clip(prediccion, EPS_PROBABILIDAD, 1 - EPS_PROBABILIDAD)
    log_loss = float(-np.sum(peso * (y * np.log(p) + (1 - y) * np.log(1 - p))) / total)
    return {"log_loss": log_loss, "auc_roc": float(roc_auc_score(y, p, sample_weight=peso)), **sesgo}


def diferencia_contraste(valores: dict[str, float], a: list[str], b: list[str]) -> float:
    """Δ = a − b de una métrica. Con extracciones en los dos lados (mismo largo), mediana de las diferencias
    pareadas por extracción; si un lado es único, mediana del otro menos ese valor."""
    va_, vb = [valores[n] for n in a], [valores[n] for n in b]
    if len(va_) == len(vb):
        return float(np.median(np.subtract(va_, vb)))
    if len(vb) == 1:
        return float(np.median(va_) - vb[0])
    if len(va_) == 1:
        return float(va_[0] - np.median(vb))
    raise ValueError("contraste con extracciones de distinto largo en los dos lados")


def evaluar_fold(alineado: pd.DataFrame, variantes: list[str], objetivo_modelado: str,
                 contrastes: list[tuple[str, list[str], list[str]]], vivienda: pd.DataFrame,
                 n_boot: int = 200, seed: int = 42) -> pd.DataFrame:
    """Métricas de cada variante y Δ de cada contraste `(etiqueta, a, b)` con IC95% de un único bootstrap
    de cluster por vivienda (Poisson), compartido entre variantes y contrastes."""
    y = alineado["y_observado"].to_numpy(float)
    predicciones = {n: alineado[n].to_numpy(float) for n in variantes}

    def todas(_datos: pd.DataFrame, w: pd.Series) -> dict:
        peso = w.to_numpy(float)
        por_variante = {n: metricas_variante(objetivo_modelado, y, p, peso) for n, p in predicciones.items()}
        resultado = {f"{n}#{m}": v for n, valores in por_variante.items() for m, v in valores.items()}
        for etiqueta, a, b in contrastes:
            for metrica in next(iter(por_variante.values())):
                valores = {n: por_variante[n][metrica] for n in {*a, *b}}
                resultado[f"{etiqueta}#{metrica}"] = diferencia_contraste(valores, a, b)
        return resultado

    tabla = va.bootstrap_metricas_cluster(vivienda.reset_index(drop=True), list(vivienda.columns), todas,
                                          None, n_boot, seed)
    partes = tabla["metrica"].str.split("#", n=1, expand=True)
    tabla["variante"], tabla["metrica"] = partes[0], partes[1]
    tabla["es_contraste"] = tabla["variante"].isin([e for e, _, _ in contrastes])
    return tabla


def banda_bloque_d(tabla_banda: pd.DataFrame, objetivo_modelado: str, h: int, anio_test: int, metrica: str,
                   k: int) -> float:
    """p95 de la banda de K = `k` del bloque D para el fold; en folds sin banda propia, la mayor de los que la tienen.
    NaN si la métrica no tiene banda (media predicha en trayectoria)."""
    # La banda de |sesgo| reusa la del sesgo con signo: ||a| − |b|| ≤ |a − b|, así que la acota por arriba.
    if metrica == METRICA_SESGO_ABSOLUTO:
        metrica = METRICA_SESGO
    sub = tabla_banda[(tabla_banda["objetivo_modelado"] == objetivo_modelado) & (tabla_banda["h"] == h)
                      & (tabla_banda["k"] == k) & (tabla_banda["metrica"] == metrica)]
    if sub.empty:
        return float("nan")
    propia = sub[sub["anio_test"] == anio_test]
    return float(propia["p95"].iloc[0]) if len(propia) else float(sub["p95"].max())


def banda_k5(tabla_banda: pd.DataFrame, objetivo_modelado: str, h: int, anio_test: int, metrica: str) -> float:
    """`banda_bloque_d` con K = 5 (la banda de X_PRINCIPAL)."""
    return banda_bloque_d(tabla_banda, objetivo_modelado, h, anio_test, metrica, 5)


def p95_extracciones(valores: list[float]) -> float:
    """p95 de |Δ| entre los pares de extracciones de una variante (0 con una sola)."""
    if len(valores) < 2:
        return 0.0
    diferencias = [abs(a - b) for i, a in enumerate(valores) for b in valores[i + 1:]]
    return float(np.percentile(diferencias, 95))


def banda_combinada(banda: float, *p95_lados: float) -> float:
    """√(banda_K5² + Σ p95_extracciones²) sobre los lados del contraste que tienen extracciones."""
    return float(math.sqrt(banda ** 2 + sum(p ** 2 for p in p95_lados)))


def marcar_fold(delta: float, ic_bajo: float, ic_alto: float, banda: float, metrica: str) -> str:
    """`mejora` / `empeora` si Δ (a − b) sale a la vez del IC95% y de la banda en esa dirección; si no, `dentro`.
    El sesgo con signo queda `sin_direccion`."""
    if metrica == METRICA_SESGO:
        return SIN_DIRECCION
    signo = -1.0 if metrica in METRICAS_MAYOR_ES_MEJOR else 1.0
    d, bajo, alto = signo * delta, *sorted((signo * ic_bajo, signo * ic_alto))
    if alto < 0 and d < -banda:
        return "mejora"
    if bajo > 0 and d > banda:
        return "empeora"
    return "dentro"


def clasificar_contraste(marcas: pd.Series, deltas: pd.Series, metrica: str,
                         minimo: int = MIN_FOLDS_REGLA) -> str:
    """Regla del preregistro: `mejora` si la mediana de Δ va a favor, ≥ `minimo` folds mejoran y ≤ 1 empeora;
    `empeora`, lo simétrico; si no, `no distinguible`."""
    signo = -1.0 if metrica in METRICAS_MAYOR_ES_MEJOR else 1.0
    mediana = signo * float(np.median(deltas))
    mejoran, empeoran = int((marcas == "mejora").sum()), int((marcas == "empeora").sum())
    if mediana < 0 and mejoran >= minimo and empeoran <= 1:
        return "mejora"
    if mediana > 0 and empeoran >= minimo and mejoran <= 1:
        return "empeora"
    return "no distinguible"


def meseta(deltas: pd.Series, bandas: pd.Series) -> bool:
    """`True` si |Δ| del paso 50% → 100% queda dentro de la banda en ≥ ⌈n/2⌉ folds."""
    return int((deltas.abs() <= bandas).sum()) >= math.ceil(len(deltas) / 2)


def elegir_grilla(train: pd.DataFrame, configuracion: mo.Configuracion,
                  grilla: list[dict] = mo.GRILLA_GB) -> pd.DataFrame:
    """Pérdida de validación interna (una semilla, la de `PARAMETROS_GB_FIJOS`) de cada combinación de `grilla`
    sobre `train`; `elegida` = menor pérdida. Vacío si la validación interna no es utilizable."""
    va.exigir_sin_holdout(train)
    mascara_es, mascara_val, anio_validacion = mo.particion_validacion_interna(train, configuracion.variable)
    if not mo.validacion_utilizable(train, mascara_es, mascara_val):
        return pd.DataFrame()
    x = mo.preparar_x_gb(train, list(configuracion.columnas))
    y = mo._y(train, configuracion.objetivo_modelado, configuracion.variable)
    peso = pd.Series(1.0, index=train.index)
    filas = []
    for indice, hiper in enumerate(grilla):
        t0 = time.time()
        mejor, perdida = mo.parada_temprana_gb(x[mascara_es], y[mascara_es], peso[mascara_es], x[mascara_val],
                                               y[mascara_val], configuracion.objetivo_modelado, hiper)
        filas.append({"combinacion": indice, **hiper, "mejor_iteracion": mejor, "perdida_validacion": perdida,
                      "anio_validacion": anio_validacion, "n_es": int(mascara_es.sum()),
                      "n_validacion": int(mascara_val.sum()), "segundos": time.time() - t0})
    tabla = pd.DataFrame(filas)
    tabla["elegida"] = tabla["perdida_validacion"] == tabla["perdida_validacion"].min()
    return tabla
