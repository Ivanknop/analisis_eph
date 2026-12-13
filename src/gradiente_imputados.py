"""Pendiente del bloque C (notebook 11b): gradiente del sesgo de nivel de la permanencia predicha según cuánto
ingreso imputado entra en el train (`excluye`, `fraccion_max_0.5`, `conserva`), contra IC y banda de K = 1."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd

import constantes as cte
import modelos as mo
import validacion as va

NIVELES = {"excluye": "imputacion_excluye", "fmax": "imputacion_excluye_fraccion_max_0.5",
           "conserva": "imputacion_conserva"}
CONTRASTES = [("fmax_menos_excluye", ["fmax"], ["excluye"]),
              ("conserva_menos_fmax", ["conserva"], ["fmax"]),
              ("conserva_menos_excluye", ["conserva"], ["excluye"])]
CONTRASTE_PRINCIPAL = "conserva_menos_excluye"
PASOS = ("fmax_menos_excluye", "conserva_menos_fmax")
OBJETIVOS = ("entrada", "permanencia")
# Preregistro: verificación de la banda en los 2 últimos folds de cada h que también tienen banda del bloque D.
FOLDS_BANDA = {1: (2021, 2022), 4: (2020, 2021)}
NIVELES_BANDA = ("excluye", "conserva")
SEMILLAS_BANDA = mo.SEMILLAS_BLOQUE_D
N_REP_BANDA = 500
METRICA_SESGO = "diferencia_media_predicha"
METRICA_SESGO_ABSOLUTO = "sesgo_nivel_absoluto"
# Regla de adopción del bloque D: a lo sumo 2 folds en contra más allá de IC y banda.
MAX_FOLDS_EN_CONTRA = 2
PUNTAS = ("ninguna", "solo_t", "solo_th", "ambas")


def configuraciones_niveles(objetivo_modelado: str, h: int) -> dict[str, mo.Configuracion]:
    """GB de X_BASE con una semilla (bloques A y C) para cada nivel de `NIVELES`."""
    return {nombre: mo.configuracion_gb(objetivo_modelado, h, criterio) for nombre, criterio in NIVELES.items()}


def configuraciones_banda(objetivo_modelado: str, h: int, nivel: str) -> list[mo.Configuracion]:
    """Una configuración por semilla de `SEMILLAS_BANDA` (K = 1) del nivel; las de `excluye` son las del bloque D."""
    base = mo.configuracion_gb(objetivo_modelado, h, NIVELES[nivel])
    return [replace(base, semillas=(s,)) for s in SEMILLAS_BANDA]


def banda_k(tabla_banda: pd.DataFrame, objetivo_modelado: str, h: int, anio_test: int, metrica: str,
            k: int = 1) -> float:
    """p95 de la banda del bloque D para el fold y K; sin banda propia, la mayor de los folds que la tienen."""
    # La banda de |sesgo| reusa la del sesgo con signo, que la acota por arriba (||a| − |b|| ≤ |a − b|).
    if metrica == METRICA_SESGO_ABSOLUTO:
        metrica = METRICA_SESGO
    sub = tabla_banda[(tabla_banda["objetivo_modelado"] == objetivo_modelado) & (tabla_banda["h"] == h)
                      & (tabla_banda["k"] == k) & (tabla_banda["metrica"] == metrica)]
    if sub.empty:
        raise ValueError(f"sin banda del bloque D para {objetivo_modelado} h={h} {metrica} k={k}")
    propia = sub[sub["anio_test"] == anio_test]
    return float(propia["p95"].iloc[0]) if len(propia) else float(sub["p95"].max())


def p95_semillas(predicciones: np.ndarray, y: np.ndarray, objetivo_modelado: str, anio_test: int) -> float:
    """p95 de |Δ media − tasa| entre dos modelos de K = 1 (filas de `predicciones`), como la banda del bloque D."""
    diferencias = mo.diferencias_ruido(predicciones, y, objetivo_modelado, 1, N_REP_BANDA, seed=anio_test * 10 + 1)
    return float(diferencias[METRICA_SESGO].abs().quantile(0.95))


def banda_fold(banda_d: float, propia: float, razon_maxima: float) -> float:
    """Banda del preregistro: en folds verificados, max(D, propia); en el resto, D × razón máxima si es > 1."""
    if not math.isnan(propia):
        return max(banda_d, propia)
    return banda_d * razon_maxima if razon_maxima > 1 else banda_d


def marcar_direccion(delta: float, ic_bajo: float, ic_alto: float, banda: float) -> str:
    """`baja` / `sube` si Δ sale a la vez del IC95% y de la banda en esa dirección; si no, `dentro`."""
    if ic_alto < 0 and delta < -banda:
        return "baja"
    if ic_bajo > 0 and delta > banda:
        return "sube"
    return "dentro"


def clasificar(marcas: pd.Series, deltas: pd.Series) -> str:
    """Regla: `baja` si mediana < 0, ≥ ⌈n/2⌉ folds bajan y ≤ 2 suben; `sube`, lo simétrico; si no,
    `no distinguible`."""
    n = len(marcas)
    minimo = math.ceil(n / 2)
    mediana = float(np.median(deltas))
    bajan, suben = int((marcas == "baja").sum()), int((marcas == "sube").sum())
    if mediana < 0 and bajan >= minimo and suben <= MAX_FOLDS_EN_CONTRA:
        return "baja"
    if mediana > 0 and suben >= minimo and bajan <= MAX_FOLDS_EN_CONTRA:
        return "sube"
    return "no distinguible"


def gradiente_supera_ruido(clase_principal: str, medianas_pasos: list[float]) -> bool:
    """El contraste principal baja más allá del ruido y los dos pasos tienen mediana de Δ < 0."""
    return clase_principal == "baja" and all(m < 0 for m in medianas_pasos)


def lectura_sesgo(clase_absoluto: str) -> str:
    """Traduce la clase del Δ|sesgo|: `baja` = `acerca` a la tasa, `sube` = `aleja`."""
    return {"baja": "acerca", "sube": "aleja"}.get(clase_absoluto, "no distinguible")


def punta_imputada(pares: pd.DataFrame) -> pd.Series:
    """`ninguna` / `solo_t` / `solo_th` / `ambas` según las marcas `imputado_t` e `imputado_th`."""
    t = pares["imputado_t"].astype("boolean").fillna(False).to_numpy(bool)
    th = pares["imputado_th"].astype("boolean").fillna(False).to_numpy(bool)
    return pd.Series(np.select([t & th, t, th], ["ambas", "solo_t", "solo_th"], "ninguna"), index=pares.index)


def tramo_fraccion(fraccion: pd.Series) -> pd.Series:
    """Tramo de `fraccion_max_par`: `0`, `≤0,5`, `>0,5` o `NA`."""
    valores = fraccion.astype(float)
    tramo = np.select([valores.isna(), valores == 0, valores <= cte.UMBRAL_FRACCION_IMPUTADA],
                      ["NA", "0", "≤0,5"], ">0,5")
    return pd.Series(tramo, index=fraccion.index)


@va.solo_train
def tasa_por_imputacion(pares: pd.DataFrame, objetivo_modelado: str) -> pd.DataFrame:
    """Tasa observada del evento (salida en permanencia, entrada en entrada) por era × punta imputada y por era ×
    tramo de fracción, sin ponderar y con `peso_normalizado_trimestre`."""
    pobre_t = pares["pobre_t"].astype("boolean")
    poblacion = pares[(pobre_t == (objetivo_modelado == "permanencia")).fillna(False).to_numpy(bool)
                      & pares["pobre_th"].notna().to_numpy(bool)].copy()
    pobre_th = poblacion["pobre_th"].astype(bool)
    poblacion["evento"] = (~pobre_th if objetivo_modelado == "permanencia" else pobre_th).astype(float)
    poblacion["punta"] = punta_imputada(poblacion)
    poblacion["tramo"] = tramo_fraccion(poblacion["fraccion_max_par"])
    poblacion["peso"] = poblacion["peso_normalizado_trimestre"].astype(float)
    filas = []
    for corte, columna in (("punta", "punta"), ("tramo_fraccion", "tramo")):
        for (era, valor), g in poblacion.groupby(["era", columna], observed=True):
            peso = g["peso"].to_numpy(float)
            filas.append({"objetivo_modelado": objetivo_modelado, "evento": "salida" if objetivo_modelado ==
                          "permanencia" else "entrada", "era": era, "corte": corte, "valor": valor, "n": len(g),
                          "tasa_sin_ponderar": float(g["evento"].mean()),
                          "tasa_ponderada": float(np.sum(peso * g["evento"]) / peso.sum()) if peso.sum() > 0
                          else float("nan")})
    return pd.DataFrame(filas)
