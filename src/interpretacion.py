"""Bloque E: SHAP de los GB (TreeSHAP nativo de LightGBM) por semilla y promediado,
importancia por variable y bloque, dependencia por banda de posición, estabilidad
(ρ, Jaccard del top-10) y perfiles del decil de mayor riesgo."""
from __future__ import annotations

from itertools import combinations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr

import modelos as mo
import validacion as va

ESCALA = {"trayectoria": "variacion_simetrica", "entrada": "log_odds", "permanencia": "log_odds"}
TOLERANCIA_ADITIVIDAD = 1e-6
# Umbrales preregistrados del experimento de no respuesta (`decisiones.md`); se reusan sin cambios
# en las lecturas descriptivas de estabilidad entre folds y entre semillas.
UMBRAL_RHO = 0.8
UMBRAL_JACCARD = 0.6
TOP_K = 10
BLOQUES_DIRECCION = ["laboral", "vivienda", "posicion", "composicion"]
BORDES_POSICION = [-np.inf, 0.5, 1.0, 1.5, 2.0, np.inf]
ETIQUETAS_POSICION = ["<0,5", "0,5-1", "1-1,5", "1,5-2", ">=2"]
N_CHICO_BANDA = 1000
N_MINIMO_CELDA = 100
MAX_NIVELES_POR_NIVEL = 5
CUANTILES_TRAMO = [0.2, 0.4, 0.6, 0.8]
SIN_DATO = "NA"
VARIABLES_PERFIL = ["era", "situacion_laboral_t", "condicion_actividad_jefe_t", "nivel_ed_jefe_bucket_t",
                    "tipologia_perceptores_t"]


class AditividadError(RuntimeError):
    """Las contribuciones SHAP no suman la predicción cruda del booster."""


def contribuciones(booster: lgb.Booster, x: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """SHAP (`pred_contrib`) de `booster` sobre `x` en escala cruda y el sesgo por fila.
    `AditividadError` si Σ SHAP + sesgo difiere de la predicción cruda en más de `TOLERANCIA_ADITIVIDAD`."""
    matriz = booster.predict(x, pred_contrib=True)
    cruda = booster.predict(x, raw_score=True)
    desvio = np.abs(matriz.sum(axis=1) - cruda)
    if desvio.max(initial=0.0) > TOLERANCIA_ADITIVIDAD:
        raise AditividadError(f"aditividad: max |Σ SHAP + sesgo − cruda| = {desvio.max():.2e}")
    return pd.DataFrame(matriz[:, :-1], columns=x.columns, index=x.index), matriz[:, -1]


def shap_semillas(boosters: list[lgb.Booster], x: pd.DataFrame) -> dict:
    """SHAP promedio de las semillas (`promedio`, `sesgo`), |SHAP| medio por semilla
    (`importancia_semilla`, semillas × variables) y predicción cruda por semilla (`cruda`)."""
    suma, sesgo, importancias, crudas = None, 0.0, [], []
    for booster in boosters:
        valores, base = contribuciones(booster, x)
        importancias.append(valores.abs().mean())
        crudas.append(valores.to_numpy().sum(axis=1) + base)
        suma = valores if suma is None else suma + valores
        sesgo = sesgo + base
    k = len(boosters)
    return {"promedio": suma / k, "sesgo": sesgo / k, "cruda": np.vstack(crudas),
            "importancia_semilla": pd.DataFrame(importancias).reset_index(drop=True)}


def desvio_logodds(crudas: np.ndarray) -> dict:
    """|logit(media de p) − media de logit(p)| entre semillas (filas = semillas): mediana y máximo."""
    desvio = np.abs(logit(expit(crudas).mean(axis=0)) - crudas.mean(axis=0))
    return {"desvio_mediana": float(np.median(desvio)), "desvio_p99": float(np.quantile(desvio, 0.99)),
            "desvio_max": float(desvio.max())}


def bloques_shap(columnas: list[str], h: int) -> dict[str, list[str]]:
    """Partición de `columnas` en los bloques de `bloques_principal(h)` más `ampliada` y `geografia`.
    `ValueError` si alguna columna queda sin bloque."""
    bloques = {b: [c for c in cols if c in columnas] for b, cols in mo.bloques_principal(h).items()}
    bloques["ampliada"] = [c for c in mo.COLUMNAS_AMPLIADAS_X if c in columnas]
    bloques["geografia"] = [c for c in ("region_t", "aglomerado_t") if c in columnas]
    asignadas = [c for cols in bloques.values() for c in cols]
    sin_bloque = sorted(set(columnas) - set(asignadas))
    if sin_bloque or len(asignadas) != len(set(asignadas)):
        raise ValueError(f"columnas sin bloque o repetidas: {sin_bloque}")
    return {b: cols for b, cols in bloques.items() if cols}


def suma_por_bloque(shap: pd.DataFrame, bloques: dict[str, list[str]]) -> pd.DataFrame:
    """Σ SHAP con signo de cada bloque, por fila."""
    return pd.DataFrame({b: shap[cols].sum(axis=1) for b, cols in bloques.items()}, index=shap.index)


def _por_grupo(tabla: pd.DataFrame, grupos: pd.Series | None, funcion) -> pd.DataFrame:
    partes = [funcion(tabla).assign(grupo="total")]
    if grupos is not None:
        for nombre, indice in tabla.groupby(grupos.reindex(tabla.index).to_numpy(), observed=True).groups.items():
            partes.append(funcion(tabla.loc[indice]).assign(grupo=str(nombre)))
    return pd.concat(partes, ignore_index=True)


def importancia_variables(shap: pd.DataFrame, grupos: pd.Series | None = None) -> pd.DataFrame:
    """|SHAP| medio, SHAP medio y n por variable, en total y por cada valor de `grupos`."""
    def resumen(t: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"variable": t.columns, "abs_media": t.abs().mean().to_numpy(),
                             "media": t.mean().to_numpy(), "n": len(t)})
    return _por_grupo(shap, grupos, resumen)


def importancia_bloques(shap: pd.DataFrame, bloques: dict[str, list[str]],
                        grupos: pd.Series | None = None) -> pd.DataFrame:
    """Por bloque: media de |Σ SHAP| (principal), suma de las medias de |SHAP| (complemento) y Σ media con signo."""
    sumas = suma_por_bloque(shap, bloques)

    def resumen(t: pd.DataFrame) -> pd.DataFrame:
        s = sumas.loc[t.index]
        abs_var = t.abs().mean()
        return pd.DataFrame({"bloque": list(bloques), "abs_suma_media": s.abs().mean().to_numpy(),
                             "suma_abs_medias": [float(abs_var[cols].sum()) for cols in bloques.values()],
                             "media": s.mean().to_numpy(), "n_variables": [len(c) for c in bloques.values()],
                             "n": len(t)})
    return _por_grupo(shap, grupos, resumen)


def banda_posicion(ratio: pd.Series) -> pd.Series:
    """Banda de `ratio_linea_pobreza_t` (`ETIQUETAS_POSICION`; `SIN_DATO` si falta)."""
    bandas = pd.cut(ratio.astype(float), BORDES_POSICION, labels=ETIQUETAS_POSICION, right=False)
    return bandas.astype("object").where(bandas.notna(), SIN_DATO)


def n_por_banda(bandas: pd.Series) -> pd.DataFrame:
    """N por banda de posición, con la marca `n_chico` (< `N_CHICO_BANDA`)."""
    conteo = bandas.value_counts().reindex([*ETIQUETAS_POSICION, SIN_DATO], fill_value=0)
    return pd.DataFrame({"banda": conteo.index, "n": conteo.to_numpy(), "n_chico": conteo.to_numpy() < N_CHICO_BANDA})


def tramos_valor(serie_train: pd.Series) -> dict:
    """Regla de tramos: por nivel si hay ≤ `MAX_NIVELES_POR_NIVEL` valores distintos (o es categórica);
    si no, quintiles del train con los bordes repetidos unificados (`bordes_unificados` los cuenta)."""
    valores = serie_train.dropna()
    categorica = isinstance(serie_train.dtype, pd.CategoricalDtype) or serie_train.dtype == object
    n_distintos = int(valores.nunique())
    if categorica or n_distintos <= MAX_NIVELES_POR_NIVEL:
        return {"tipo": "nivel", "n_distintos": n_distintos, "bordes": None, "bordes_unificados": 0,
                "categorica_mas_de_5": bool(categorica and n_distintos > MAX_NIVELES_POR_NIVEL)}
    cortes = np.quantile(valores.astype(float), CUANTILES_TRAMO)
    unicos = np.unique(cortes)
    return {"tipo": "quintil", "n_distintos": n_distintos, "bordes": [float(c) for c in unicos],
            "bordes_unificados": int(len(cortes) - len(unicos)), "categorica_mas_de_5": False}


def asignar_tramo(serie: pd.Series, regla: dict) -> pd.Series:
    """Etiqueta de tramo de cada valor según `regla` (`tramos_valor`); `SIN_DATO` si falta."""
    if regla["tipo"] == "nivel":
        etiquetas = serie.astype("object").map(lambda v: SIN_DATO if pd.isna(v) else str(v))
        return etiquetas
    bordes = [-np.inf, *regla["bordes"], np.inf]
    nombres = [f"q{i + 1}[{_fmt(bordes[i])},{_fmt(bordes[i + 1])})" for i in range(len(bordes) - 1)]
    tramo = pd.cut(serie.astype(float), bordes, labels=nombres, right=False)
    return tramo.astype("object").where(tramo.notna(), SIN_DATO)


def _fmt(valor: float) -> str:
    return "-inf" if valor == -np.inf else ("inf" if valor == np.inf else f"{valor:.4g}")


def dependencia(shap: pd.DataFrame, x: pd.DataFrame, variables: list[str], reglas: dict[str, dict],
                bandas: pd.Series) -> pd.DataFrame:
    """SHAP medio, desvío y n por variable × tramo de valor × banda de posición (y `todas`),
    con `graficable` = n ≥ `N_MINIMO_CELDA`."""
    partes = []
    for variable in variables:
        tramo = asignar_tramo(x[variable], reglas[variable])
        datos = pd.DataFrame({"tramo": tramo.to_numpy(), "banda": bandas.to_numpy(),
                              "shap": shap[variable].to_numpy()})
        por_banda = datos.groupby(["tramo", "banda"]).agg(n=("shap", "size"), shap_media=("shap", "mean"),
                                                          shap_desvio=("shap", "std")).reset_index()
        todas = datos.groupby("tramo").agg(n=("shap", "size"), shap_media=("shap", "mean"),
                                           shap_desvio=("shap", "std")).reset_index().assign(banda="todas")
        partes.append(pd.concat([por_banda, todas], ignore_index=True).assign(variable=variable,
                                                                             tipo_tramo=reglas[variable]["tipo"]))
    tabla = pd.concat(partes, ignore_index=True)
    tabla["graficable"] = tabla["n"] >= N_MINIMO_CELDA
    return tabla


def cambios_signo(tabla_dependencia: pd.DataFrame) -> pd.DataFrame:
    """Por variable × tramo: si el SHAP medio cambia de signo entre bandas de posición con n ≥ `N_MINIMO_CELDA`."""
    datos = tabla_dependencia[(tabla_dependencia["banda"] != "todas") & (tabla_dependencia["banda"] != SIN_DATO)
                              & tabla_dependencia["graficable"]]
    claves = [c for c in ("objetivo_modelado", "h", "variable", "tramo") if c in datos.columns]
    resumen = datos.groupby(claves).agg(n_bandas=("banda", "size"), shap_min=("shap_media", "min"),
                                        shap_max=("shap_media", "max")).reset_index()
    resumen["cambia_signo"] = (resumen["shap_min"] < 0) & (resumen["shap_max"] > 0)
    return resumen


def _top(importancia: pd.Series, k: int) -> set:
    # Empates de importancia resueltos por nombre, para que el top-k no dependa del orden de las columnas.
    ordenada = pd.DataFrame({"variable": importancia.index.astype(str), "valor": importancia.to_numpy()})
    ordenada = ordenada.sort_values(["valor", "variable"], ascending=[False, True])
    return set(ordenada["variable"].head(k))


def rho_jaccard(a: pd.Series, b: pd.Series, k: int = TOP_K) -> dict:
    """Spearman ρ y Jaccard del top-`k` entre dos importancias (|SHAP| medio por variable), sobre las comunes."""
    comunes = a.index.intersection(b.index)
    a, b = a[comunes].astype(float), b[comunes].astype(float)
    rho = float(spearmanr(a.to_numpy(), b.to_numpy()).statistic) if len(comunes) > 2 else np.nan
    top_a, top_b = _top(a, k), _top(b, k)
    jaccard = len(top_a & top_b) / len(top_a | top_b) if top_a | top_b else np.nan
    return {"rho": rho, "jaccard_top10": jaccard, "n_variables": len(comunes),
            "cumple": bool(rho >= UMBRAL_RHO and jaccard >= UMBRAL_JACCARD)}


def pares_estabilidad(importancias: dict, k: int = TOP_K) -> pd.DataFrame:
    """ρ, Jaccard y `cumple` para todos los pares de `importancias` (etiqueta -> Series por variable)."""
    filas = [{"a": a, "b": b, **rho_jaccard(importancias[a], importancias[b], k)}
             for a, b in combinations(list(importancias), 2)]
    return pd.DataFrame(filas)


def perfil_bloques(sumas_bloque: pd.DataFrame, en_riesgo: np.ndarray) -> pd.DataFrame:
    """Perfil (c): Σ SHAP medio por bloque en el grupo de riesgo, en la población y su diferencia."""
    riesgo, poblacion = sumas_bloque[en_riesgo].mean(), sumas_bloque.mean()
    return pd.DataFrame({"bloque": sumas_bloque.columns, "media_riesgo": riesgo.to_numpy(),
                         "media_poblacion": poblacion.to_numpy(), "diferencia": (riesgo - poblacion).to_numpy(),
                         "n_riesgo": int(np.sum(en_riesgo)), "n_poblacion": len(sumas_bloque)})


def perfil_composicion(datos: pd.DataFrame, en_riesgo: np.ndarray, variables: list[str] = VARIABLES_PERFIL
                       ) -> pd.DataFrame:
    """Perfil (a): proporción de cada nivel en el grupo de riesgo y en la población, diferencia en pp y razón."""
    partes = []
    for variable in variables:
        valores = datos[variable].astype("object").map(lambda v: SIN_DATO if pd.isna(v) else str(v))
        tabla = pd.concat([valores[en_riesgo].value_counts(normalize=True).rename("prop_riesgo"),
                           valores.value_counts(normalize=True).rename("prop_poblacion")], axis=1).fillna(0.0)
        tabla = tabla.rename_axis("nivel").reset_index().assign(variable=variable)
        tabla["diferencia_pp"] = 100 * (tabla["prop_riesgo"] - tabla["prop_poblacion"])
        tabla["razon"] = tabla["prop_riesgo"] / tabla["prop_poblacion"].where(tabla["prop_poblacion"] > 0)
        partes.append(tabla)
    return pd.concat(partes, ignore_index=True)


def muestra_estratificada(estratos: pd.Series, n: int, semilla: int) -> pd.Index:
    """Índices de una muestra de `n` filas sin reposición, asignada proporcional a `estratos`
    (restos mayores) y al azar dentro de cada estrato con `semilla`. Todo si hay ≤ `n` filas."""
    if len(estratos) <= n:
        return estratos.index
    rng = np.random.default_rng(semilla)
    tamanos = estratos.value_counts().sort_index()
    cuota = tamanos / tamanos.sum() * n
    asignado = np.floor(cuota).astype(int)
    faltan = n - int(asignado.sum())
    asignado[(cuota - asignado).sort_values(ascending=False, kind="stable").index[:faltan]] += 1
    elegidos = []
    for estrato, cantidad in asignado.items():
        indices = estratos.index[estratos.to_numpy() == estrato]
        elegidos.extend(rng.choice(indices, size=int(cantidad), replace=False))
    return pd.Index(sorted(elegidos))


@va.solo_train
def x_gb(pares: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """X de LightGBM (`modelos.preparar_x_gb`) para filas de train; falla con holdout."""
    return mo.preparar_x_gb(pares, columnas)
