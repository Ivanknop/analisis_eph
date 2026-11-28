"""Técnicas del bloque A' (Fase D): árbol, kNN, random forest, XGBoost, EBM, perceptrón,
GB cuantílico y GB con decaimiento temporal, sobre X_PRINCIPAL; grillas, selección en la
validación interna, cuantiles por decil, métricas de alerta y medición de costo."""
from __future__ import annotations

import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import constantes as cte
import modelos as mo
import validacion as va

TECNICAS_NUEVAS = ["arbol_decision", "knn", "random_forest", "xgboost", "ebm", "perceptron", "gb_cuantilico",
                   "gb_decaimiento"]
ENTRADA = {"arbol_decision": "arbol", "random_forest": "arbol", "knn": "lineal", "perceptron": "lineal",
           "xgboost": "gb", "ebm": "gb", "gb_cuantilico": "gb", "gb_decaimiento": "gb"}
# Eligen iteraciones (o épocas) por fold en la validación interna; el resto ajusta directo sobre el train.
CON_ITERACIONES = {"xgboost", "perceptron", "gb_cuantilico", "gb_decaimiento"}
SIN_PESO_DE_MUESTRA = {"knn"}
K_TECNICA = {"arbol_decision": 1, "knn": 1, "ebm": 1, "random_forest": 3, "xgboost": 3, "perceptron": 3,
             "gb_cuantilico": 3, "gb_decaimiento": 5}
SOLO_ULTIMOS_FOLDS = {"knn", "xgboost", "ebm", "perceptron"}
CUANTILES = (0.1, 0.5, 0.9)
VIDAS_MEDIAS = (2.0, 4.0, 8.0, None)

ARBOLES_POR_SEMILLA = 100
MAX_FILAS_POR_ARBOL = 100_000
SUBMUESTRA_KNN = 100_000
BOLSAS_EBM = 8
PARAMETROS_XGB_FIJOS = {"tree_method": "hist", "learning_rate": 0.05, "subsample": 0.8, "reg_lambda": 1.0}
LOTE_PERCEPTRON = 1024
MAX_EPOCAS_PERCEPTRON = 60
PACIENCIA_PERCEPTRON = 5
# El log loss queda en NA con alguna probabilidad exactamente 0 o 1 (`validacion.metricas_clasificacion`),
# y en float32 una probabilidad a menos de ~3e-8 de 1 se redondea a 1. Las técnicas que predicen una
# frecuencia (hoja pura, vecinos todos de una clase) se recortan más: sin eso un solo error cuesta ~14.
RECORTE_PROBABILIDAD = 1e-6
RECORTE_FRECUENCIA = 1e-3
PREDICEN_FRECUENCIA = {"arbol_decision", "random_forest", "knn"}

GRILLAS: dict[str, list[dict]] = {
    "arbol_decision": [{"max_depth": d, "min_samples_leaf": m} for d in (3, 4, 5, 6) for m in (100, 1000)],
    "knn": [{"n_vecinos": k, "ponderacion": p} for k in (25, 100, 400, 1600) for p in ("uniforme", "distancia")],
    "random_forest": [{"max_features": f, "min_samples_leaf": m} for f in (0.2, 0.4) for m in (5, 20, 50, 200)],
    "xgboost": [{"max_depth": d, "min_child_weight": w, "colsample_bytree": c}
                for d in (4, 6) for w in (10, 100) for c in (0.6, 0.9)],
    # Desvío del preregistro por costo (`decisiones.md`): `max_leaves` en el valor por defecto de interpret-core.
    "ebm": [{"interactions": i} for i in (0, 10)],
    "perceptron": [{"capas": c, "alpha": a, "learning_rate_init": lr}
                   for c in ((64,), (128, 64)) for a in (1e-4, 1e-2) for lr in (1e-3, 3e-3)],
    "gb_cuantilico": mo.GRILLA_GB,
}
# Parámetros de cada grilla en orden, para marcar la elegida en un borde (solo los de 3 o más valores:
# con 2 valores cualquier elección es un extremo).
PARAMETROS_ORDENADOS = {"arbol_decision": ("max_depth", "min_samples_leaf"), "knn": ("n_vecinos",),
                        "random_forest": ("max_features", "min_samples_leaf"),
                        "xgboost": ("max_depth", "min_child_weight", "colsample_bytree"),
                        "ebm": ("interactions",), "perceptron": ("alpha", "learning_rate_init"),
                        "gb_cuantilico": ("num_leaves", "min_data_in_leaf", "feature_fraction"),
                        "gb_decaimiento": ("vida_media",)}
SEMILLAS_POR_K = {1: (), 3: mo.SEMILLAS_BLOQUE_D[:3], 5: mo.SEMILLAS_X_PRINCIPAL}


def semillas_tecnica(tecnica: str) -> tuple:
    """Semillas de los folds de `tecnica` según `K_TECNICA` (K = 1: la semilla por defecto)."""
    return SEMILLAS_POR_K[K_TECNICA[tecnica]]


def grilla_tecnica(tecnica: str, objetivo_modelado: str, h: int) -> list[dict]:
    """Grilla de selección de `tecnica` para (objetivo, h): `GRILLAS`, × cuantiles en el
    cuantílico, y las vidas medias sobre `HIPERPARAMETROS_GB` en el decaimiento."""
    if tecnica == "gb_decaimiento":
        return [{**mo.HIPERPARAMETROS_GB[(objetivo_modelado, h)], "vida_media": v} for v in VIDAS_MEDIAS]
    if tecnica == "gb_cuantilico":
        return [{**g, "cuantil": q} for q in CUANTILES for g in GRILLAS[tecnica]]
    return list(GRILLAS[tecnica])


# Elección de la etapa de grilla del 09b (validación interna de los 6 últimos folds, 2026-11-14), por
# (técnica, objetivo, h). Decaimiento con ∞ elegido (entrada y permanencia h=4): vida media 4, la que corrió
# en los folds como lectura descriptiva (preregistro).
HIPERPARAMETROS_TECNICA: dict[tuple[str, str, int], dict] = {
    ('arbol_decision', 'entrada', 1): {'max_depth': 6, 'min_samples_leaf': 100},
    ('arbol_decision', 'entrada', 4): {'max_depth': 6, 'min_samples_leaf': 100},
    ('arbol_decision', 'permanencia', 1): {'max_depth': 6, 'min_samples_leaf': 1000},
    ('arbol_decision', 'permanencia', 4): {'max_depth': 6, 'min_samples_leaf': 100},
    ('arbol_decision', 'trayectoria', 1): {'max_depth': 6, 'min_samples_leaf': 100},
    ('arbol_decision', 'trayectoria', 4): {'max_depth': 6, 'min_samples_leaf': 100},
    ('ebm', 'entrada', 1): {'interactions': 10},
    ('ebm', 'entrada', 4): {'interactions': 10},
    ('ebm', 'permanencia', 1): {'interactions': 10},
    ('ebm', 'permanencia', 4): {'interactions': 10},
    ('ebm', 'trayectoria', 1): {'interactions': 10},
    ('ebm', 'trayectoria', 4): {'interactions': 0},
    ('gb_decaimiento', 'entrada', 1): {'num_leaves': 15, 'min_data_in_leaf': 1000, 'feature_fraction': 0.6, 'vida_media': 8.0},
    ('gb_decaimiento', 'entrada', 4): {'num_leaves': 15, 'min_data_in_leaf': 1000, 'feature_fraction': 0.6, 'vida_media': 4.0},
    ('gb_decaimiento', 'permanencia', 1): {'num_leaves': 15, 'min_data_in_leaf': 100, 'feature_fraction': 0.9, 'vida_media': 8.0},
    ('gb_decaimiento', 'permanencia', 4): {'num_leaves': 15, 'min_data_in_leaf': 100, 'feature_fraction': 0.6, 'vida_media': 4.0},
    ('gb_decaimiento', 'trayectoria', 1): {'num_leaves': 63, 'min_data_in_leaf': 100, 'feature_fraction': 0.9, 'vida_media': 8.0},
    ('gb_decaimiento', 'trayectoria', 4): {'num_leaves': 15, 'min_data_in_leaf': 100, 'feature_fraction': 0.6, 'vida_media': 2.0},
    ('knn', 'entrada', 1): {'n_vecinos': 100, 'ponderacion': 'distancia'},
    ('knn', 'entrada', 4): {'n_vecinos': 100, 'ponderacion': 'distancia'},
    ('knn', 'permanencia', 1): {'n_vecinos': 100, 'ponderacion': 'distancia'},
    ('knn', 'permanencia', 4): {'n_vecinos': 100, 'ponderacion': 'distancia'},
    ('knn', 'trayectoria', 1): {'n_vecinos': 100, 'ponderacion': 'distancia'},
    ('knn', 'trayectoria', 4): {'n_vecinos': 100, 'ponderacion': 'distancia'},
    ('perceptron', 'entrada', 1): {'capas': (128, 64), 'alpha': 0.01, 'learning_rate_init': 0.003},
    ('perceptron', 'entrada', 4): {'capas': (128, 64), 'alpha': 0.01, 'learning_rate_init': 0.001},
    ('perceptron', 'permanencia', 1): {'capas': (128, 64), 'alpha': 0.01, 'learning_rate_init': 0.003},
    ('perceptron', 'permanencia', 4): {'capas': (128, 64), 'alpha': 0.0001, 'learning_rate_init': 0.003},
    ('perceptron', 'trayectoria', 1): {'capas': (128, 64), 'alpha': 0.0001, 'learning_rate_init': 0.003},
    ('perceptron', 'trayectoria', 4): {'capas': (128, 64), 'alpha': 0.0001, 'learning_rate_init': 0.003},
    ('random_forest', 'entrada', 1): {'max_features': 0.2, 'min_samples_leaf': 20},
    ('random_forest', 'entrada', 4): {'max_features': 0.2, 'min_samples_leaf': 20},
    ('random_forest', 'permanencia', 1): {'max_features': 0.2, 'min_samples_leaf': 20},
    ('random_forest', 'permanencia', 4): {'max_features': 0.4, 'min_samples_leaf': 50},
    ('random_forest', 'trayectoria', 1): {'max_features': 0.2, 'min_samples_leaf': 5},
    ('random_forest', 'trayectoria', 4): {'max_features': 0.2, 'min_samples_leaf': 5},
    ('xgboost', 'entrada', 1): {'max_depth': 6, 'min_child_weight': 100, 'colsample_bytree': 0.6},
    ('xgboost', 'entrada', 4): {'max_depth': 6, 'min_child_weight': 10, 'colsample_bytree': 0.6},
    ('xgboost', 'permanencia', 1): {'max_depth': 4, 'min_child_weight': 10, 'colsample_bytree': 0.6},
    ('xgboost', 'permanencia', 4): {'max_depth': 4, 'min_child_weight': 10, 'colsample_bytree': 0.9},
    ('xgboost', 'trayectoria', 1): {'max_depth': 6, 'min_child_weight': 100, 'colsample_bytree': 0.9},
    ('xgboost', 'trayectoria', 4): {'max_depth': 4, 'min_child_weight': 100, 'colsample_bytree': 0.9},
}
# El cuantílico elige una combinación por cuantil (trayectoria, h, cuantil).
HIPERPARAMETROS_CUANTILICO: dict[tuple[str, int, float], dict] = {
    ('trayectoria', 1, 0.1): {'num_leaves': 63, 'min_data_in_leaf': 1000, 'feature_fraction': 0.9, 'cuantil': 0.1},
    ('trayectoria', 1, 0.5): {'num_leaves': 63, 'min_data_in_leaf': 100, 'feature_fraction': 0.6, 'cuantil': 0.5},
    ('trayectoria', 1, 0.9): {'num_leaves': 63, 'min_data_in_leaf': 100, 'feature_fraction': 0.6, 'cuantil': 0.9},
    ('trayectoria', 4, 0.1): {'num_leaves': 15, 'min_data_in_leaf': 1000, 'feature_fraction': 0.9, 'cuantil': 0.1},
    ('trayectoria', 4, 0.5): {'num_leaves': 15, 'min_data_in_leaf': 100, 'feature_fraction': 0.9, 'cuantil': 0.5},
    ('trayectoria', 4, 0.9): {'num_leaves': 63, 'min_data_in_leaf': 100, 'feature_fraction': 0.6, 'cuantil': 0.9},
}


def preparar_x_arbol(pares: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """X para los árboles de sklearn: numéricas en float32 con NA y categóricas en
    one-hot con los niveles fijos de `modelos.NIVELES_CATEGORICOS` (NA = todo 0)."""
    x = mo.preparar_x_gb(pares, columnas)
    categoricas = [c for c in columnas if c in mo.NIVELES_CATEGORICOS]
    return pd.get_dummies(x, columns=categoricas, prefix_sep="==", dtype="float32").astype("float32")


def peso_decaimiento(pares: pd.DataFrame, vida_media: float | None) -> pd.Series:
    """`0,5^(años / vida_media)`, con años desde el trimestre de origen del par hasta el
    último trimestre de origen de `pares`; 1 si `vida_media` es `None` (∞)."""
    if vida_media is None:
        return pd.Series(1.0, index=pares.index)
    origen = va.indice_trimestre(pares["ANO4_t"], pares["TRIMESTRE_t"])
    return pd.Series(np.power(0.5, (origen.max() - origen) / 4 / vida_media), index=pares.index)


def submuestra_knn(n: int, n_submuestra: int | None, semilla: int) -> np.ndarray:
    """Posiciones (ordenadas) de la submuestra al azar del train para kNN; todas si
    `n_submuestra` es `None` o no es menor que `n`."""
    if n_submuestra is None or n_submuestra >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(semilla).choice(n, n_submuestra, replace=False))


def pinball(y: np.ndarray, prediccion: np.ndarray, cuantil: float) -> float:
    """Pinball loss media del `cuantil` predicho."""
    error = np.asarray(y, dtype=float) - np.asarray(prediccion, dtype=float)
    return float(np.mean(np.maximum(cuantil * error, (cuantil - 1) * error)))


def _perdida(y: pd.Series, prediccion: np.ndarray, objetivo_modelado: str, hiper: dict) -> float:
    if "cuantil" in hiper:
        return pinball(y.to_numpy(dtype=float), prediccion, hiper["cuantil"])
    return mo.perdida(y, prediccion, objetivo_modelado)


def _semillas(configuracion: mo.Configuracion) -> tuple:
    return configuracion.semillas or (None,)


def _entero(semilla: int | None) -> int:
    return mo.SEMILLA if semilla is None else int(semilla)


def _parametros_lgb(hiper: dict, semilla: int | None) -> dict:
    """Hiperparámetros para `modelos.parada_temprana_gb` / `ajustar_gb_final`: los de LightGBM
    de `hiper`, la semilla y, con `cuantil`, el objetivo cuantílico."""
    parametros = {k: v for k, v in hiper.items() if k not in ("cuantil", "vida_media")}
    if "cuantil" in hiper:
        parametros.update(objective="quantile", alpha=hiper["cuantil"], metric="quantile")
    return {**parametros, **mo.parametros_semilla(semilla)}


def _parametros_xgb(objetivo_modelado: str, hiper: dict, semilla: int | None) -> dict:
    clasificacion = va.es_clasificacion(objetivo_modelado)
    return {**PARAMETROS_XGB_FIJOS, "nthread": mo.HILOS, "seed": _entero(semilla),
            "objective": "binary:logistic" if clasificacion else "reg:squarederror",
            "eval_metric": "logloss" if clasificacion else "rmse", **hiper}


def _dmatrix(x: pd.DataFrame, y: pd.Series | None = None, peso: pd.Series | None = None):
    import xgboost as xgb

    return xgb.DMatrix(x, label=None if y is None else y.to_numpy(dtype=float),
                       weight=None if peso is None else peso.to_numpy(dtype=float), enable_categorical=True)


def _perceptron(objetivo_modelado: str, hiper: dict, semilla: int | None):
    clase = MLPClassifier if va.es_clasificacion(objetivo_modelado) else MLPRegressor
    return clase(hidden_layer_sizes=tuple(hiper["capas"]), alpha=hiper["alpha"],
                 learning_rate_init=hiper["learning_rate_init"], batch_size=LOTE_PERCEPTRON, solver="adam",
                 random_state=_entero(semilla))


def _epoca_perceptron(estimador, x: np.ndarray, y: np.ndarray, peso: np.ndarray, objetivo_modelado: str) -> None:
    if va.es_clasificacion(objetivo_modelado):
        estimador.partial_fit(x, y.astype(int), classes=[0, 1], sample_weight=peso)
    else:
        estimador.partial_fit(x, y, sample_weight=peso)


def _vecinos(x: np.ndarray, y: np.ndarray, hiper: dict, semilla: int | None) -> dict:
    posiciones = submuestra_knn(len(x), hiper.get("n_submuestra", SUBMUESTRA_KNN), _entero(semilla))
    indice = NearestNeighbors(algorithm="brute", n_jobs=mo.HILOS).fit(x[posiciones])
    return {"indice": indice, "y": y[posiciones]}


def _predecir_vecinos(distancias: np.ndarray, y_vecinos: np.ndarray, hiper: dict) -> np.ndarray:
    k = min(hiper["n_vecinos"], y_vecinos.shape[1])
    if hiper["ponderacion"] == "uniforme":
        return y_vecinos[:, :k].mean(axis=1)
    peso = 1.0 / (distancias[:, :k] + 1e-9)
    return (peso * y_vecinos[:, :k]).sum(axis=1) / peso.sum(axis=1)


def _ajustar_uno(tecnica: str, x, y: pd.Series, peso: pd.Series, objetivo_modelado: str, hiper: dict,
                 semilla: int | None, iteraciones: int | None = None):
    clasificacion = va.es_clasificacion(objetivo_modelado)
    yv, wv = y.to_numpy(dtype=float), peso.to_numpy(dtype=float)
    objetivo = yv.astype(int) if clasificacion else yv
    if tecnica == "arbol_decision":
        clase = DecisionTreeClassifier if clasificacion else DecisionTreeRegressor
        return clase(**hiper, random_state=_entero(semilla)).fit(x, objetivo, sample_weight=wv)
    if tecnica == "random_forest":
        clase = RandomForestClassifier if clasificacion else RandomForestRegressor
        # Tope de filas por árbol, por costo (`decisiones.md`); con trains chicos, el bootstrap completo.
        max_filas = MAX_FILAS_POR_ARBOL if len(x) > MAX_FILAS_POR_ARBOL else None
        return clase(n_estimators=ARBOLES_POR_SEMILLA, max_samples=max_filas, n_jobs=mo.HILOS,
                     random_state=_entero(semilla), **hiper).fit(x, objetivo, sample_weight=wv)
    if tecnica == "knn":
        return _vecinos(x, yv, hiper, semilla)
    if tecnica == "xgboost":
        import xgboost as xgb

        return xgb.train(_parametros_xgb(objetivo_modelado, hiper, semilla), _dmatrix(x, y, peso),
                         num_boost_round=iteraciones)
    if tecnica == "ebm":
        from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor

        clase = ExplainableBoostingClassifier if clasificacion else ExplainableBoostingRegressor
        return clase(outer_bags=BOLSAS_EBM, n_jobs=mo.HILOS, random_state=_entero(semilla),
                     **hiper).fit(x, objetivo, sample_weight=wv)
    if tecnica == "perceptron":
        estimador = _perceptron(objetivo_modelado, hiper, semilla)
        for _ in range(iteraciones):
            _epoca_perceptron(estimador, x, yv, wv, objetivo_modelado)
        return estimador
    if tecnica in ("gb_cuantilico", "gb_decaimiento"):
        return mo.ajustar_gb_final(x, y, peso, objetivo_modelado, _parametros_lgb(hiper, semilla), iteraciones)
    raise ValueError(f"técnica desconocida: {tecnica}")


def _predecir_uno(tecnica: str, estimador, x, objetivo_modelado: str, hiper: dict) -> np.ndarray:
    if tecnica == "knn":
        distancias, posiciones = estimador["indice"].kneighbors(x, n_neighbors=min(hiper["n_vecinos"], len(estimador["y"])))
        return _predecir_vecinos(distancias, estimador["y"][posiciones], hiper)
    if tecnica == "xgboost":
        return estimador.predict(_dmatrix(x))
    if tecnica in ("gb_cuantilico", "gb_decaimiento"):
        return estimador.predict(x)
    if va.es_clasificacion(objetivo_modelado):
        return estimador.predict_proba(x)[:, 1]
    return estimador.predict(x)


def _validar_uno(tecnica: str, x_es, y_es: pd.Series, peso_es: pd.Series, x_val, y_val: pd.Series,
                 objetivo_modelado: str, hiper: dict, semilla: int | None, cache: dict | None = None
                 ) -> tuple[float, int | None]:
    """Pérdida en la validación interna y, en las técnicas de `CON_ITERACIONES`, la mejor
    iteración (o época). `cache` reusa los vecinos de kNN entre combinaciones de una grilla."""
    if tecnica in ("gb_cuantilico", "gb_decaimiento"):
        mejor, perdida = mo.parada_temprana_gb(x_es, y_es, peso_es, x_val, y_val, objetivo_modelado,
                                               _parametros_lgb(hiper, semilla))
        return perdida, mejor
    if tecnica == "xgboost":
        import xgboost as xgb

        modelo = xgb.train(_parametros_xgb(objetivo_modelado, hiper, semilla), _dmatrix(x_es, y_es, peso_es),
                           num_boost_round=mo.MAX_ITERACIONES_GB, evals=[(_dmatrix(x_val, y_val), "validacion")],
                           early_stopping_rounds=mo.PACIENCIA_GB, verbose_eval=False)
        prediccion = modelo.predict(_dmatrix(x_val), iteration_range=(0, modelo.best_iteration + 1))
        return _perdida(y_val, prediccion, objetivo_modelado, hiper), int(modelo.best_iteration) + 1
    if tecnica == "perceptron":
        estimador = _perceptron(objetivo_modelado, hiper, semilla)
        yv, wv = y_es.to_numpy(dtype=float), peso_es.to_numpy(dtype=float)
        mejor_perdida, mejor_epoca = np.inf, 0
        for epoca in range(1, MAX_EPOCAS_PERCEPTRON + 1):
            try:
                _epoca_perceptron(estimador, x_es, yv, wv, objetivo_modelado)
            except ValueError as error:
                # sklearn corta con "non-finite parameter weights" cuando el ajuste diverge.
                if "non-finite" not in str(error):
                    raise
                return np.nan, None
            perdida = _perdida(y_val, _predecir_uno(tecnica, estimador, x_val, objetivo_modelado, hiper),
                               objetivo_modelado, hiper)
            if not np.isfinite(perdida):
                return np.nan, None
            if perdida < mejor_perdida:
                mejor_perdida, mejor_epoca = perdida, epoca
            elif epoca - mejor_epoca >= PACIENCIA_PERCEPTRON:
                break
        return float(mejor_perdida), mejor_epoca
    if tecnica == "knn" and cache is not None:
        if "vecinos" not in cache:
            estimador = _vecinos(x_es, y_es.to_numpy(dtype=float), hiper, semilla)
            k_max = min(cache.get("k_max", hiper["n_vecinos"]), len(estimador["y"]))
            distancias, posiciones = estimador["indice"].kneighbors(x_val, n_neighbors=k_max)
            cache["vecinos"] = (distancias, estimador["y"][posiciones])
        prediccion = _predecir_vecinos(*cache["vecinos"], hiper)
    else:
        estimador = _ajustar_uno(tecnica, x_es, y_es, peso_es, objetivo_modelado, hiper, semilla)
        prediccion = _predecir_uno(tecnica, estimador, x_val, objetivo_modelado, hiper)
    return _perdida(y_val, _recortar(prediccion, tecnica, objetivo_modelado), objetivo_modelado, hiper), None


def _recortar(prediccion: np.ndarray, tecnica: str, objetivo_modelado: str) -> np.ndarray:
    if not va.es_clasificacion(objetivo_modelado):
        return prediccion
    recorte = RECORTE_FRECUENCIA if tecnica in PREDICEN_FRECUENCIA else RECORTE_PROBABILIDAD
    return np.clip(prediccion, recorte, 1 - recorte)


@va.solo_train
def matrices_tecnica(parte_ajuste: pd.DataFrame, columnas: list[str], tecnica: str,
                     otras: tuple[pd.DataFrame, ...] = ()) -> tuple[object, list, dict | None]:
    """X de `parte_ajuste` y de `otras` en la entrada de `tecnica`, y el preprocesamiento
    del lineal (estimado solo en `parte_ajuste`) si la técnica lo usa."""
    entrada = ENTRADA[tecnica]
    if entrada == "gb":
        return mo.preparar_x_gb(parte_ajuste, columnas), [mo.preparar_x_gb(o, columnas) for o in otras], None
    if entrada == "arbol":
        return preparar_x_arbol(parte_ajuste, columnas), [preparar_x_arbol(o, columnas) for o in otras], None
    tipos = mo.clasificar_columnas_lineal(parte_ajuste, columnas)
    preprocesamiento = va.ajustar_preprocesamiento_lineal(parte_ajuste, tipos["share"], tipos["continua"],
                                                          tipos["binaria"], tipos["categorica"])
    return (_matriz_lineal(preprocesamiento, parte_ajuste), [_matriz_lineal(preprocesamiento, o) for o in otras],
            preprocesamiento)


def _matriz_lineal(preprocesamiento: dict, pares: pd.DataFrame) -> np.ndarray:
    return va.aplicar_preprocesamiento_lineal(preprocesamiento, pares).to_numpy(dtype="float32")


def _peso(train_fold: pd.DataFrame, peso: pd.Series | None, tecnica: str) -> pd.Series:
    if peso is None:
        return pd.Series(1.0, index=train_fold.index)
    peso = peso.astype(float).reindex(train_fold.index)
    if peso.isna().any() or (peso < 0).any():
        raise ValueError("pesos de train faltantes o negativos")
    if tecnica in SIN_PESO_DE_MUESTRA and not np.allclose(peso, 1.0):
        raise ValueError(f"{tecnica} no admite pesos de muestra")
    return peso


@va.solo_train
def ajustar_tecnica(train_fold: pd.DataFrame, configuracion: mo.Configuracion,
                    peso: pd.Series | None = None) -> mo.ModeloAjustado | None:
    """Ajusta una técnica del bloque A' sobre `train_fold`: iteraciones por semilla en la
    validación interna (si la técnica las usa) y reajuste con todo el train. `None` si
    esa validación no es utilizable."""
    tecnica, objetivo, variable = configuracion.tecnica, configuracion.objetivo_modelado, configuracion.variable
    columnas, hiper = list(configuracion.columnas), dict(configuracion.hiperparametros)
    y, peso = mo._y(train_fold, objetivo, variable), _peso(train_fold, peso, tecnica)
    info = {"n_final": len(train_fold)}
    t0 = time.time()
    iteraciones: dict = {}
    if tecnica in CON_ITERACIONES:
        mascara_es, mascara_val, anio_validacion = mo.particion_validacion_interna(train_fold, variable)
        info.update(anio_validacion=anio_validacion, n_es=int(mascara_es.sum()), n_validacion=int(mascara_val.sum()))
        if not mo.validacion_utilizable(train_fold, mascara_es, mascara_val):
            return None
        parte_es = train_fold[mascara_es]
        x_es, (x_val,), _ = matrices_tecnica(parte_es, columnas, tecnica, (train_fold[mascara_val],))
        peso_es = peso[mascara_es] * peso_decaimiento(parte_es, hiper.get("vida_media"))
        registros = []
        for semilla in _semillas(configuracion):
            perdida, mejor = _validar_uno(tecnica, x_es, y[mascara_es], peso_es, x_val, y[mascara_val], objetivo,
                                          hiper, semilla)
            if mejor is None:
                raise FloatingPointError(f"{tecnica}: el ajuste diverge en la validación interna (semilla {semilla})")
            # Las épocas del perceptrón no se reescalan: cada época ya recorre todas las filas del reajuste.
            iteraciones[semilla] = mejor if tecnica == "perceptron" else mo.iteraciones_reajuste(
                mejor, info["n_es"], info["n_final"])
            registros.append({"semilla": semilla, "mejor_iteracion": mejor, "n_iteraciones_final": iteraciones[semilla],
                              "perdida_validacion": perdida})
        info.update(mejor_iteracion=float(np.mean([r["mejor_iteracion"] for r in registros])),
                    n_iteraciones_final=float(np.mean([r["n_iteraciones_final"] for r in registros])),
                    perdida_validacion=float(np.mean([r["perdida_validacion"] for r in registros])),
                    por_semilla=registros, segundos_validacion=time.time() - t0)
        del x_es, x_val
    x, _, preprocesamiento = matrices_tecnica(train_fold, columnas, tecnica)
    peso_final = peso * peso_decaimiento(train_fold, hiper.get("vida_media"))
    estimadores = [_ajustar_uno(tecnica, x, y, peso_final, objetivo, hiper, semilla, iteraciones.get(semilla))
                   for semilla in _semillas(configuracion)]
    info.update(n_columnas_matriz=int(x.shape[1]), segundos=time.time() - t0)
    return mo.ModeloAjustado(tecnica, objetivo, columnas, estimadores, preprocesamiento,
                             {**info, "hiperparametros": hiper})


def predecir_tecnica(modelo: mo.ModeloAjustado, pares: pd.DataFrame) -> pd.Series:
    """Promedio de las predicciones de los estimadores de `modelo` (uno por semilla) sobre
    `pares`; las probabilidades, recortadas (`RECORTE_PROBABILIDAD` / `RECORTE_FRECUENCIA`)."""
    entrada, hiper = ENTRADA[modelo.tecnica], modelo.info["hiperparametros"]
    if entrada == "gb":
        x = mo.preparar_x_gb(pares, modelo.columnas)
    elif entrada == "arbol":
        x = preparar_x_arbol(pares, modelo.columnas)
    else:
        x = _matriz_lineal(modelo.preprocesamiento, pares)
    prediccion = np.mean([_predecir_uno(modelo.tecnica, e, x, modelo.objetivo_modelado, hiper)
                          for e in modelo.estimador], axis=0)
    return pd.Series(_recortar(prediccion, modelo.tecnica, modelo.objetivo_modelado), index=pares.index)


class AvisosConvergencia:
    """Contexto que registra los avisos de convergencia (sklearn y otros `*Convergence*`)
    emitidos adentro: `n` y el primer mensaje en `mensaje`."""

    def __enter__(self) -> "AvisosConvergencia":
        self._contexto = warnings.catch_warnings(record=True)
        self._avisos = self._contexto.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *excepcion) -> None:
        convergencia = [a for a in self._avisos if "onvergence" in a.category.__name__ or "converge" in str(a.message)]
        self._contexto.__exit__(*excepcion)
        self.n = len(convergencia)
        self.mensaje = str(convergencia[0].message)[:200] if convergencia else ""


@va.solo_train
def ajustar_tecnica_con_avisos(train_fold: pd.DataFrame, configuracion: mo.Configuracion,
                               peso: pd.Series | None = None) -> mo.ModeloAjustado | None:
    """`ajustar_tecnica` con los avisos de convergencia en `info` (`avisos_convergencia`, `aviso`)."""
    with AvisosConvergencia() as avisos:
        modelo = ajustar_tecnica(train_fold, configuracion, peso)
    if modelo is not None:
        modelo.info.update(avisos_convergencia=avisos.n, aviso=avisos.mensaje)
    return modelo


for _tecnica in TECNICAS_NUEVAS:
    mo.TECNICAS_EXTRA[_tecnica] = (ajustar_tecnica_con_avisos, predecir_tecnica)


def configuracion_tecnica(tecnica: str, objetivo_modelado: str, h: int, hiper: dict | None = None,
                          semillas: tuple = ()) -> mo.Configuracion:
    """Configuración de `tecnica` con X_PRINCIPAL e `imputacion_excluye`; `hiper` es el de
    `HIPERPARAMETROS_TECNICA` si es `None`. El lineal lleva la penalización del bloque A."""
    if tecnica == "lineal_regularizado":
        hiper, penalizacion = {}, mo.PENALIZACION_LINEAL[(objetivo_modelado, h)]
    else:
        hiper = HIPERPARAMETROS_TECNICA[(tecnica, objetivo_modelado, h)] if hiper is None else hiper
        penalizacion = None
    return mo.Configuracion(objetivo_modelado, "simetrica", h, tecnica, cte.CRITERIO_IMPUTACION_PRINCIPAL,
                            tuple(mo.columnas_x_principal(objetivo_modelado, h)), tuple(sorted(hiper.items())),
                            penalizacion, version_x=mo.X_PRINCIPAL_VERSION[(objetivo_modelado, h)],
                            semillas=tuple(semillas))


def configuracion_referencia(objetivo_modelado: str, h: int) -> mo.Configuracion:
    """GB con X_PRINCIPAL y K = 5 del bloque D (ya escrito): la referencia del bloque A'."""
    return mo.configuracion_bloque_d(objetivo_modelado, h, mo.X_PRINCIPAL_VERSION[(objetivo_modelado, h)],
                                     mo.SEMILLAS_X_PRINCIPAL)


@va.solo_train
def perdida_validacion_fold(train_fold: pd.DataFrame, configuracion: mo.Configuracion,
                            grilla: list[dict]) -> pd.DataFrame:
    """Pérdida en la validación interna de `train_fold` de cada combinación de `grilla`
    (media entre las semillas de `configuracion`), con mejor iteración y segundos."""
    tecnica, objetivo, variable = configuracion.tecnica, configuracion.objetivo_modelado, configuracion.variable
    mascara_es, mascara_val, anio_validacion = mo.particion_validacion_interna(train_fold, variable)
    parte_es = train_fold[mascara_es]
    t0 = time.time()
    x_es, (x_val,), _ = matrices_tecnica(parte_es, list(configuracion.columnas), tecnica, (train_fold[mascara_val],))
    segundos_matrices = time.time() - t0
    y = mo._y(train_fold, objetivo, variable)
    cache = {"k_max": max(g["n_vecinos"] for g in grilla)} if tecnica == "knn" else None
    filas = []
    for indice, hiper in enumerate(grilla):
        t0 = time.time()
        peso_es = peso_decaimiento(parte_es, hiper.get("vida_media"))
        with AvisosConvergencia() as avisos:
            resultados = [_validar_uno(tecnica, x_es, y[mascara_es], peso_es, x_val, y[mascara_val], objetivo, hiper,
                                       semilla, cache) for semilla in _semillas(configuracion)]
        mejores = [m for _, m in resultados if m is not None]
        filas.append({"tecnica": tecnica, "objetivo_modelado": objetivo, "h": configuracion.h,
                      "anio_validacion": anio_validacion, "combinacion": indice, "hiperparametros": str(hiper),
                      "perdida_validacion": float(np.mean([p for p, _ in resultados])),
                      "mejor_iteracion": float(np.mean(mejores)) if mejores else np.nan,
                      "n_es": int(mascara_es.sum()), "n_validacion": int(mascara_val.sum()),
                      "segundos": time.time() - t0, "segundos_matrices": segundos_matrices,
                      "avisos_convergencia": avisos.n, "aviso": avisos.mensaje})
    return pd.DataFrame(filas)


@va.solo_train
def elegir_hiperparametros_tecnica(pares: pd.DataFrame, folds: list[int], tecnica: str, objetivo_modelado: str,
                                   h: int, grilla: list[dict], semillas: tuple = ()) -> pd.DataFrame:
    """`perdida_validacion_fold` de `grilla` en el train de cada fold de `folds`
    (`imputacion_excluye`, X_PRINCIPAL). Una fila por combinación × fold; el test no se usa."""
    configuracion = configuracion_tecnica(tecnica, objetivo_modelado, h, {}, semillas)
    partes = []
    for anio in folds:
        train, _ = mo.datos_fold_configuracion(pares, anio, configuracion)
        partes.append(perdida_validacion_fold(train, configuracion, grilla).assign(anio_test=anio))
    return pd.concat(partes, ignore_index=True)


def _hiper(texto: str) -> dict:
    import ast

    return ast.literal_eval(texto)


def resumir_grilla(tabla: pd.DataFrame) -> pd.DataFrame:
    """Por (técnica, objetivo, h, cuantil, combinación): pérdida media entre folds, rango, segundos y
    `diverge` (alguna pérdida no finita); `elegida` = menor pérdida media entre las que no divergen,
    con `en_borde` (parámetros de 3+ valores en un extremo) e `iteraciones_en_tope`."""
    tabla = tabla.copy()
    tabla["cuantil"] = [_hiper(t).get("cuantil", np.nan) for t in tabla["hiperparametros"]]
    tabla["grupo"] = tabla["cuantil"].map(lambda q: "" if pd.isna(q) else str(q))
    claves = ["tecnica", "objetivo_modelado", "h", "grupo"]
    resumen = tabla.groupby([*claves, "combinacion", "hiperparametros"], as_index=False).agg(
        perdida_media=("perdida_validacion", "mean"), perdida_min=("perdida_validacion", "min"),
        perdida_max=("perdida_validacion", "max"), mejor_iteracion_media=("mejor_iteracion", "mean"),
        mejor_iteracion_max=("mejor_iteracion", "max"), segundos=("segundos", "sum"),
        n_folds=("anio_test", "nunique"),
        n_no_finitas=("perdida_validacion", lambda v: int((~np.isfinite(v.astype(float))).sum())))
    resumen["diverge"] = resumen["n_no_finitas"] > 0
    candidata = resumen["perdida_media"].where(~resumen["diverge"])
    resumen["elegida"] = candidata.notna() & (candidata == candidata.groupby([resumen[c] for c in claves]).transform("min"))
    resumen["en_borde"] = ""
    for indice, fila in resumen[resumen["elegida"]].iterrows():
        resumen.at[indice, "en_borde"] = ",".join(parametros_en_borde(fila["tecnica"], _hiper(fila["hiperparametros"])))
    tope = {"xgboost": mo.MAX_ITERACIONES_GB, "gb_cuantilico": mo.MAX_ITERACIONES_GB,
            "gb_decaimiento": mo.MAX_ITERACIONES_GB, "perceptron": MAX_EPOCAS_PERCEPTRON}
    resumen["iteraciones_en_tope"] = resumen["mejor_iteracion_max"] >= resumen["tecnica"].map(tope).fillna(np.inf)
    return resumen


def parametros_en_borde(tecnica: str, hiper: dict) -> list[str]:
    """Parámetros de `PARAMETROS_ORDENADOS` con 3 o más valores en la grilla cuyo valor en
    `hiper` es un extremo (en el decaimiento, ∞ cuenta como el extremo mayor)."""
    if tecnica == "gb_decaimiento":
        grilla = [{"vida_media": v} for v in VIDAS_MEDIAS]
    else:
        grilla = GRILLAS.get(tecnica, [])
    borde = []
    for parametro in PARAMETROS_ORDENADOS.get(tecnica, ()):
        valores = sorted({np.inf if g.get(parametro) is None else g[parametro] for g in grilla if parametro in g})
        valor = np.inf if hiper.get(parametro, 0) is None else hiper.get(parametro)
        if len(valores) >= 3 and valor in (valores[0], valores[-1]):
            borde.append(parametro)
    return borde


def elegidas(resumen: pd.DataFrame) -> dict[tuple, dict]:
    """(técnica, objetivo, h, cuantil o None) -> hiperparámetros elegidos en `resumir_grilla`."""
    resultado = {}
    for _, fila in resumen[resumen["elegida"]].iterrows():
        hiper = _hiper(fila["hiperparametros"])
        clave = (fila["tecnica"], fila["objetivo_modelado"], int(fila["h"]), hiper.get("cuantil"))
        if clave in resultado:
            continue
        resultado[clave] = hiper
    return resultado


@va.solo_train
def ajustar_cuantiles_decil(train: pd.DataFrame, variable: str = "simetrica", cuantiles: tuple = CUANTILES,
                            n_deciles: int = 10) -> dict:
    """Cuantiles empíricos de la variación en `train` por decil de `ratio_linea_pobreza_t`
    (cortes estimados en `train`) y globales."""
    y = train[va.columna_respuesta("trayectoria", variable)].astype(float)
    ratio = train["ratio_linea_pobreza_t"].astype(float)
    cortes = np.unique(np.nanquantile(ratio, np.linspace(0, 1, n_deciles + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    grupo = pd.cut(ratio, cortes, labels=False, include_lowest=True)
    return {"cortes": cortes, "cuantiles": tuple(cuantiles),
            "por_decil": y.groupby(grupo).quantile(list(cuantiles)).unstack(),
            "globales": y.quantile(list(cuantiles))}


def predecir_cuantiles_decil(modelo: dict, pares: pd.DataFrame) -> pd.DataFrame:
    """Una columna por cuantil con el del decil de `ratio_linea_pobreza_t` de cada par
    (el global si el ratio es nulo o el decil no tiene datos)."""
    grupo = pd.cut(pares["ratio_linea_pobreza_t"].astype(float), modelo["cortes"], labels=False, include_lowest=True)
    tabla = modelo["por_decil"].reindex(grupo.to_numpy())
    tabla.index = pares.index
    return tabla.fillna(modelo["globales"])


def cobertura_intervalo(y: np.ndarray, bajo: np.ndarray, alto: np.ndarray) -> dict:
    """Cobertura y ancho medio del intervalo [bajo, alto], ordenado fila a fila, y
    fracción de filas en que los dos cuantiles venían cruzados."""
    y, bajo, alto = (np.asarray(v, dtype=float) for v in (y, bajo, alto))
    inferior, superior = np.minimum(bajo, alto), np.maximum(bajo, alto)
    return {"cobertura": float(np.mean((y >= inferior) & (y <= superior))),
            "ancho_medio": float(np.mean(superior - inferior)), "fraccion_cruces": float(np.mean(bajo > alto))}


def metricas_alerta(y: np.ndarray, puntaje: np.ndarray, umbral_caida: float, fraccion: float = 0.10) -> dict:
    """Alerta sobre la `fraccion` de filas con menor `puntaje`: precisión (fracción con
    `y <= umbral_caida`), captura (parte de todas las caídas) y tasa base."""
    y, puntaje = np.asarray(y, dtype=float), np.asarray(puntaje, dtype=float)
    caida = y <= umbral_caida
    n_alerta = int(np.ceil(fraccion * len(y)))
    alertados = np.argsort(puntaje, kind="stable")[:n_alerta]
    return {"precision": float(caida[alertados].mean()), "tasa_base": float(caida.mean()),
            "captura": float(caida[alertados].sum() / caida.sum()) if caida.any() else np.nan,
            "n_alerta": n_alerta}


def metricas_alerta_ponderada(y: np.ndarray, puntaje: np.ndarray, umbral_caida: float, peso: np.ndarray,
                              fraccion: float = 0.10) -> dict:
    """`metricas_alerta` con `peso` (bootstrap): alerta = filas de menor `puntaje` hasta
    acumular `fraccion` del peso total; precisión, captura y tasa base ponderadas."""
    y, puntaje, peso = (np.asarray(v, dtype=float) for v in (y, puntaje, peso))
    caida = (y <= umbral_caida).astype(float)
    orden = np.argsort(puntaje, kind="stable")
    acumulado = np.cumsum(peso[orden])
    alertados = orden[acumulado <= fraccion * peso.sum()]
    total, peso_caidas = peso.sum(), float(np.sum(peso * caida))
    peso_alerta = float(peso[alertados].sum())
    return {"precision": float(np.sum(peso[alertados] * caida[alertados]) / peso_alerta) if peso_alerta else np.nan,
            "captura": float(np.sum(peso[alertados] * caida[alertados]) / peso_caidas) if peso_caidas else np.nan,
            "tasa_base": peso_caidas / total if total else np.nan}


class PicoMemoria:
    """Contexto que muestrea la memoria residente del proceso y deja en `gb` el
    aumento máximo sobre el valor de entrada."""

    def __init__(self, intervalo: float = 0.2):
        import psutil

        self._proceso, self._intervalo, self.gb = psutil.Process(), intervalo, 0.0

    def _muestrear(self) -> None:
        while not self._fin.wait(self._intervalo):
            self._pico = max(self._pico, self._proceso.memory_info().rss)

    def __enter__(self) -> "PicoMemoria":
        self._base = self._pico = self._proceso.memory_info().rss
        self._fin = threading.Event()
        self._hilo = threading.Thread(target=self._muestrear, daemon=True)
        self._hilo.start()
        return self

    def __exit__(self, *excepcion) -> None:
        self._fin.set()
        self._hilo.join()
        self._pico = max(self._pico, self._proceso.memory_info().rss)
        self.gb = (self._pico - self._base) / 1e9


def combinaciones_costo(tecnica: str) -> list[dict]:
    """Combinación más barata y más cara esperadas de la grilla de `tecnica` (una sola si
    el costo no depende de la combinación), para acotar el costo sin correr la grilla."""
    grilla = GRILLAS.get(tecnica, [])
    if tecnica == "knn":
        return [grilla[-1]]
    if tecnica == "gb_decaimiento":
        return [{"vida_media": 4.0}]
    if tecnica == "random_forest":
        return [{"max_features": 0.2, "min_samples_leaf": 200}, {"max_features": 0.4, "min_samples_leaf": 5}]
    return [grilla[0], grilla[-1]]


@va.solo_train
def medir_costo(pares: pd.DataFrame, anio_test: int, tecnica: str, objetivo_modelado: str, h: int,
                raiz: Path, repo: Path, notebook_origen: str, escribir: bool = True) -> pd.DataFrame:
    """Segundos y memoria de la validación interna de las `combinaciones_costo` de `tecnica`
    en el fold `anio_test` (una semilla) y, si `escribir`, de `correr_configuracion` con la
    primera (ajuste, predicción y bytes del Parquet compacto)."""
    filas = []
    if tecnica == "lineal_regularizado":
        combinaciones, base = [{}], {}
    else:
        combinaciones = combinaciones_costo(tecnica)
        base = dict(mo.HIPERPARAMETROS_GB[(objetivo_modelado, h)]) if tecnica == "gb_decaimiento" else {}
        if tecnica == "gb_cuantilico":
            combinaciones = [{**c, "cuantil": 0.5} for c in combinaciones]
    etiquetas = {"tecnica": tecnica, "objetivo_modelado": objetivo_modelado, "h": h, "anio_test": anio_test}
    if tecnica != "lineal_regularizado":
        configuracion = configuracion_tecnica(tecnica, objetivo_modelado, h, {})
        train, _ = mo.datos_fold_configuracion(pares, anio_test, configuracion)
        for indice, hiper in enumerate(combinaciones):
            with PicoMemoria() as memoria:
                tabla = perdida_validacion_fold(train, configuracion, [{**base, **hiper}])
            fila = tabla.iloc[0]
            filas.append({**etiquetas, "medicion": "validacion", "combinacion": indice, "hiperparametros": str(hiper),
                          "n_train": len(train), "n_es": fila["n_es"], "segundos": fila["segundos"],
                          "segundos_matrices": fila["segundos_matrices"], "mejor_iteracion": fila["mejor_iteracion"],
                          "perdida_validacion": fila["perdida_validacion"], "memoria_gb": memoria.gb})
    if escribir:
        configuracion = configuracion_tecnica(tecnica, objetivo_modelado, h, {**base, **combinaciones[0]})
        with PicoMemoria() as memoria:
            registro = mo.correr_configuracion(pares, [anio_test], configuracion, raiz, repo, notebook_origen,
                                               rehacer=True, compacto=True)
        ajuste = registro.iloc[0]
        if "error" in registro and pd.notna(ajuste.get("error")):
            raise RuntimeError(f"{tecnica} {objetivo_modelado} h={h}: {ajuste['error']}")
        directorio = mo.directorio_configuracion(raiz, configuracion, mo.id_configuracion(configuracion))
        filas.append({**etiquetas, "medicion": "fold_completo", "combinacion": 0, "hiperparametros": str(combinaciones[0]),
                      "n_train": ajuste["n_final"], "segundos": ajuste["segundos"],
                      "segundos_prediccion": ajuste["segundos_prediccion"],
                      "n_test": ajuste["n_test_limpio"] + ajuste["n_test_imputados"],
                      "bytes_parquet": mo.ruta_fold(directorio, anio_test).stat().st_size, "memoria_gb": memoria.gb})
    return pd.DataFrame(filas)
