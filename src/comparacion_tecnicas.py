"""Bloque A' reducido y comparación de las seis configuraciones (notebooks 09c y 13): RF con
K = 5 por combinación de semillas, grilla ampliada del árbol, RF sin tope de filas,
sensibilidad sobre los hogares que cambian de estado y contrastes contra GB y decil."""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import constantes as cte
import modelos as mo
import tecnicas as tc
import validacion as va

# Decisión del usuario (2026-11-28): grilla ampliada porque la preregistrada eligió `max_depth` = 6, su
# borde superior, en los seis (objetivo, h). Mismo criterio de selección que el 09b.
GRILLA_ARBOL_AMPLIADA = [{"max_depth": d, "min_samples_leaf": m} for d in (6, 8, 10, 12) for m in (100, 1000)]
PROFUNDIDAD_BORDE = max(g["max_depth"] for g in GRILLA_ARBOL_AMPLIADA)
# Segunda ampliación, pedida por el usuario solo donde la primera eligió el borde (trayectoria h=1, 12/100).
# Si vuelve a elegir el extremo (20) se adopta y se declara, sin ampliar más.
GRILLA_ARBOL_PROFUNDA = [{"max_depth": d, "min_samples_leaf": m} for d in (14, 16, 20) for m in (100, 1000)]
OBJETIVOS_ARBOL_PROFUNDO = (("trayectoria", 1),)
PROFUNDIDAD_BORDE_FINAL = max(g["max_depth"] for g in GRILLA_ARBOL_PROFUNDA)
# Elección de la grilla ampliada (notebook 09c, validación interna de los 6 últimos folds); reemplaza a la del 09b
# (`tecnicas.HIPERPARAMETROS_TECNICA`, que no se modifica). El 13 verifica que coincide con el resumen del 09c.
HIPERPARAMETROS_ARBOL = {
    ("trayectoria", 1): {"max_depth": 12, "min_samples_leaf": 100},
    ("trayectoria", 4): {"max_depth": 10, "min_samples_leaf": 100},
    ("entrada", 1): {"max_depth": 10, "min_samples_leaf": 1000},
    ("entrada", 4): {"max_depth": 10, "min_samples_leaf": 1000},
    ("permanencia", 1): {"max_depth": 8, "min_samples_leaf": 1000},
    ("permanencia", 4): {"max_depth": 6, "min_samples_leaf": 100},
}

RF_SIN_TOPE = "random_forest_sin_tope"
# Ampliación de la hoja del RF en trayectoria, donde el 09b eligió el borde inferior (5) de {5, 20, 50, 200}. Se
# evalúa como el 09b (una semilla, `mo.SEMILLA`) y se elige entre las 12 combinaciones; 1 es el límite natural.
GRILLA_RF_HOJA = [{"max_features": f, "min_samples_leaf": m} for f in (0.2, 0.4) for m in (1, 2)]
OBJETIVOS_RF_HOJA = (("trayectoria", 1), ("trayectoria", 4))
CONFIGURACIONES = ["persistencia", "decil_ratio", "lineal_regularizado", "arbol_decision", "random_forest",
                   "gradient_boosting"]
METRICAS_SENSIBILIDAD = ["sensibilidad_umbral", "precision_umbral", "fraccion_marcada_umbral",
                         "sensibilidad_cupo", "precision_cupo"]


def promedio_semillas(promedio_k: np.ndarray, k: int, adicionales: list[np.ndarray],
                      objetivo_modelado: str) -> np.ndarray:
    """Promedio de K + len(adicionales) semillas desde el promedio guardado de K y las sueltas
    nuevas; en clasificación, recortado como RF (`tecnicas.RECORTE_FRECUENCIA`)."""
    total = k * np.asarray(promedio_k, dtype=float) + np.sum([np.asarray(a, dtype=float) for a in adicionales], axis=0)
    combinado = total / (k + len(adicionales))
    if va.es_clasificacion(objetivo_modelado):
        return np.clip(combinado, tc.RECORTE_FRECUENCIA, 1 - tc.RECORTE_FRECUENCIA)
    return combinado


def control_promedio_guardado(promedio_k: np.ndarray, sueltas: list[np.ndarray], objetivo_modelado: str) -> dict:
    """Diferencia entre el promedio de K guardado y el recalculado desde las K sueltas
    (máxima, media y filas por encima de 1e-6), y filas del guardado en el recorte."""
    recalculado = promedio_semillas(np.zeros_like(np.asarray(promedio_k, dtype=float)), 0, sueltas, objetivo_modelado)
    diferencia = np.abs(np.asarray(promedio_k, dtype=float) - recalculado)
    en_recorte = np.isclose(promedio_k, tc.RECORTE_FRECUENCIA) | np.isclose(promedio_k, 1 - tc.RECORTE_FRECUENCIA)
    return {"max_abs": float(diferencia.max()), "media_abs": float(diferencia.mean()),
            "filas_sobre_1e-6": int((diferencia > 1e-6).sum()), "filas_en_recorte": int(en_recorte.sum()),
            "n": int(len(diferencia))}


def borde_grilla_arbol(hiper: dict, profundidad_borde: int = PROFUNDIDAD_BORDE) -> bool:
    """`True` si `max_depth` de `hiper` es `profundidad_borde` (por defecto, el de `GRILLA_ARBOL_AMPLIADA`)."""
    return hiper["max_depth"] == profundidad_borde


@va.solo_train
def ajustar_rf_sin_tope(train_fold: pd.DataFrame, configuracion: mo.Configuracion,
                        peso: pd.Series | None = None) -> mo.ModeloAjustado:
    """RF de regresión como `tecnicas.ajustar_tecnica`, pero cada árbol con un bootstrap
    del train completo (sin `tecnicas.MAX_FILAS_POR_ARBOL`). Una semilla por estimador."""
    if va.es_clasificacion(configuracion.objetivo_modelado):
        raise ValueError("la sensibilidad sin tope es solo de trayectoria")
    columnas, hiper = list(configuracion.columnas), dict(configuracion.hiperparametros)
    y = mo._y(train_fold, configuracion.objetivo_modelado, configuracion.variable).to_numpy(dtype=float)
    peso = np.ones(len(train_fold)) if peso is None else peso.reindex(train_fold.index).to_numpy(dtype=float)
    t0 = time.time()
    x = tc.preparar_x_arbol(train_fold, columnas)
    estimadores = [RandomForestRegressor(n_estimators=tc.ARBOLES_POR_SEMILLA, max_samples=None, n_jobs=mo.HILOS,
                                         random_state=tc._entero(semilla), **hiper).fit(x, y, sample_weight=peso)
                   for semilla in configuracion.semillas or (None,)]
    info = {"n_final": len(train_fold), "n_columnas_matriz": int(x.shape[1]), "segundos": time.time() - t0,
            "hiperparametros": hiper}
    return mo.ModeloAjustado(RF_SIN_TOPE, configuracion.objetivo_modelado, columnas, estimadores, None, info)


def predecir_rf_sin_tope(modelo: mo.ModeloAjustado, pares: pd.DataFrame) -> pd.Series:
    """Promedio de las predicciones de los RF de `modelo` sobre `pares`."""
    x = tc.preparar_x_arbol(pares, modelo.columnas)
    return pd.Series(np.mean([e.predict(x) for e in modelo.estimador], axis=0), index=pares.index)


def registrar_rf_sin_tope() -> None:
    """Agrega `RF_SIN_TOPE` a `modelos.TECNICAS_EXTRA` (lo necesita `entrenar_fold` para ajustarlo)."""
    # Explícito y no al importar: `TECNICAS_EXTRA` se verifica contra `tecnicas.TECNICAS_NUEVAS` (test del 09b),
    # y el RF sin tope es una sensibilidad del bloque reducido, no una técnica más del registro.
    mo.TECNICAS_EXTRA[RF_SIN_TOPE] = (ajustar_rf_sin_tope, predecir_rf_sin_tope)


def configuracion_rf_sin_tope(h: int, semillas: tuple) -> mo.Configuracion:
    """RF sin tope de filas de trayectoria con los hiperparámetros elegidos del RF con tope."""
    base = tc.configuracion_tecnica("random_forest", "trayectoria", h, None, semillas)
    return mo.Configuracion(base.objetivo_modelado, base.variable, h, RF_SIN_TOPE, base.criterio_imputacion,
                            base.columnas, base.hiperparametros, version_x=base.version_x, semillas=tuple(semillas))


def _evento_y_puntaje(y: np.ndarray, p: np.ndarray, objetivo_modelado: str, prevalencia_train: float):
    # Los hogares que cambian de estado: en entrada los que caen en la pobreza (y = 1); en permanencia
    # los que salen (y = 0), con puntaje 1 − p̂. El umbral y el cupo salen de la tasa del evento en train.
    if objetivo_modelado == "entrada":
        return y == 1, p, prevalencia_train
    if objetivo_modelado == "permanencia":
        return y == 0, 1 - p, 1 - prevalencia_train
    raise ValueError(f"sensibilidad solo en entrada y permanencia, no en {objetivo_modelado}")


def _cupo(evento: np.ndarray, puntaje: np.ndarray, w: np.ndarray, fraccion: float) -> tuple[float, float]:
    # Empates en el corte (el decil tiene 10 valores distintos): el grupo empatado entra en la fracción
    # que completa el cupo, en vez de depender del orden de las filas.
    total, eventos = w.sum(), (w * evento).sum()
    if np.ptp(puntaje) == 0 or total == 0 or eventos == 0 or fraccion <= 0:
        return np.nan, np.nan
    valores, grupo = np.unique(-puntaje, return_inverse=True)
    peso_grupo = np.bincount(grupo, weights=w, minlength=len(valores))
    evento_grupo = np.bincount(grupo, weights=w * evento, minlength=len(valores))
    objetivo_peso = min(fraccion, 1.0) * total
    acumulado = np.cumsum(peso_grupo)
    corte = int(np.searchsorted(acumulado, objetivo_peso))
    previo_peso = acumulado[corte - 1] if corte else 0.0
    previo_evento = evento_grupo[:corte].sum()
    parte = (objetivo_peso - previo_peso) / peso_grupo[corte] if peso_grupo[corte] > 0 else 0.0
    seleccion_evento = previo_evento + parte * evento_grupo[corte]
    return float(seleccion_evento / eventos), float(seleccion_evento / objetivo_peso)


def sensibilidad_cambio(y: np.ndarray, p: np.ndarray, objetivo_modelado: str, prevalencia_train: float,
                        w: np.ndarray | None = None) -> dict:
    """Sensibilidad y precisión sobre los hogares que cambian de estado con el umbral = prevalencia
    de train (entrada p̂ ≥ π; permanencia p̂ < π) y con un cupo top-q del tamaño de la tasa del evento."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    evento, puntaje, tasa_evento = _evento_y_puntaje(y, p, objetivo_modelado, prevalencia_train)
    marcado = p >= prevalencia_train if objetivo_modelado == "entrada" else p < prevalencia_train
    total, eventos, marcados = w.sum(), (w * evento).sum(), (w * marcado).sum()
    acierto = (w * evento * marcado).sum()
    sensibilidad_cupo, precision_cupo = _cupo(evento, puntaje, w, tasa_evento)
    return {"sensibilidad_umbral": float(acierto / eventos) if eventos > 0 else np.nan,
            "precision_umbral": float(acierto / marcados) if marcados > 0 else np.nan,
            "fraccion_marcada_umbral": float(marcados / total) if total > 0 else np.nan,
            "sensibilidad_cupo": sensibilidad_cupo, "precision_cupo": precision_cupo}


def predecir_persistencia(pares: pd.DataFrame, objetivo_modelado: str) -> pd.Series:
    """Persistencia: sin cambio (variación 0) o el estado de `t` (`pobre_t`) como probabilidad."""
    return va.predecir_linea_base({"objetivo_modelado": objetivo_modelado, "linea_base": "persistencia"}, pares)


def metricas_configuracion(objetivo_modelado: str, y: pd.Series, prediccion: pd.Series, decil: pd.Series,
                           media_train: float, w: pd.Series | None) -> dict:
    """Métricas del bloque A (`modelos._metricas`) y, en clasificación, `sensibilidad_cambio`."""
    metricas = mo._metricas(objetivo_modelado, y, prediccion, decil, media_train, w)
    if va.es_clasificacion(objetivo_modelado):
        peso = None if w is None else w.to_numpy(dtype=float)
        metricas.update(sensibilidad_cambio(y.to_numpy(dtype=float), prediccion.to_numpy(dtype=float),
                                            objetivo_modelado, media_train, peso))
    return metricas


def evaluar_con_sensibilidad(predicciones: dict[str, pd.Series], y: pd.Series, objetivo_modelado: str,
                             media_train: float, vivienda: pd.DataFrame, contrastes: list[tuple[str, str, str]],
                             peso: pd.Series | None = None, n_boot: int = 200, seed: int = 42) -> pd.DataFrame:
    """Métricas de cada configuración y diferencias a − b por contraste `(etiqueta, a, b)` con un único
    bootstrap por vivienda (las mismas réplicas para todo), como `modelos.evaluar_contrastes`."""
    clasificacion = va.es_clasificacion(objetivo_modelado)
    diferencias = (mo.DIFERENCIAS_CLASIFICACION + METRICAS_SENSIBILIDAD) if clasificacion else mo.DIFERENCIAS_REGRESION
    decil = predicciones["decil_ratio"]

    def todas(_datos: pd.DataFrame, w: pd.Series) -> dict:
        metricas = {n: metricas_configuracion(objetivo_modelado, y, p, decil, media_train, w)
                    for n, p in predicciones.items()}
        resultado = {f"{n}#{m}": v for n, valores in metricas.items() for m, v in valores.items()}
        for etiqueta, a, b in contrastes:
            for metrica in diferencias:
                resultado[f"{etiqueta}#{metrica}"] = metricas[a][metrica] - metricas[b][metrica]
        return resultado

    if n_boot:
        tabla = va.bootstrap_metricas_cluster(vivienda, list(vivienda.columns), todas, peso, n_boot, seed)
    else:
        observado = todas(vivienda, pd.Series(1.0, index=vivienda.index) if peso is None else peso)
        tabla = pd.DataFrame({"metrica": list(observado), "valor": list(observado.values())})
    partes = tabla["metrica"].str.split("#", n=1, expand=True)
    tabla["configuracion"], tabla["metrica"] = partes[0], partes[1]
    tabla["es_contraste"] = tabla["configuracion"].isin([e for e, _, _ in contrastes])
    return tabla


MAYOR_ES_MEJOR = {"auc_roc", "auc_pr_relativa", "skill_vs_base", *[m for m in METRICAS_SENSIBILIDAD if "fraccion" not in m]}
MENOR_ES_MEJOR = {"log_loss", "brier", "rmse", "mae", "ece"}


def marcar_contrastes(diferencias: pd.DataFrame) -> pd.DataFrame:
    """Agrega `mejora` / `empeora` (el Δ supera a la vez el IC95% y `banda`; sin banda, solo el IC) y
    `empate`, según la dirección de la métrica; NA en métricas sin dirección (calibración)."""
    tabla = diferencias.copy()
    signo = np.where(tabla["metrica"].isin(MAYOR_ES_MEJOR), -1.0,
                     np.where(tabla["metrica"].isin(MENOR_ES_MEJOR), 1.0, np.nan))
    banda = tabla["banda"].fillna(0.0).to_numpy(dtype=float)
    mejora_ic = np.where(signo > 0, tabla["ic95_high"] < 0, tabla["ic95_low"] > 0)
    empeora_ic = np.where(signo > 0, tabla["ic95_low"] > 0, tabla["ic95_high"] < 0)
    con_direccion = ~np.isnan(signo) & tabla["valor"].notna().to_numpy()
    mejora = mejora_ic & (signo * tabla["valor"].to_numpy(dtype=float) < -banda) & con_direccion
    empeora = empeora_ic & (signo * tabla["valor"].to_numpy(dtype=float) > banda) & con_direccion
    tabla["mejora"] = pd.array(np.where(con_direccion, mejora, pd.NA), dtype="boolean")
    tabla["empeora"] = pd.array(np.where(con_direccion, empeora, pd.NA), dtype="boolean")
    tabla["empate"] = pd.array(np.where(con_direccion, ~mejora & ~empeora, pd.NA), dtype="boolean")
    return tabla


def puesto_pareado(medianas_vs_gb: pd.Series) -> pd.Series:
    """Puesto (1 = mejor) por la mediana de Δ contra GB (GB = 0) en una métrica de pérdida."""
    return medianas_vs_gb.rank(method="min").astype("Int64")


def descomposicion_error(y: np.ndarray, p: np.ndarray) -> dict:
    """Error cuadrático medio de `y − p` (MSE en trayectoria, Brier en clasificación) = `sesgo2` +
    `varianza_residuo`, con `sesgo` = media(y − p) y la correlación de p con y."""
    residuo = np.asarray(y, dtype=float) - np.asarray(p, dtype=float)
    sesgo = float(residuo.mean())
    correlacion = float(np.corrcoef(p, y)[0, 1]) if np.ptp(p) > 0 and np.ptp(y) > 0 else np.nan
    return {"error_cuadratico": float((residuo ** 2).mean()), "sesgo": sesgo, "sesgo2": sesgo ** 2,
            "varianza_residuo": float(residuo.var()), "correlacion": correlacion}


def folds_train_repetido(pares: pd.DataFrame, h: int) -> pd.DataFrame:
    """`validacion.generar_folds` más el último destino observado en train y `train_igual_al_anterior`
    (mismo conjunto de train que el fold previo: mismo n y mismo último destino observado)."""
    folds = va.generar_folds(pares, h)
    destino = va.indice_trimestre(pares["ANO4_th"], pares["TRIMESTRE_th"])
    folds["ultimo_destino_observado_train"] = [int(destino[destino <= tope].max()) for tope in folds["ultimo_destino_train"]]
    # Ventana expansiva: con el mismo último destino observado, el train del fold es exactamente el del anterior.
    previo = folds["ultimo_destino_observado_train"].shift()
    folds["train_igual_al_anterior"] = folds["ultimo_destino_observado_train"].eq(previo) & folds["n_train"].eq(folds["n_train"].shift())
    return folds


@va.solo_train
def perdidas_fuerzas_en_frio(train_fold: pd.DataFrame, configuracion: mo.Configuracion, fuerzas: list[float]) -> dict:
    """Pérdida de validación interna del lineal de `configuracion` para cada fuerza de `fuerzas`, cada ajuste
    en frío (sin warm start), con el mismo preprocesamiento y partición que `modelos.entrenar_fold`."""
    objetivo, variable, columnas = configuracion.objetivo_modelado, configuracion.variable, list(configuracion.columnas)
    y = mo._y(train_fold, objetivo, variable)
    peso = pd.Series(1.0, index=train_fold.index)
    mascara_es, mascara_val, _ = mo.particion_validacion_interna(train_fold, variable)
    tipos = mo.clasificar_columnas_lineal(train_fold, columnas)
    prep = va.ajustar_preprocesamiento_lineal(train_fold[mascara_es], tipos["share"], tipos["continua"],
                                              tipos["binaria"], tipos["categorica"])
    matriz_es = va.aplicar_preprocesamiento_lineal(prep, train_fold[mascara_es])
    matriz_val = va.aplicar_preprocesamiento_lineal(prep, train_fold[mascara_val])
    perdidas = {}
    for fuerza in fuerzas:
        estimador = mo.ajustar_lineal(matriz_es, y[mascara_es], peso[mascara_es], objetivo, configuracion.penalizacion, fuerza)
        perdidas[fuerza] = mo.perdida(y[mascara_val], mo._predecir_lineal(estimador, matriz_val, objetivo), objetivo)
    return perdidas


@va.solo_train
def entrenar_lineal_con_max_iter(train_fold: pd.DataFrame, configuracion: mo.Configuracion, max_iter: int,
                                 warm_start_lineal: bool = True) -> tuple[mo.ModeloAjustado, int]:
    """`modelos.entrenar_fold` del lineal con `max_iter` en lugar del de `modelos._estimador_lineal`;
    devuelve el modelo y el número de avisos de convergencia."""
    import warnings
    from unittest import mock

    from sklearn.exceptions import ConvergenceWarning

    original = mo._estimador_lineal

    # Se envuelve la fábrica de estimadores (y no se copia el camino del lineal) para que la validación, el warm
    # start y el reajuste sean exactamente los de `modelos.py`, que no se modifica.
    def con_max_iter(*args, **kwargs):
        estimador = original(*args, **kwargs)
        if "max_iter" in estimador.get_params():
            estimador.set_params(max_iter=max_iter)
        return estimador

    with mock.patch.object(mo, "_estimador_lineal", con_max_iter), warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always", ConvergenceWarning)
        modelo = mo.entrenar_fold(train_fold, configuracion, warm_start_lineal=warm_start_lineal)
    return modelo, sum(issubclass(a.category, ConvergenceWarning) for a in avisos)
