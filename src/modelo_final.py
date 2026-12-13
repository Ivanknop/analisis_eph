"""Entrenamiento final sobre todo el train (capa `data/08_modelo_final/`), carga verificada
para el holdout y reentreno de referencias de `07_predicciones` con verificación de
reproducción contra las predicciones guardadas."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import constantes as cte
import modelos as mo
import universo_entrenamiento as ue
import validacion as va
from features import CLAVE_PAR

ANIO_FINAL = va.HOLDOUT_DESDE[0]
SUBCARPETA_REFERENCIAS = "referencia_bloque_c"
# float64: con el mismo número de hilos y `deterministic`, LightGBM reproduce bit a bit; el
# margen solo cubre el orden de suma. float32 (bloques A', B): la predicción guardada ya está
# redondeada a ~6e-8 relativo, y las variaciones simétricas llegan a |2|, así que 1e-6.
TOLERANCIA_REPRODUCCION = {"double": 1e-9, "float": 1e-6}
FRACCION_RIESGO = 0.1
UNIVERSO_POR_DEFECTO = "universo_2003_2025"


class ModeloFinalError(RuntimeError):
    """El modelo final guardado no corresponde a la configuración o al train pedidos."""


def _escribir_json(ruta: Path, contenido: dict) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(contenido, indent=2, ensure_ascii=False, default=str) + "\n")


def _exigir_universo(universo: str) -> None:
    if universo not in cte.UNIVERSOS:
        raise ValueError(f"universo desconocido: {universo}")


@va.solo_train
def train_final(pares: pd.DataFrame, configuracion: mo.Configuracion,
                universo: str = UNIVERSO_POR_DEFECTO) -> pd.DataFrame:
    """Train final de `configuracion` en `universo`: destino ≤ 2022T4 (rol `train` del año del
    holdout), origen en el universo, población del objetivo, criterio de imputación y sin
    `aglomerados_fuera_train`."""
    _exigir_universo(universo)
    rol = va.asignar_fold(pares, ANIO_FINAL)
    train = pares[(rol == "train") & ue.en_universo(pares, universo)
                  & va.poblacion_objetivo(pares, configuracion.objetivo_modelado)
                  & va.mascara_train(pares, configuracion.variable, configuracion.criterio_imputacion)]
    if configuracion.aglomerados_fuera_train:
        train = train[~train["AGLOMERADO_t"].astype(int).isin(configuracion.aglomerados_fuera_train)]
    destino = va.indice_trimestre(train["ANO4_th"], train["TRIMESTRE_th"])
    if len(train) == 0 or int(destino.max()) > va.INDICE_ULTIMO_DESTINO_TRAIN:
        raise ModeloFinalError("train final vacío o con destino posterior a 2022T4")
    return train


def hash_train(train: pd.DataFrame) -> str:
    """SHA-256 de las claves de par (`CLAVE_PAR`) del train, ordenadas: no depende del orden de filas."""
    claves = train[CLAVE_PAR].astype(str).agg("|".join, axis=1).sort_values()
    return hashlib.sha256("\n".join(claves).encode()).hexdigest()


def parametros_final(configuracion: mo.Configuracion, universo: str = UNIVERSO_POR_DEFECTO) -> dict:
    """Parámetros de `configuracion` con `universo` (los de `Configuracion.parametros` tienen el universo fijo)."""
    _exigir_universo(universo)
    return {**configuracion.parametros(), "universo": universo}


def id_final(configuracion: mo.Configuracion, universo: str = UNIVERSO_POR_DEFECTO) -> str:
    """Id del modelo final: el de `configuracion` en el universo por defecto; con otro universo, el hash
    de `parametros_final`, para que no comparta id con el modelo de 2003–2025."""
    if universo == UNIVERSO_POR_DEFECTO:
        return mo.id_configuracion(configuracion)
    return va.id_parametros(parametros_final(configuracion, universo))


def directorio_final(raiz: Path, configuracion: mo.Configuracion, universo: str = UNIVERSO_POR_DEFECTO) -> Path:
    """`raiz/{objetivo}/h={h}/configuracion={id_final}/`."""
    return (Path(raiz) / configuracion.objetivo_modelado / f"h={configuracion.h}"
            / f"configuracion={id_final(configuracion, universo)}")


def _rutas_modelos(directorio: Path, configuracion: mo.Configuracion) -> list[Path]:
    if configuracion.semillas:
        return [directorio / f"modelo_semilla={s}.txt" for s in configuracion.semillas]
    return [directorio / "modelo.txt"]


def entrenar_y_guardar_final(pares: pd.DataFrame, configuracion: mo.Configuracion, raiz: Path, repo: Path,
                             notebook_origen: str, universo: str = UNIVERSO_POR_DEFECTO) -> dict:
    """Entrena el GB final (`modelos.entrenar_fold` sobre `train_final`) y lo guarda; si ya
    está con el mismo `hash_train` lo reusa, y si el hash difiere falla sin pisarlo."""
    if configuracion.tecnica != "gradient_boosting":
        raise ValueError("el modelo final guardado es solo de gradient boosting")
    train = train_final(pares, configuracion, universo)
    huella = hash_train(train)
    directorio = directorio_final(raiz, configuracion, universo)
    ruta_ajuste = directorio / "ajuste.json"
    if ruta_ajuste.exists():
        previo = json.loads(ruta_ajuste.read_text())
        if previo.get("hash_train") != huella:
            raise ModeloFinalError(f"{directorio}: ya hay un modelo final con otro train; no se pisa")
        if all(r.exists() for r in _rutas_modelos(directorio, configuracion)):
            return {**previo, "reanudado": True}
    modelo = mo.entrenar_fold(train, configuracion)
    if modelo is None:
        raise ModeloFinalError(f"{configuracion.nombre}: validación interna no utilizable")
    directorio.mkdir(parents=True, exist_ok=True)
    estado_git = va.estado_arbol_git(repo)
    _escribir_json(directorio / "manifest.json",
                   {**va.manifest_configuracion(parametros_final(configuracion, universo), repo, notebook_origen,
                                                configuracion.nombre), "capa": "08_modelo_final"})
    boosters = modelo.estimador if isinstance(modelo.estimador, list) else [modelo.estimador]
    for ruta, booster in zip(_rutas_modelos(directorio, configuracion), boosters):
        booster.save_model(str(ruta))
    x = mo.preparar_x_gb(train, list(configuracion.columnas))
    recargados = [lgb.Booster(model_file=str(r)) for r in _rutas_modelos(directorio, configuracion)]
    delta_recarga = max(float(np.max(np.abs(a.predict(x) - b.predict(x)))) for a, b in zip(boosters, recargados))
    if delta_recarga != 0:
        raise ModeloFinalError(f"los modelos guardados no reproducen al recargarlos (max |Δ| = {delta_recarga:.2e})")
    ajuste = {**modelo.info, "universo": universo, "hash_train": huella, "n_train": len(train), "control_recarga_max_delta": delta_recarga,
              "ultimo_destino_train": va.INDICE_ULTIMO_DESTINO_TRAIN,
              "fraccion_historica_train": float((train["era"] == "historica").mean()),
              "lightgbm_version": lgb.__version__, "num_threads": mo.PARAMETROS_GB_FIJOS["num_threads"],
              **estado_git}
    _escribir_json(ruta_ajuste, ajuste)
    return {**ajuste, "reanudado": False}


def cargar_modelo_final(raiz: Path, configuracion: mo.Configuracion, pares: pd.DataFrame,
                        universo: str = UNIVERSO_POR_DEFECTO) -> mo.ModeloAjustado:
    """GB final guardado, verificado contra el id y el universo, el hash del train recalculado
    sobre `pares` y la versión de LightGBM. `ModeloFinalError` si algo difiere."""
    directorio = directorio_final(raiz, configuracion, universo)
    if not (directorio / "ajuste.json").exists():
        raise ModeloFinalError(f"{directorio}: no hay modelo final")
    manifest = json.loads((directorio / "manifest.json").read_text())
    ajuste = json.loads((directorio / "ajuste.json").read_text())
    if manifest["configuracion_id"] != id_final(configuracion, universo):
        raise ModeloFinalError("el id del manifest no coincide con la configuración")
    # Los modelos del 13c se guardaron antes de que `ajuste.json` registrara el universo.
    if ajuste.get("universo", UNIVERSO_POR_DEFECTO) != universo:
        raise ModeloFinalError(f"el modelo final es del universo {ajuste.get('universo')}, no de {universo}")
    if ajuste["hash_train"] != hash_train(train_final(pares, configuracion, universo)):
        raise ModeloFinalError("el train recalculado no coincide con el del modelo final")
    if ajuste["lightgbm_version"] != lgb.__version__:
        raise ModeloFinalError(f"LightGBM {lgb.__version__} contra {ajuste['lightgbm_version']} del modelo final")
    boosters = [lgb.Booster(model_file=str(r)) for r in _rutas_modelos(directorio, configuracion)]
    estimador = boosters if configuracion.semillas else boosters[0]
    return mo.ModeloAjustado("gradient_boosting", configuracion.objetivo_modelado, list(configuracion.columnas),
                             estimador, info=ajuste)


def cargar_boosters(directorio_fold: Path) -> list[lgb.Booster]:
    """Boosters guardados de un fold de `07_predicciones` (o de una referencia reentrenada), en orden de semilla."""
    rutas = sorted(Path(directorio_fold).glob("modelo_semilla=*.txt")) or [Path(directorio_fold) / "modelo.txt"]
    if not rutas[0].exists():
        raise FileNotFoundError(f"{directorio_fold}: sin modelos guardados")
    return [lgb.Booster(model_file=str(r)) for r in rutas]


def configuracion_desde_manifest(manifest: dict) -> mo.Configuracion:
    """`Configuracion` armada con los parámetros de un `manifest.json`; falla si sus parámetros fijos
    de GB o su id no coinciden con los del código actual."""
    p = manifest["parametros"]
    if p["tecnica"] == "gradient_boosting" and p["parametros_gb_fijos"] != mo.PARAMETROS_GB_FIJOS:
        raise ModeloFinalError("los parámetros fijos de GB del manifest difieren de los actuales")
    configuracion = mo.Configuracion(
        p["objetivo_modelado"], p["variable"], int(p["h"]), p["tecnica"], p["criterio_imputacion"],
        tuple(p["columnas_x"]), tuple(sorted(p["hiperparametros"].items())), p.get("penalizacion"),
        parametros_peso=tuple(sorted(p.get("parametros_peso", {}).items())),
        aglomerados_fuera_train=tuple(p.get("aglomerados_fuera_train", ())), version_x=p["version_x"],
        semillas=tuple(p.get("semillas", ())))
    if mo.id_configuracion(configuracion) != manifest["configuracion_id"]:
        raise ModeloFinalError(f"id recalculado distinto de {manifest['configuracion_id']}")
    return configuracion


def tolerancia_reproduccion(ruta_parquet: Path) -> float:
    """Tolerancia de `TOLERANCIA_REPRODUCCION` según el tipo de `prediccion` en el parquet guardado."""
    import pyarrow.parquet as pq

    tipo = str(pq.read_schema(ruta_parquet).field("prediccion").type)
    if tipo not in TOLERANCIA_REPRODUCCION:
        raise ValueError(f"tipo de predicción sin tolerancia definida: {tipo}")
    return TOLERANCIA_REPRODUCCION[tipo]


def puntaje_riesgo(prediccion: pd.Series | np.ndarray, objetivo_modelado: str) -> np.ndarray:
    """Mayor = más riesgo: −variación en trayectoria, probabilidad de `pobre_th` en clasificación."""
    valores = np.asarray(prediccion, dtype=float)
    return -valores if objetivo_modelado == "trayectoria" else valores


def en_decil_riesgo(prediccion: pd.Series | np.ndarray, objetivo_modelado: str,
                    fraccion: float = FRACCION_RIESGO) -> np.ndarray:
    """Máscara del `fraccion` de mayor riesgo (puntaje ≥ cuantil 1 − `fraccion`, mismo corte que el 11)."""
    puntaje = puntaje_riesgo(prediccion, objetivo_modelado)
    return puntaje >= np.quantile(puntaje, 1 - fraccion)


def comparar_reproduccion(guardado: pd.DataFrame, recalculado: pd.DataFrame, objetivo_modelado: str,
                          tolerancia: float) -> dict:
    """Diagnóstico de reproducción entre dos tablas (`CLAVE_PAR`, `conjunto_evaluacion`, `prediccion`)."""
    claves = [*CLAVE_PAR, "conjunto_evaluacion"]
    unidas = guardado[[*claves, "prediccion"]].merge(recalculado[[*claves, "prediccion"]], on=claves, how="outer",
                                                      suffixes=("_guardada", "_recalculada"), indicator=True)
    comunes = unidas[unidas["_merge"] == "both"]
    a, b = comunes["prediccion_guardada"].to_numpy(float), comunes["prediccion_recalculada"].to_numpy(float)
    delta = np.abs(a - b)
    resultado = {"n_guardado": len(guardado), "n_recalculado": len(recalculado), "n_comunes": len(comunes),
                 "max_abs_delta": float(delta.max()) if len(delta) else np.nan,
                 "media_abs_delta": float(delta.mean()) if len(delta) else np.nan, "tolerancia": tolerancia}
    resultado["reproduce"] = bool(len(comunes) == len(guardado) == len(recalculado) and len(delta)
                                  and resultado["max_abs_delta"] <= tolerancia)
    if not resultado["reproduce"] and len(comunes) > 1:
        alto_a, alto_b = en_decil_riesgo(a, objetivo_modelado), en_decil_riesgo(b, objetivo_modelado)
        resultado.update(correlacion=float(np.corrcoef(a, b)[0, 1]),
                         jaccard_top10=float((alto_a & alto_b).sum() / (alto_a | alto_b).sum()))
    return resultado


def reentrenar_fold(pares: pd.DataFrame, configuracion: mo.Configuracion, anio_test: int,
                    guardado: pd.DataFrame, tolerancia: float) -> tuple[mo.ModeloAjustado | None, dict]:
    """Reentrena `configuracion` en el fold `anio_test` y compara su predicción con `guardado` (el
    `data.parquet` del fold). Devuelve el modelo y el diagnóstico de `comparar_reproduccion`."""
    # Sin `@solo_train`: `guardado` trae `ANO4_t` pero no la fecha de destino; el candado va sobre `pares`.
    va.exigir_sin_holdout(pares)
    if configuracion.criterio_imputacion == "imputacion_excluye_reponderado_propension":
        raise ValueError("el nivel de propensión necesita pesos externos: no se reentrena acá")
    train, test = mo.datos_fold_configuracion(pares, anio_test, configuracion)
    peso = mo.peso_train_fold(pares, anio_test, train, configuracion)
    modelo = mo.entrenar_fold(train, configuracion, peso=peso)
    if modelo is None:
        return None, {"reproduce": False, "error": "sin validación interna"}
    recalculado = mo.tabla_predicciones(test, train, mo.predecir(modelo, test), configuracion, anio_test)
    return modelo, comparar_reproduccion(guardado, recalculado, configuracion.objetivo_modelado, tolerancia)


def guardar_referencia(raiz: Path, configuracion: mo.Configuracion, anio_test: int, modelo: mo.ModeloAjustado,
                       verificacion: dict, manifest_origen: dict) -> Path:
    """Guarda el booster reentrenado y su verificación en
    `raiz/referencia_bloque_c/{objetivo}/h={h}/configuracion={id}/fold={anio}/`."""
    directorio = directorio_final(Path(raiz) / SUBCARPETA_REFERENCIAS, configuracion)
    if not (directorio / "manifest.json").exists():
        _escribir_json(directorio / "manifest.json", {**manifest_origen, "capa": "08_modelo_final",
                                                      "reentrenado_desde": manifest_origen["notebook_origen"]})
    fold = directorio / f"fold={anio_test}"
    fold.mkdir(parents=True, exist_ok=True)
    modelo.estimador.save_model(str(fold / "modelo.txt"))
    _escribir_json(fold / "ajuste.json", {**modelo.info, "verificacion": verificacion,
                                          "lightgbm_version": lgb.__version__})
    return fold
