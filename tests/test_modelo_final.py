"""Tests de `modelo_final`: train final sin holdout, hash del train, guardado y carga
verificada del GB final, configuración desde manifest y verificación de reproducción."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

import modelo_final as mf
import modelos as mo
import validacion as va
from features import CLAVE_PAR
from test_modelos import COLUMNAS, HIPER, _pares


@pytest.fixture(scope="module")
def pares_h1():
    return _pares(1, por_trimestre=25)


@pytest.fixture(autouse=True)
def _sin_git(monkeypatch):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")


def _configuracion(objetivo="trayectoria", criterio="imputacion_excluye", semillas=(11, 12)):
    return mo.Configuracion(objetivo, "simetrica", 1, "gradient_boosting", criterio, COLUMNAS, HIPER,
                            semillas=tuple(semillas))


def test_train_final_hasta_2022t4_y_por_criterio(pares_h1):
    train = mf.train_final(pares_h1, _configuracion())
    destino = va.indice_trimestre(train["ANO4_th"], train["TRIMESTRE_th"])
    assert destino.max() == va.INDICE_ULTIMO_DESTINO_TRAIN
    assert train["par_valido_c"].all()
    conserva = mf.train_final(pares_h1, _configuracion(criterio="imputacion_conserva"))
    assert len(conserva) > len(train)
    entrada = mf.train_final(pares_h1, _configuracion(objetivo="entrada"))
    assert not entrada["pobre_t"].any()


def test_train_final_rechaza_holdout(pares_h1):
    con_holdout = pd.concat([pares_h1, pares_h1.tail(1).assign(ANO4_t=2023, ANO4_th=2023)], ignore_index=True)
    with pytest.raises(va.FugaHoldoutError):
        mf.train_final(con_holdout, _configuracion())


def test_hash_train_no_depende_del_orden_y_cambia_con_las_filas(pares_h1):
    train = mf.train_final(pares_h1, _configuracion())
    assert mf.hash_train(train) == mf.hash_train(train.sample(frac=1, random_state=0))
    assert mf.hash_train(train) != mf.hash_train(train.iloc[1:])


def test_guardar_y_cargar_final_verificado(pares_h1, tmp_path):
    configuracion = _configuracion()
    ajuste = mf.entrenar_y_guardar_final(pares_h1, configuracion, tmp_path, Path("."), "test")
    assert not ajuste["reanudado"] and ajuste["lightgbm_version"] == lgb.__version__
    directorio = mf.directorio_final(tmp_path, configuracion)
    assert sorted(p.name for p in directorio.glob("modelo_semilla=*.txt")) == ["modelo_semilla=11.txt",
                                                                               "modelo_semilla=12.txt"]
    modelo = mf.cargar_modelo_final(tmp_path, configuracion, pares_h1)
    train = mf.train_final(pares_h1, configuracion)
    recien = mo.entrenar_fold(train, configuracion)
    np.testing.assert_array_equal(mo.predecir(modelo, train).to_numpy(), mo.predecir(recien, train).to_numpy())
    assert mf.entrenar_y_guardar_final(pares_h1, configuracion, tmp_path, Path("."), "test")["reanudado"]


def test_cargar_final_falla_si_cambia_el_train_la_version_o_el_id(pares_h1, tmp_path):
    configuracion = _configuracion()
    mf.entrenar_y_guardar_final(pares_h1, configuracion, tmp_path, Path("."), "test")
    with pytest.raises(mf.ModeloFinalError):
        mf.cargar_modelo_final(tmp_path, configuracion, pares_h1.iloc[5:])
    with pytest.raises(mf.ModeloFinalError):
        mf.entrenar_y_guardar_final(pares_h1.iloc[5:], configuracion, tmp_path, Path("."), "test")
    ruta = mf.directorio_final(tmp_path, configuracion) / "ajuste.json"
    ajuste = json.loads(ruta.read_text())
    ruta.write_text(json.dumps({**ajuste, "lightgbm_version": "0.0"}))
    with pytest.raises(mf.ModeloFinalError):
        mf.cargar_modelo_final(tmp_path, configuracion, pares_h1)
    with pytest.raises(mf.ModeloFinalError):
        mf.cargar_modelo_final(tmp_path, _configuracion(semillas=(13, 14)), pares_h1)


def test_train_final_universo_2016_filtra_origen_y_cambia_id(pares_h1):
    configuracion = _configuracion()
    completo = mf.train_final(pares_h1, configuracion)
    u1 = mf.train_final(pares_h1, configuracion, "universo_2016_2025")
    assert (u1["ANO4_t"] >= 2016).all() and 0 < len(u1) < len(completo)
    assert set(u1.index) <= set(completo.index)
    assert mf.id_final(configuracion) == mo.id_configuracion(configuracion)
    assert mf.id_final(configuracion, "universo_2016_2025") != mo.id_configuracion(configuracion)
    with pytest.raises(ValueError):
        mf.train_final(pares_h1, configuracion, "universo_1990")


def test_guardar_y_cargar_final_por_universo(pares_h1, tmp_path):
    configuracion = _configuracion()
    mf.entrenar_y_guardar_final(pares_h1, configuracion, tmp_path, Path("."), "test", universo="universo_2016_2025")
    directorio = mf.directorio_final(tmp_path, configuracion, "universo_2016_2025")
    manifest = json.loads((directorio / "manifest.json").read_text())
    ajuste = json.loads((directorio / "ajuste.json").read_text())
    assert manifest["parametros"]["universo"] == ajuste["universo"] == "universo_2016_2025"
    assert manifest["configuracion_id"] == mf.id_final(configuracion, "universo_2016_2025")
    modelo = mf.cargar_modelo_final(tmp_path, configuracion, pares_h1, universo="universo_2016_2025")
    train = mf.train_final(pares_h1, configuracion, "universo_2016_2025")
    assert ajuste["hash_train"] == mf.hash_train(train) and modelo.info["n_train"] == len(train)
    with pytest.raises(mf.ModeloFinalError):
        mf.cargar_modelo_final(tmp_path, configuracion, pares_h1)
    ruta = directorio / "ajuste.json"
    ruta.write_text(json.dumps({**ajuste, "universo": "universo_2003_2025"}))
    with pytest.raises(mf.ModeloFinalError):
        mf.cargar_modelo_final(tmp_path, configuracion, pares_h1, universo="universo_2016_2025")


def test_cargar_final_sin_universo_en_ajuste_es_el_por_defecto(pares_h1, tmp_path):
    configuracion = _configuracion()
    mf.entrenar_y_guardar_final(pares_h1, configuracion, tmp_path, Path("."), "test")
    ruta = mf.directorio_final(tmp_path, configuracion) / "ajuste.json"
    ajuste = json.loads(ruta.read_text())
    ajuste.pop("universo")
    ruta.write_text(json.dumps(ajuste))
    mf.cargar_modelo_final(tmp_path, configuracion, pares_h1)


def test_configuracion_desde_manifest_reproduce_el_id():
    configuracion = _configuracion(semillas=())
    manifest = {"configuracion_id": mo.id_configuracion(configuracion), "parametros": configuracion.parametros()}
    assert mf.configuracion_desde_manifest(manifest) == configuracion
    with pytest.raises(mf.ModeloFinalError):
        mf.configuracion_desde_manifest({**manifest, "configuracion_id": "otro"})
    alterado = {**manifest["parametros"], "parametros_gb_fijos": {**mo.PARAMETROS_GB_FIJOS, "num_threads": 1}}
    with pytest.raises(mf.ModeloFinalError):
        mf.configuracion_desde_manifest({**manifest, "parametros": alterado})


def test_reentrenar_fold_reproduce_lo_escrito_y_detecta_diferencias(pares_h1, tmp_path):
    configuracion = _configuracion(semillas=())
    mo.correr_configuracion(pares_h1, [2016], configuracion, tmp_path, Path("."), "test")
    ruta = mo.ruta_fold(mo.directorio_configuracion(tmp_path, configuracion, mo.id_configuracion(configuracion)), 2016)
    guardado = pd.read_parquet(ruta)
    tolerancia = mf.tolerancia_reproduccion(ruta)
    assert tolerancia == 1e-9
    modelo, verificacion = mf.reentrenar_fold(pares_h1, configuracion, 2016, guardado, tolerancia)
    assert verificacion["reproduce"] and verificacion["max_abs_delta"] == 0
    alterado = guardado.assign(prediccion=guardado["prediccion"] + 1e-6)
    diagnostico = mf.comparar_reproduccion(alterado, guardado, "trayectoria", tolerancia)
    assert not diagnostico["reproduce"]
    assert {"correlacion", "jaccard_top10"} <= set(diagnostico)
    fold = mf.guardar_referencia(tmp_path / "final", configuracion, 2016, modelo, verificacion,
                                 {"notebook_origen": "test", "configuracion_id": mo.id_configuracion(configuracion)})
    assert (fold / "modelo.txt").exists() and len(mf.cargar_boosters(fold)) == 1


def test_decil_riesgo_usa_el_signo_del_objetivo():
    prediccion = np.arange(100, dtype=float)
    assert mf.en_decil_riesgo(prediccion, "entrada")[-10:].all()
    assert mf.en_decil_riesgo(prediccion, "trayectoria")[:10].all()
    assert mf.en_decil_riesgo(prediccion, "entrada").sum() == 10
