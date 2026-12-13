"""Tests de `curva_aprendizaje`: universo del train, submuestreo determinista por vivienda,
mismas filas de test, train sin holdout ni embargo, evaluación y regla de lectura."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import curva_aprendizaje as ca
import modelos as mo
import validacion as va
from test_modelos import COLUMNAS, HIPER, _pares


@pytest.fixture(scope="module")
def pares_h1():
    return _pares(1, por_trimestre=25)


@pytest.fixture(autouse=True)
def _sin_git(monkeypatch):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")


def _configuracion(objetivo="trayectoria", semillas=(11, 12)):
    return mo.Configuracion(objetivo, "simetrica", 1, "gradient_boosting", "imputacion_excluye", COLUMNAS, HIPER,
                            semillas=tuple(semillas))


def test_datos_fold_universo_filtra_origen_y_respeta_embargo(pares_h1):
    configuracion = _configuracion()
    completo, test = ca.datos_fold_universo(pares_h1, 2020, configuracion)
    reciente, test_reciente = ca.datos_fold_universo(pares_h1, 2020, configuracion, ca.UNIVERSO_RECIENTE)
    assert (reciente["ANO4_t"] >= 2016).all() and set(reciente.index) < set(completo.index)
    assert test.index.equals(test_reciente.index)
    destino = va.indice_trimestre(reciente["ANO4_th"], reciente["TRIMESTRE_th"])
    assert destino.max() < 2020 * 4
    with pytest.raises(ValueError):
        ca.datos_fold_universo(pares_h1, 2020, configuracion, "universo_1990")


def test_datos_fold_universo_rechaza_holdout():
    pares = _pares(1, por_trimestre=5)
    holdout = pares.iloc[:1].assign(ANO4_t=2023, ANO4_th=2023)
    with pytest.raises(va.FugaHoldoutError):
        ca.datos_fold_universo(pd.concat([pares, holdout], ignore_index=True), 2020, _configuracion())


def test_uniforme_vivienda_no_depende_de_las_otras_filas(pares_h1):
    u = ca.uniforme_vivienda(pares_h1, 0)
    u_parcial = ca.uniforme_vivienda(pares_h1.iloc[::3], 0)
    assert np.allclose(u.iloc[::3].to_numpy(), u_parcial.to_numpy())
    assert not np.allclose(u.to_numpy(), ca.uniforme_vivienda(pares_h1, 1).to_numpy())
    assert u.between(0, 1).all()


def test_submuestra_fraccion_anidada_y_sin_viviendas_partidas(pares_h1):
    muestras = [ca.submuestra_fraccion(pares_h1, f, 0) for f in ca.FRACCIONES]
    for chica, grande in zip(muestras, muestras[1:]):
        assert set(chica.index) <= set(grande.index)
    vivienda = pares_h1[va.CLAVE_VIVIENDA].astype(str).agg("|".join, axis=1)
    elegidas = set(vivienda[muestras[1].index])
    assert set(vivienda[vivienda.isin(elegidas)].index) == set(muestras[1].index)
    assert ca.submuestra_fraccion(pares_h1, 0.25, 0).index.equals(muestras[1].index)


def test_submuestra_n_iguala_n_con_viviendas_enteras(pares_h1):
    n = 700
    muestra = ca.submuestra_n(pares_h1, n, 2)
    vivienda = pares_h1[va.CLAVE_VIVIENDA].astype(str).agg("|".join, axis=1)
    maximo_por_vivienda = int(vivienda.value_counts().max())
    assert n <= len(muestra) < n + maximo_por_vivienda
    elegidas = set(vivienda[muestra.index])
    assert set(vivienda[vivienda.isin(elegidas)].index) == set(muestra.index)
    with pytest.raises(ValueError):
        ca.submuestra_n(pares_h1, len(pares_h1) + 1, 0)


def test_desvio_trimestre_suma_cero(pares_h1):
    tabla = ca.desvio_trimestre(pares_h1, ca.submuestra_fraccion(pares_h1, 0.5, 0))
    assert abs(tabla["diferencia_pp"].sum()) < 1e-9


def test_parametros_variante_cambia_el_id():
    configuracion = _configuracion()
    base = va.id_parametros(ca.parametros_variante(configuracion))
    assert base == va.id_parametros({**configuracion.parametros()})
    ids = {base, va.id_parametros(ca.parametros_variante(configuracion, ca.UNIVERSO_RECIENTE)),
           va.id_parametros(ca.parametros_variante(configuracion, submuestra={"fraccion": 0.1, "extraccion": 0})),
           va.id_parametros(ca.parametros_variante(configuracion, sensibilidad="grilla_reelegida"))}
    assert len(ids) == 4


def test_correr_variante_escribe_y_reanuda_con_las_mismas_filas_de_test(pares_h1, tmp_path):
    configuracion = _configuracion()
    tablas = {}
    for universo in (ca.UNIVERSO_COMPLETO, ca.UNIVERSO_RECIENTE):
        parametros = ca.parametros_variante(configuracion, universo)
        train, test = ca.datos_fold_universo(pares_h1, 2021, configuracion, universo)
        registro = ca.correr_variante(pares_h1, 2021, configuracion, parametros, train, test, tmp_path, Path("."),
                                      "test")
        assert not registro["reanudado"] and registro["n_train"] == len(train)
        assert ca.correr_variante(pares_h1, 2021, configuracion, parametros, train, test, tmp_path, Path("."),
                                  "test")["reanudado"]
        tablas[universo] = ca.leer_variante(tmp_path, parametros)
        assert pd.read_parquet(mo.ruta_fold(ca.directorio_variante(tmp_path, parametros), 2021))[
            "prediccion"].dtype == np.float32
    alineado = ca.alinear_variantes(tablas)
    assert len(alineado) == len(tablas[ca.UNIVERSO_COMPLETO])
    with pytest.raises(ValueError):
        ca.alinear_variantes({"a": tablas[ca.UNIVERSO_COMPLETO], "b": tablas[ca.UNIVERSO_RECIENTE].iloc[1:]})


def test_diferencia_contraste_pareada_y_contra_valor_unico():
    valores = {"a0": 1.0, "a1": 2.0, "a2": 6.0, "b0": 0.5, "b1": 1.0, "b2": 1.0, "u": 1.5}
    assert ca.diferencia_contraste(valores, ["a0", "a1", "a2"], ["b0", "b1", "b2"]) == 1.0
    assert ca.diferencia_contraste(valores, ["a0", "a1", "a2"], ["u"]) == 0.5
    assert ca.diferencia_contraste(valores, ["u"], ["b0", "b1", "b2"]) == 0.5


def test_evaluar_fold_contraste_igual_a_diferencia_observada():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n).astype(float)
    alineado = pd.DataFrame({"y_observado": y, "A": np.clip(0.3 + 0.4 * y + rng.normal(0, 0.1, n), 0.01, 0.99),
                             "B": np.full(n, y.mean())})
    vivienda = pd.DataFrame({"CODUSU": [f"V{i // 2}" for i in range(n)], "AGLOMERADO_t": 1})
    tabla = ca.evaluar_fold(alineado, ["A", "B"], "entrada", [("A_menos_B", ["A"], ["B"])], vivienda, n_boot=50)
    valor = tabla.set_index(["variante", "metrica"])["valor"]
    assert valor[("A_menos_B", "log_loss")] == pytest.approx(valor[("A", "log_loss")] - valor[("B", "log_loss")])
    fila = tabla[(tabla["variante"] == "A_menos_B") & (tabla["metrica"] == "log_loss")].iloc[0]
    assert fila["ic95_high"] < 0


def test_marcar_y_clasificar_siguen_la_regla():
    assert ca.marcar_fold(-0.01, -0.02, -0.005, 0.002, "log_loss") == "mejora"
    assert ca.marcar_fold(-0.001, -0.02, -0.0005, 0.002, "log_loss") == "dentro"
    assert ca.marcar_fold(0.01, 0.005, 0.02, 0.002, "auc_roc") == "mejora"
    assert ca.marcar_fold(-0.01, -0.02, -0.005, 0.002, "auc_roc") == "empeora"
    marcas = pd.Series(["mejora", "mejora", "mejora", "empeora"])
    assert ca.clasificar_contraste(marcas, pd.Series([-1, -1, -1, 1.0]), "rmse") == "mejora"
    assert ca.clasificar_contraste(pd.Series(["mejora", "mejora", "dentro", "dentro"]),
                                   pd.Series([-1, -1, 0, 0.0]), "rmse") == "no distinguible"
    assert ca.meseta(pd.Series([0.001, 0.003, -0.0005]), pd.Series([0.002, 0.002, 0.002]))


def test_banda_k5_usa_la_mayor_si_el_fold_no_tiene_propia():
    banda = pd.DataFrame({"objetivo_modelado": "entrada", "h": 1, "anio_test": [2021, 2022], "k": 5,
                          "metrica": "log_loss", "p95": [0.001, 0.003]})
    assert ca.banda_k5(banda, "entrada", 1, 2021, "log_loss") == 0.001
    assert ca.banda_k5(banda, "entrada", 1, 2010, "log_loss") == 0.003
    assert np.isnan(ca.banda_k5(banda, "trayectoria", 1, 2021, "diferencia_media_predicha"))
    assert ca.banda_combinada(0.003, 0.004) == pytest.approx(0.005)
    assert ca.p95_extracciones([1.0]) == 0.0


def test_elegir_grilla_marca_la_menor_perdida(pares_h1):
    train, _ = ca.datos_fold_universo(pares_h1, 2021, _configuracion())
    tabla = ca.elegir_grilla(train, _configuracion(), mo.GRILLA_GB[:2])
    assert len(tabla) == 2 and tabla["elegida"].sum() >= 1
    assert tabla.loc[tabla["elegida"], "perdida_validacion"].min() == tabla["perdida_validacion"].min()


def test_sesgo_marca_por_valor_absoluto_y_signo_sin_direccion():
    rng = np.random.default_rng(1)
    n = 2000
    y = (rng.random(n) < 0.3).astype(float)
    vivienda = pd.DataFrame({"CODUSU": [f"V{i // 2}" for i in range(n)], "AGLOMERADO_t": 1})
    # A predice 0,20 y B 0,27 contra una tasa de ~0,30: los dos sesgos son negativos y Δ con signo es negativo,
    # pero A se aleja de la tasa.
    alineado = pd.DataFrame({"y_observado": y, "A": np.full(n, 0.20), "B": np.full(n, 0.27)})
    tabla = ca.evaluar_fold(alineado, ["A", "B"], "entrada", [("A_menos_B", ["A"], ["B"])], vivienda, n_boot=100)
    fila = tabla[tabla["variante"] == "A_menos_B"].set_index("metrica")
    con_signo, absoluto = fila.loc[ca.METRICA_SESGO], fila.loc[ca.METRICA_SESGO_ABSOLUTO]
    assert con_signo["valor"] < 0 < absoluto["valor"]
    assert ca.marcar_fold(absoluto["valor"], absoluto["ic95_low"], absoluto["ic95_high"], 0.001,
                          ca.METRICA_SESGO_ABSOLUTO) == "empeora"
    assert ca.marcar_fold(con_signo["valor"], con_signo["ic95_low"], con_signo["ic95_high"], 0.001,
                          ca.METRICA_SESGO) == ca.SIN_DIRECCION


def test_banda_k5_del_sesgo_absoluto_es_la_del_sesgo_con_signo():
    banda = pd.DataFrame({"objetivo_modelado": "entrada", "h": 1, "anio_test": [2021], "k": 5,
                          "metrica": ca.METRICA_SESGO, "p95": [0.004]})
    assert ca.banda_k5(banda, "entrada", 1, 2021, ca.METRICA_SESGO_ABSOLUTO) == 0.004
