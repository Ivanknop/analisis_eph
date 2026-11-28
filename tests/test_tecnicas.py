"""Tests de `tecnicas` (bloque A'): candado del holdout, entradas por técnica, ajuste y
predicción, escritura compacta sin modelos, ids de los bloques previos, decaimiento,
cuantiles y alerta."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import modelos as mo
import tecnicas as tc
import validacion as va
from test_modelos import COLUMNAS, _pares

FUNCIONES_TECNICAS = ["ajustar_cuantiles_decil", "ajustar_tecnica", "ajustar_tecnica_con_avisos",
                      "elegir_hiperparametros_tecnica",
                      "matrices_tecnica", "medir_costo", "perdida_validacion_fold"]
HIPER_PRUEBA = {
    "arbol_decision": {"max_depth": 3, "min_samples_leaf": 20},
    "knn": {"n_vecinos": 15, "ponderacion": "distancia"},
    "random_forest": {"max_features": 0.5, "min_samples_leaf": 5},
    "xgboost": {"max_depth": 3, "min_child_weight": 5, "colsample_bytree": 0.9},
    "ebm": {"interactions": 0, "max_leaves": 2},
    "perceptron": {"capas": (8,), "alpha": 1e-4, "learning_rate_init": 3e-3},
    "gb_cuantilico": {"num_leaves": 7, "min_data_in_leaf": 20, "feature_fraction": 0.9, "cuantil": 0.1},
    "gb_decaimiento": {"num_leaves": 7, "min_data_in_leaf": 20, "feature_fraction": 0.9, "vida_media": 2.0},
}
DEPENDENCIA = {"xgboost": "xgboost", "ebm": "interpret"}
IDS_X_PRINCIPAL = {("trayectoria", 1): "f5c8447e961c", ("trayectoria", 4): "6f67a05595d8",
                   ("entrada", 1): "613b3a432e72", ("entrada", 4): "67be55e15b3f",
                   ("permanencia", 1): "68366b80dc4b", ("permanencia", 4): "f5d1d290ff37"}


@pytest.fixture(scope="module")
def pares_h1():
    return _pares(1)


def _configuracion(tecnica: str, objetivo: str = "trayectoria", semillas: tuple = (), **cambios) -> mo.Configuracion:
    if tecnica in DEPENDENCIA:
        pytest.importorskip(DEPENDENCIA[tecnica])
    hiper = {**HIPER_PRUEBA[tecnica], **cambios}
    if objetivo != "trayectoria":
        hiper.pop("cuantil", None)
    return mo.Configuracion(objetivo, "simetrica", 1, tecnica, "imputacion_excluye", COLUMNAS,
                            tuple(sorted(hiper.items())), semillas=semillas)


def _fold(pares: pd.DataFrame, configuracion: mo.Configuracion, anio: int = 2021):
    return mo.datos_fold_configuracion(pares, anio, configuracion)


@pytest.mark.parametrize("nombre", FUNCIONES_TECNICAS)
@pytest.mark.parametrize("particion", ["holdout", "embargo"])
def test_funciones_de_tecnicas_rechazan_holdout_y_embargo(nombre, particion):
    origen, destino = {"holdout": ((2024, 1), (2024, 2)), "embargo": ((2022, 4), (2023, 1))}[particion]
    fuera = pd.DataFrame({"ANO4_t": [origen[0]], "TRIMESTRE_t": [origen[1]], "ANO4_th": [destino[0]],
                          "TRIMESTRE_th": [destino[1]]})
    with pytest.raises(va.FugaHoldoutError):
        va.FUNCIONES_SOLO_TRAIN[nombre](fuera)


def test_todas_las_tecnicas_nuevas_pasan_por_el_registro_con_candado():
    assert set(mo.TECNICAS_EXTRA) == set(tc.TECNICAS_NUEVAS) == set(tc.ENTRADA) == set(tc.K_TECNICA)
    for ajustar, _ in mo.TECNICAS_EXTRA.values():
        assert ajustar is va.FUNCIONES_SOLO_TRAIN["ajustar_tecnica_con_avisos"]


# El lote del perceptrón (1024) supera el tamaño de los trains sintéticos: sklearn lo recorta y avisa.
pytestmark = pytest.mark.filterwarnings("ignore:Got `batch_size`")


@pytest.mark.parametrize("objetivo", ["trayectoria", "entrada"])
@pytest.mark.parametrize("tecnica", tc.TECNICAS_NUEVAS)
def test_tecnica_ajusta_predice_y_es_determinista(pares_h1, tecnica, objetivo):
    if tecnica == "gb_cuantilico" and objetivo != "trayectoria":
        pytest.skip("el cuantílico es solo de trayectoria")
    configuracion = _configuracion(tecnica, objetivo)
    train, test = _fold(pares_h1, configuracion)
    a = mo.predecir(mo.entrenar_fold(train, configuracion), test)
    b = mo.predecir(mo.entrenar_fold(train, configuracion), test)
    assert a.notna().all() and a.index.equals(test.index)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)
    if objetivo == "entrada":
        recorte = tc.RECORTE_FRECUENCIA if tecnica in tc.PREDICEN_FRECUENCIA else tc.RECORTE_PROBABILIDAD
        assert a.between(recorte, 1 - recorte).all()
        assert np.isfinite(va.metricas_clasificacion(test["pobre_th"].astype(float), a.astype("float32"))["log_loss"])


@pytest.mark.parametrize("tecnica", ["knn", "perceptron", "arbol_decision"])
def test_prediccion_de_un_par_no_depende_del_resto_del_test(pares_h1, tecnica):
    configuracion = _configuracion(tecnica)
    train, test = _fold(pares_h1, configuracion)
    modelo = mo.entrenar_fold(train, configuracion)
    alterado = test.iloc[:50].copy()
    completo = mo.predecir(modelo, test).iloc[:50]
    np.testing.assert_allclose(mo.predecir(modelo, alterado), completo, rtol=1e-5, atol=1e-6)


def test_preprocesamiento_se_estima_solo_en_la_parte_de_ajuste(pares_h1):
    configuracion = _configuracion("knn")
    train, test = _fold(pares_h1, configuracion)
    desplazado = test.assign(ratio_linea_pobreza_t=test["ratio_linea_pobreza_t"] + 100)
    tipos = mo.clasificar_columnas_lineal(train, list(COLUMNAS))
    solo_train = va.ajustar_preprocesamiento_lineal(train, tipos["share"], tipos["continua"], tipos["binaria"],
                                                    tipos["categorica"])
    for otras in ((test,), (desplazado,)):
        _, _, preprocesamiento = tc.matrices_tecnica(train, list(COLUMNAS), "knn", otras)
        pd.testing.assert_series_equal(preprocesamiento["media"], solo_train["media"])
        pd.testing.assert_series_equal(preprocesamiento["desvio"], solo_train["desvio"])
        assert preprocesamiento["numericas"] == solo_train["numericas"]


def test_x_arbol_one_hot_de_niveles_fijos(pares_h1):
    x = tc.preparar_x_arbol(pares_h1.iloc[:30], list(COLUMNAS))
    niveles = [f"situacion_laboral_t=={n}" for n in mo.NIVELES_CATEGORICOS["situacion_laboral_t"]]
    assert set(niveles) | {f"era=={e}" for e in mo.NIVELES_CATEGORICOS["era"]} <= set(x.columns)
    assert (x.dtypes == "float32").all() and x["share_precario_A_t"].isna().any()
    assert list(x.columns) == list(tc.preparar_x_arbol(pares_h1.iloc[30:40], list(COLUMNAS)).columns)


def test_submuestra_knn_fija_y_acotada():
    a, b = tc.submuestra_knn(1000, 100, 7), tc.submuestra_knn(1000, 100, 7)
    assert len(a) == 100 == len(set(a)) and (a == b).all() and (np.diff(a) > 0).all()
    assert (tc.submuestra_knn(50, 100, 7) == np.arange(50)).all() and (tc.submuestra_knn(50, None, 7) == np.arange(50)).all()


def test_knn_rechaza_pesos_distintos_de_uno(pares_h1):
    configuracion = _configuracion("knn")
    train, _ = _fold(pares_h1, configuracion)
    with pytest.raises(ValueError):
        tc.ajustar_tecnica(train, configuracion, pd.Series(2.0, index=train.index))


def test_peso_decaimiento():
    pares = pd.DataFrame({"ANO4_t": [2020, 2018, 2016, 2019], "TRIMESTRE_t": [4, 4, 4, 2]})
    np.testing.assert_allclose(tc.peso_decaimiento(pares, 2.0), [1.0, 0.5, 0.25, 0.5 ** 0.75])
    assert (tc.peso_decaimiento(pares, None) == 1.0).all()


def test_decaimiento_infinito_reproduce_el_gb_y_el_finito_no(pares_h1):
    semillas = mo.SEMILLAS_BLOQUE_D[:2]
    hiper = {k: v for k, v in HIPER_PRUEBA["gb_decaimiento"].items() if k != "vida_media"}
    gb = mo.Configuracion("trayectoria", "simetrica", 1, "gradient_boosting", "imputacion_excluye", COLUMNAS,
                          tuple(sorted(hiper.items())), semillas=semillas)
    train, test = _fold(pares_h1, gb)
    referencia = mo.predecir(mo.entrenar_fold(train, gb), test)
    infinito = mo.predecir(mo.entrenar_fold(train, _configuracion("gb_decaimiento", semillas=semillas, vida_media=None)), test)
    finito = mo.predecir(mo.entrenar_fold(train, _configuracion("gb_decaimiento", semillas=semillas, vida_media=1.0)), test)
    np.testing.assert_allclose(infinito, referencia, rtol=1e-9)
    assert not np.allclose(finito, referencia)


def test_semillas_promedian_y_cambian_la_prediccion(pares_h1):
    s1, s2 = mo.SEMILLAS_BLOQUE_D[:2]
    train, test = _fold(pares_h1, _configuracion("random_forest"))
    por_semilla = [mo.predecir(mo.entrenar_fold(train, _configuracion("random_forest", semillas=(s,))), test)
                   for s in (s1, s2)]
    promedio = mo.predecir(mo.entrenar_fold(train, _configuracion("random_forest", semillas=(s1, s2))), test)
    assert not np.allclose(por_semilla[0], por_semilla[1])
    np.testing.assert_allclose(promedio, (por_semilla[0] + por_semilla[1]) / 2, rtol=1e-9)


def test_cuantiles_ordenados_en_promedio(pares_h1):
    train, test = _fold(pares_h1, _configuracion("gb_cuantilico"))
    p10, p90 = (mo.predecir(mo.entrenar_fold(train, _configuracion("gb_cuantilico", cuantil=q)), test) for q in (0.1, 0.9))
    y = test["variacion_simetrica"].to_numpy()
    assert p10.mean() < p90.mean()
    assert 0.6 < tc.cobertura_intervalo(y, p10, p90)["cobertura"] < 0.95


@pytest.mark.parametrize("tecnica", ["arbol_decision", "knn", "perceptron"])
def test_correr_compacto_escribe_float32_zstd_sin_modelos_y_reanuda(pares_h1, tmp_path, monkeypatch, tecnica):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")
    configuracion = _configuracion(tecnica, "entrada")
    registro = mo.correr_configuracion(pares_h1, [2016, 2021], configuracion, tmp_path, Path("."), "test", compacto=True)
    assert "error" not in registro or registro["error"].isna().all()
    directorio = mo.directorio_configuracion(tmp_path, configuracion, mo.id_configuracion(configuracion))
    esquema = pq.ParquetFile(mo.ruta_fold(directorio, 2021))
    assert str(esquema.schema_arrow.field("prediccion").type) == "float" == str(esquema.schema_arrow.field("y_observado").type)
    assert {esquema.metadata.row_group(0).column(i).compression for i in range(esquema.metadata.num_columns)} == {"ZSTD"}
    assert not [r for r in directorio.rglob("*") if r.name.startswith("modelo")]
    assert sorted(r.name for r in (directorio / "fold=2021").iterdir()) == ["ajuste.json", "data.parquet"]
    assert len(mo.leer_predicciones(tmp_path, configuracion))
    reanudado = mo.correr_configuracion(pares_h1, [2016, 2021], configuracion, tmp_path, Path("."), "test", compacto=True)
    assert reanudado["reanudado"].all() and "segundos_prediccion" in registro


def test_sin_compacto_la_escritura_no_cambia(pares_h1, tmp_path, monkeypatch):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")
    configuracion = mo.Configuracion("trayectoria", "simetrica", 1, "decil_ratio", "imputacion_excluye", COLUMNAS)
    mo.correr_configuracion(pares_h1, [2021], configuracion, tmp_path, Path("."), "test")
    ruta = mo.ruta_fold(mo.directorio_configuracion(tmp_path, configuracion, mo.id_configuracion(configuracion)), 2021)
    esquema = pq.ParquetFile(ruta)
    assert str(esquema.schema_arrow.field("prediccion").type) == "double"
    assert esquema.metadata.row_group(0).column(0).compression == "SNAPPY"


def test_ids_de_x_principal_del_bloque_d_no_cambian():
    for (objetivo, h), esperado in IDS_X_PRINCIPAL.items():
        assert mo.id_configuracion(tc.configuracion_referencia(objetivo, h)) == esperado


def test_configuracion_tecnica_usa_x_principal_y_el_hash_distingue_hiperparametros():
    a = tc.configuracion_tecnica("arbol_decision", "entrada", 4, tc.GRILLAS["arbol_decision"][0])
    b = tc.configuracion_tecnica("arbol_decision", "entrada", 4, tc.GRILLAS["arbol_decision"][1])
    assert list(a.columnas) == mo.columnas_x_principal("entrada", 4) and a.version_x == mo.X_PRINCIPAL_VERSION[("entrada", 4)]
    assert a.criterio_imputacion == "imputacion_excluye" and mo.id_configuracion(a) != mo.id_configuracion(b)
    lineal = tc.configuracion_tecnica("lineal_regularizado", "permanencia", 4)
    assert lineal.penalizacion == mo.PENALIZACION_LINEAL[("permanencia", 4)] and lineal.hiperparametros == ()
    assert mo.id_configuracion(lineal) != mo.id_configuracion(
        next(c for c in mo.configuraciones_bloque_a("permanencia", "simetrica", 4)
             if c.tecnica == "lineal_regularizado" and c.criterio_imputacion == "imputacion_excluye"))


def test_grillas_del_preregistro():
    assert {t: len(g) for t, g in tc.GRILLAS.items()} == {"arbol_decision": 8, "knn": 8, "random_forest": 8, "xgboost": 8,
                                                         "ebm": 2, "perceptron": 8, "gb_cuantilico": 8}
    assert tc.GRILLAS["ebm"] == [{"interactions": 0}, {"interactions": 10}]
    assert tc.VIDAS_MEDIAS == (2.0, 4.0, 8.0, None) and tc.CUANTILES == (0.1, 0.5, 0.9)
    assert tc.K_TECNICA["gb_decaimiento"] == len(mo.SEMILLAS_X_PRINCIPAL)


def test_grilla_usa_solo_la_validacion_interna(pares_h1):
    configuracion = _configuracion("knn", "entrada")
    train, _ = _fold(pares_h1, configuracion)
    grilla = [{"n_vecinos": k, "ponderacion": p} for k in (5, 40) for p in ("uniforme", "distancia")]
    tabla = tc.perdida_validacion_fold(train, configuracion, grilla)
    assert len(tabla) == 4 and tabla["anio_validacion"].eq(2020).all() and tabla["perdida_validacion"].nunique() == 4
    directo = tc.perdida_validacion_fold(train, configuracion, [grilla[3]])
    assert directo["perdida_validacion"].iloc[0] == pytest.approx(tabla["perdida_validacion"].iloc[3], rel=1e-6)
    resumen = tc.resumir_grilla(tabla.assign(anio_test=2021))
    assert resumen["elegida"].sum() == 1


def test_pinball_cobertura_y_alerta_a_mano():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    assert tc.pinball(y, np.full(4, 1.0), 0.5) == pytest.approx(0.5)
    assert tc.pinball(y, np.full(4, 1.0), 0.1) == pytest.approx((0.9 * 1 + 0 + 0.1 * 1 + 0.1 * 2) / 4)
    cobertura = tc.cobertura_intervalo(y, np.array([0.5, 0.5, 2.5, 0.0]), np.array([1.5, 1.5, 1.5, 4.0]))
    assert cobertura == {"cobertura": 0.75, "ancho_medio": pytest.approx(1.75), "fraccion_cruces": 0.25}
    caidas = np.array([-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0])
    alerta = tc.metricas_alerta(caidas, np.arange(10.0), -0.5, fraccion=0.2)
    assert alerta == {"precision": 1.0, "tasa_base": 0.3, "captura": pytest.approx(2 / 3), "n_alerta": 2}


def test_cuantiles_por_decil(pares_h1):
    train, test = _fold(pares_h1, _configuracion("arbol_decision"))
    modelo = tc.ajustar_cuantiles_decil(train)
    prediccion = tc.predecir_cuantiles_decil(modelo, test)
    assert list(prediccion.columns) == list(tc.CUANTILES) and prediccion.notna().all().all()
    assert (prediccion[0.1] <= prediccion[0.5]).all() and (prediccion[0.5] <= prediccion[0.9]).all()
    primer_decil = train[train["ratio_linea_pobreza_t"] <= modelo["cortes"][1]]["variacion_simetrica"]
    assert modelo["por_decil"].loc[0, 0.5] == pytest.approx(primer_decil.median())
    sin_ratio = tc.predecir_cuantiles_decil(modelo, test.iloc[:3].assign(ratio_linea_pobreza_t=np.nan))
    assert (sin_ratio[0.5] == modelo["globales"][0.5]).all()


def test_medir_costo_devuelve_validacion_y_fold_completo(pares_h1, tmp_path, monkeypatch):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")
    monkeypatch.setattr(mo, "columnas_x_principal", lambda objetivo, h: list(COLUMNAS))
    monkeypatch.setattr(tc, "GRILLAS", {**tc.GRILLAS, "arbol_decision": [HIPER_PRUEBA["arbol_decision"]] * 2})
    costo = tc.medir_costo(pares_h1, 2021, "arbol_decision", "entrada", 1, tmp_path, Path("."), "test")
    assert costo["medicion"].tolist() == ["validacion", "validacion", "fold_completo"]
    assert costo.loc[2, "bytes_parquet"] > 0 and costo["segundos"].notna().all()


def test_resumen_de_grilla_descarta_divergentes_y_marca_bordes():
    filas = [{"tecnica": "knn", "objetivo_modelado": "entrada", "h": 1, "anio_test": a, "combinacion": i,
              "hiperparametros": str(g), "perdida_validacion": v, "mejor_iteracion": np.nan, "segundos": 1.0}
             for a in (2021, 2022) for i, (g, v) in enumerate([({"n_vecinos": 25, "ponderacion": "uniforme"}, 0.30),
                                                                ({"n_vecinos": 100, "ponderacion": "uniforme"}, np.nan),
                                                                ({"n_vecinos": 1600, "ponderacion": "uniforme"}, 0.31)])]
    resumen = tc.resumir_grilla(pd.DataFrame(filas))
    assert resumen.loc[resumen["combinacion"] == 1, "diverge"].item()
    elegida = resumen[resumen["elegida"]]
    assert elegida["combinacion"].tolist() == [0] and elegida["en_borde"].item() == "n_vecinos"
    assert tc.elegidas(resumen) == {("knn", "entrada", 1, None): {"n_vecinos": 25, "ponderacion": "uniforme"}}
    assert tc.parametros_en_borde("gb_decaimiento", {"vida_media": None}) == ["vida_media"]
    assert tc.parametros_en_borde("gb_decaimiento", {"vida_media": 4.0}) == []
    assert tc.parametros_en_borde("xgboost", {"max_depth": 4}) == []


def test_grilla_por_tecnica_y_semillas():
    assert len(tc.grilla_tecnica("gb_cuantilico", "trayectoria", 1)) == 3 * len(mo.GRILLA_GB)
    decaimiento = tc.grilla_tecnica("gb_decaimiento", "entrada", 4)
    assert [g["vida_media"] for g in decaimiento] == list(tc.VIDAS_MEDIAS)
    assert all(g["num_leaves"] == mo.HIPERPARAMETROS_GB[("entrada", 4)]["num_leaves"] for g in decaimiento)
    assert tc.semillas_tecnica("arbol_decision") == () and len(tc.semillas_tecnica("random_forest")) == 3
    assert tc.semillas_tecnica("gb_decaimiento") == mo.SEMILLAS_X_PRINCIPAL


def test_perceptron_que_diverge_devuelve_nan(pares_h1, monkeypatch):
    configuracion = _configuracion("perceptron")
    train, _ = _fold(pares_h1, configuracion)

    def diverge(*args):
        raise ValueError("Solver produced non-finite parameter weights.")

    monkeypatch.setattr(tc, "_epoca_perceptron", diverge)
    tabla = tc.perdida_validacion_fold(train, configuracion, [dict(configuracion.hiperparametros)])
    assert not np.isfinite(tabla["perdida_validacion"].iloc[0])
    with pytest.raises(FloatingPointError):
        tc.ajustar_tecnica(train, configuracion)


def test_alerta_ponderada_con_pesos_uno_coincide_con_la_simple():
    rng = np.random.default_rng(0)
    y, puntaje = rng.normal(size=200), rng.normal(size=200)
    simple = tc.metricas_alerta(y, puntaje, -1.0, fraccion=0.1)
    ponderada = tc.metricas_alerta_ponderada(y, puntaje, -1.0, np.ones(200), fraccion=0.1)
    assert ponderada["precision"] == pytest.approx(simple["precision"])
    assert ponderada["captura"] == pytest.approx(simple["captura"])
    doble = tc.metricas_alerta_ponderada(y, puntaje, -1.0, np.full(200, 2.0), fraccion=0.1)
    assert doble == pytest.approx(ponderada)


def test_hiperparametros_elegidos_cubren_todo_y_salen_de_la_grilla():
    objetivos = ("trayectoria", "entrada", "permanencia")
    tecnicas = [t for t in tc.GRILLAS if t != "gb_cuantilico"] + ["gb_decaimiento"]
    for tecnica in set(tecnicas):
        for objetivo in objetivos:
            for h in (1, 4):
                hiper = tc.HIPERPARAMETROS_TECNICA[(tecnica, objetivo, h)]
                grilla = tc.grilla_tecnica(tecnica, objetivo, h)
                if tecnica == "gb_decaimiento" and hiper["vida_media"] == 4.0:
                    assert {**hiper, "vida_media": None} in grilla or hiper in grilla
                else:
                    assert hiper in grilla
    for h in (1, 4):
        grilla = tc.grilla_tecnica("gb_cuantilico", "trayectoria", h)
        for q in tc.CUANTILES:
            assert tc.HIPERPARAMETROS_CUANTILICO[("trayectoria", h, q)] in grilla
