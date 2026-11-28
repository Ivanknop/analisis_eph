"""Tests de `modelos`: X del bloque A, validación interna, reajuste, determinismo,
criterios de imputación, escritura y reanudación de `07_predicciones`."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import constantes as cte
import features as ft
import modelos as mo
import validacion as va
from features import CLAVE_PAR

COLUMNAS = ("ratio_linea_pobreza_t", "share_precario_A_t", "situacion_laboral_t", "era", "hay_menor_no_asiste_t")
HIPER = (("feature_fraction", 0.9), ("min_data_in_leaf", 20), ("num_leaves", 7))


def _pares(h: int, desde=(2003, 3), hasta=(2025, 3), por_trimestre: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    filas = []
    for indice in range(desde[0] * 4 + desde[1] - 1, hasta[0] * 4 + hasta[1]):
        anio, trimestre = divmod(indice, 4)
        destino = indice + h
        for k in range(por_trimestre):
            historica = anio <= 2015
            imputado = historica and k % 4 == 0
            ratio = float(rng.lognormal(0.3, 0.6))
            precario = float(rng.uniform()) if k % 9 else np.nan
            filas.append({
                "CODUSU": f"V{(indice // 8) * 1000 + k}", "AGLOMERADO_t": 1 + k % 3, "NRO_HOGAR_t": 1, "NRO_HOGAR_th": 1,
                "ANO4_t": anio, "TRIMESTRE_t": trimestre + 1, "ANO4_th": destino // 4, "TRIMESTRE_th": destino % 4 + 1,
                "h": h, "era": "historica" if historica else "regional_2016",
                "par_valido_simetrica": True, "par_valido_log": True, "par_valido_c": not imputado,
                "par_valido_log_c": not imputado, "imputado_t": imputado, "imputado_th": False,
                "fraccion_max_t": 0.3 if imputado else 0.0, "fraccion_max_th": 0.0,
                "ratio_linea_pobreza_t": ratio, "pobre_t": ratio < 1, "share_precario_A_t": precario,
                "situacion_laboral_t": cte.ORDEN_SITUACION_LABORAL[k % 4],
                "hay_menor_no_asiste_t": pd.NA if k % 11 == 0 else bool(k % 2),
                "pobre_th": bool(rng.uniform() < (0.75 if ratio < 1 else 0.08 + 0.2 * (0 if np.isnan(precario) else precario))),
                "variacion_simetrica": float(rng.normal(0.4 * (1 - ratio) + 0.2 * (k % 4 == 3), 0.3)),
                "variacion_log": float(rng.normal(0.4 * (1 - ratio), 0.3)),
                "peso_normalizado_trimestre": 1.0 / por_trimestre,
            })
    pares = pd.DataFrame(filas)
    pares["hay_menor_no_asiste_t"] = pares["hay_menor_no_asiste_t"].astype("boolean")
    pares["particion"] = va.panel.particion_train_holdout(pares, va.HOLDOUT_DESDE)
    pares["fraccion_max_par"] = va.fraccion_max_par(pares)
    return pares[pares["particion"] == "train"].reset_index(drop=True)


@pytest.fixture(scope="module")
def pares_h1():
    return _pares(1)


def _configuracion(tecnica="gradient_boosting", criterio="imputacion_excluye", objetivo="trayectoria", h=1,
                   penalizacion=None):
    hiper = HIPER if tecnica == "gradient_boosting" else ()
    if tecnica == "lineal_regularizado" and penalizacion is None:
        penalizacion = "l2" if va.es_clasificacion(objetivo) else "ridge"
    return mo.Configuracion(objetivo, "simetrica", h, tecnica, criterio, COLUMNAS, hiper, penalizacion)


def test_columnas_x_bloque_a():
    for h in (1, 4):
        columnas = mo.columnas_x(h)
        assert not ft.nombres_prohibidos(columnas)
        assert "share_precario_A_t" in columnas and "era" in columnas
        assert not set(mo.PRECARIEDAD_FUERA_DE_X) & set(columnas)
        assert set(columnas) <= {f.nombre for f in ft.CATALOGO_FEATURES if f.en_x}
    assert "variacion_simetrica_hasta_t_c" in mo.columnas_x(1)
    assert "variacion_simetrica_hasta_t_c" not in mo.columnas_x(4)


def test_preparar_x_gb_niveles_fijos_y_rechaza_imprevistos(pares_h1):
    x = mo.preparar_x_gb(pares_h1, list(COLUMNAS))
    assert list(x["era"].cat.categories) == cte.ERAS and x["ratio_linea_pobreza_t"].dtype == float
    with pytest.raises(ValueError):
        mo.preparar_x_gb(pares_h1.assign(era="otra"), list(COLUMNAS))


@pytest.mark.parametrize("h", [1, 4])
def test_validacion_interna_del_ultimo_anio_sin_tocar_el_test(h):
    pares = _pares(h)
    anio_test = 2019
    train, test = mo.datos_fold(pares, anio_test, "trayectoria", "simetrica", "imputacion_conserva")
    mascara_es, mascara_val, anio_validacion = mo.particion_validacion_interna(train)
    assert anio_validacion == int(train["ANO4_t"].max()) == (anio_test - 1 if h == 1 else anio_test - 2)
    origen = va.indice_trimestre(train["ANO4_t"], train["TRIMESTRE_t"])
    destino = va.indice_trimestre(train["ANO4_th"], train["TRIMESTRE_th"])
    assert destino[mascara_es].max() < origen[mascara_val].min()
    embargo = ~mascara_es & ~mascara_val & (train["ANO4_t"] != anio_validacion)
    assert origen[embargo].nunique() == h
    assert train.loc[mascara_val, "par_valido_c"].all()
    assert train.loc[(train["ANO4_t"] == anio_validacion) & ~train["par_valido_c"]].index.isin(train.index[~mascara_val]).all()
    claves_val = set(map(tuple, train.loc[mascara_val, CLAVE_PAR].to_numpy()))
    assert not claves_val & set(map(tuple, test[CLAVE_PAR].to_numpy()))
    assert destino[mascara_val].max() < va.indice_trimestre(test["ANO4_t"], test["TRIMESTRE_t"]).min()


def test_iteraciones_reajuste():
    assert mo.iteraciones_reajuste(100, 1000, 1070) == 107
    assert mo.iteraciones_reajuste(100, 1000, 3000) == 150
    assert mo.iteraciones_reajuste(1, 1000, 1000) == 1


def test_gb_reajusta_con_todo_el_train_y_es_determinista(pares_h1):
    train, test = mo.datos_fold(pares_h1, 2018, "trayectoria", "simetrica", "imputacion_excluye")
    a = mo.entrenar_fold(train, _configuracion())
    b = mo.entrenar_fold(train, _configuracion())
    assert a.info["n_final"] == len(train) > a.info["n_es"] + a.info["n_validacion"]
    assert a.info["n_iteraciones_final"] == mo.iteraciones_reajuste(a.info["mejor_iteracion"], a.info["n_es"], len(train))
    assert a.estimador.current_iteration() == a.info["n_iteraciones_final"]
    pd.testing.assert_series_equal(mo.predecir(a, test), mo.predecir(b, test))


def test_conserva_reusa_hiperparametros_y_reelige_iteraciones(pares_h1):
    excluye, _ = mo.datos_fold(pares_h1, 2012, "trayectoria", "simetrica", "imputacion_excluye")
    conserva, _ = mo.datos_fold(pares_h1, 2012, "trayectoria", "simetrica", "imputacion_conserva")
    assert len(conserva) > len(excluye)
    m_excluye = mo.entrenar_fold(excluye, _configuracion())
    m_conserva = mo.entrenar_fold(conserva, _configuracion(criterio="imputacion_conserva"))
    for parametro, valor in HIPER:
        assert m_excluye.estimador.params[parametro] == m_conserva.estimador.params[parametro] == valor
    mascara_es, mascara_val, _ = mo.particion_validacion_interna(conserva)
    assert m_conserva.info["n_validacion"] == int(mascara_val.sum()) and conserva.loc[mascara_val, "par_valido_c"].all()
    assert m_conserva.info["n_final"] == len(conserva)


@pytest.mark.parametrize("objetivo", ["trayectoria", "entrada"])
def test_lineal_elige_fuerza_en_validacion_y_reusa_la_dada(pares_h1, objetivo):
    train, test = mo.datos_fold(pares_h1, 2018, objetivo, "simetrica", "imputacion_excluye")
    elegido = mo.entrenar_fold(train, _configuracion("lineal_regularizado", objetivo=objetivo))
    assert elegido.info["fuerza"] in mo.FUERZAS_LINEAL and len(elegido.info["perdidas_validacion"]) == len(mo.FUERZAS_LINEAL)
    dado = mo.entrenar_fold(train, _configuracion("lineal_regularizado", "imputacion_conserva", objetivo), fuerza=100.0)
    assert dado.info["fuerza"] == 100.0 and "perdidas_validacion" not in dado.info
    prediccion = mo.predecir(elegido, test)
    assert prediccion.notna().all()
    if objetivo == "entrada":
        assert prediccion.between(0, 1).all()


def test_sin_validacion_interna_utilizable_devuelve_none():
    pares = _pares(4)
    train, _ = mo.datos_fold(pares, 2006, "trayectoria", "simetrica", "imputacion_excluye")
    assert mo.entrenar_fold(train, _configuracion(h=4)) is None


def _correr(pares, raiz, folds, **kw):
    return mo.correr_configuracion(pares, folds, _configuracion(**kw), raiz, Path("."), "test")


def test_correr_configuracion_escribe_verificado_y_reanuda_igual(pares_h1, tmp_path, monkeypatch):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")
    folds = [2010, 2016, 2021]
    completo = _correr(pares_h1, tmp_path / "completo", folds)
    _correr(pares_h1, tmp_path / "reanudado", folds[:1])
    reanudado = _correr(pares_h1, tmp_path / "reanudado", folds)
    assert reanudado["reanudado"].tolist() == [True, False, False]
    configuracion = _configuracion()
    a = mo.leer_predicciones(tmp_path / "completo", configuracion)
    b = mo.leer_predicciones(tmp_path / "reanudado", configuracion)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["fold"]) == {str(f) for f in folds}
    assert set(a.loc[a["fold"] == "2010", "conjunto_evaluacion"]) == {"limpio", "imputados"}
    assert set(a.loc[a["fold"] == "2021", "conjunto_evaluacion"]) == {"limpio"}
    columnas_ajuste = ["n_es", "n_validacion", "n_final", "mejor_iteracion", "n_iteraciones_final"]
    pd.testing.assert_frame_equal(completo[columnas_ajuste], reanudado[columnas_ajuste])


def test_rehacer_reescribe_y_criterio_cambia_el_id(pares_h1, tmp_path, monkeypatch):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")
    _correr(pares_h1, tmp_path, [2016])
    rehecho = mo.correr_configuracion(pares_h1, [2016], _configuracion(), tmp_path, Path("."), "test", rehacer=True)
    assert not rehecho["reanudado"].any()
    assert mo.id_configuracion(_configuracion()) != mo.id_configuracion(_configuracion(criterio="imputacion_conserva"))


def test_fold_corrupto_no_cuenta_como_completo(pares_h1, tmp_path, monkeypatch):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")
    _correr(pares_h1, tmp_path, [2016])
    directorio = mo.directorio_configuracion(tmp_path, _configuracion(), mo.id_configuracion(_configuracion()))
    ruta = mo.ruta_fold(directorio, 2016)
    pd.read_parquet(ruta).assign(ultimo_destino_train=2030 * 4).to_parquet(ruta)
    assert not mo.fold_completo(directorio, 2016)


def test_fold_que_falla_se_registra_y_sigue_pero_la_fuga_corta(pares_h1, tmp_path, monkeypatch):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")
    original = mo.entrenar_fold

    def falla_en_2016(train, configuracion, fuerza=None, peso=None):
        if train["ANO4_t"].max() == 2015:
            raise RuntimeError("falla simulada")
        return original(train, configuracion, fuerza, peso)

    monkeypatch.setattr(mo, "entrenar_fold", falla_en_2016)
    registro = _correr(pares_h1, tmp_path, [2016, 2021])
    assert registro["error"].notna().tolist() == [True, False]
    assert not mo.fold_completo(mo.directorio_configuracion(tmp_path, _configuracion(), mo.id_configuracion(_configuracion())), 2016)

    def fuga(*args, **kwargs):
        raise va.FugaHoldoutError("fuga simulada")

    monkeypatch.setattr(mo, "entrenar_fold", fuga)
    with pytest.raises(va.FugaHoldoutError):
        _correr(pares_h1, tmp_path / "fuga", [2016])


def test_evaluar_fold_comparado_diferencias_pareadas():
    rng = np.random.default_rng(4)
    n = 600
    y = pd.Series((rng.uniform(size=n) < 0.3).astype(float))
    predicciones = {f"{t}|{c}": pd.Series(np.clip(0.3 + rng.normal(0, s, n), 0.01, 0.99))
                    for t, s in (("decil_ratio", 0.05), ("gradient_boosting", 0.1)) for c in mo.CRITERIOS_BLOQUE_A}
    vivienda = pd.DataFrame({"CODUSU": np.repeat(np.arange(n // 3), 3), "AGLOMERADO_t": 1})
    tabla = mo.evaluar_fold_comparado(predicciones, y, "entrada", {c: 0.3 for c in mo.CRITERIOS_BLOQUE_A}, vivienda,
                                      n_boot=20).set_index(["configuracion", "metrica"])["valor"]
    diferencia = tabla[("gradient_boosting|conserva_menos_excluye", "log_loss")]
    assert diferencia == pytest.approx(tabla[("gradient_boosting|imputacion_conserva", "log_loss")]
                                       - tabla[("gradient_boosting|imputacion_excluye", "log_loss")])
    assert ("gradient_boosting|imputacion_excluye", "auc_roc__menos_decil") in tabla.index


def test_resumir_grilla_marca_borde():
    tabla = pd.DataFrame([{"objetivo_modelado": "entrada", "variable": "simetrica", "h": 1, "anio_test": a,
                           "combinacion": i, **g, "mejor_iteracion": 100, "perdida_validacion": 1.0 + i / 100}
                          for i, g in enumerate(mo.GRILLA_GB) for a in (2020, 2021)])
    resumen = mo.resumir_grilla_gb(tabla)
    elegida = resumen[resumen["elegida"]].iloc[0]
    assert elegida["combinacion"] == 0 and elegida["en_borde"]


@pytest.mark.parametrize("nombre", sorted(va.FUNCIONES_SOLO_TRAIN))
def test_funciones_solo_train_de_modelos_rechazan_holdout(nombre):
    pares = _pares(1, hasta=(2025, 3))
    completos = pd.concat([pares, pares.assign(ANO4_t=2024, ANO4_th=2024)], ignore_index=True)
    with pytest.raises(va.FugaHoldoutError):
        va.FUNCIONES_SOLO_TRAIN[nombre](completos[completos["ANO4_t"] == 2024])


def test_trayectoria_log_lleva_decil_de_referencia():
    tecnicas = {c.tecnica for c in mo.configuraciones_bloque_a("trayectoria", "log", 1)}
    assert tecnicas == {"decil_ratio", "gradient_boosting"}


def test_campos_nuevos_vacios_no_cambian_el_id():
    base = _configuracion()
    assert "parametros_peso" not in base.parametros() and "aglomerados_fuera_train" not in base.parametros()
    con_peso = mo.Configuracion(*[getattr(base, c) for c in ("objetivo_modelado", "variable", "h", "tecnica")],
                                "imputacion_excluye_reponderado_propension", base.columnas, base.hiperparametros,
                                parametros_peso=(("p_min", 0.05),))
    assert mo.id_configuracion(con_peso) != mo.id_configuracion(base)


RAIZ_PREDICCIONES = Path(__file__).resolve().parents[1] / "data" / "07_predicciones"


@pytest.mark.skipif(not RAIZ_PREDICCIONES.exists(), reason="sin data/07_predicciones")
def test_ids_del_bloque_a_coinciden_con_los_directorios_escritos():
    for objetivo, variable in (("trayectoria", "simetrica"), ("trayectoria", "log"), ("entrada", "simetrica"),
                               ("permanencia", "simetrica")):
        for h in (1, 4):
            for configuracion in mo.configuraciones_bloque_a(objetivo, variable, h):
                directorio = mo.directorio_configuracion(RAIZ_PREDICCIONES, configuracion,
                                                         mo.id_configuracion(configuracion))
                assert (directorio / "manifest.json").exists(), configuracion.nombre


def test_peso_uno_da_el_mismo_modelo_que_sin_peso(pares_h1):
    train, test = mo.datos_fold(pares_h1, 2016, "trayectoria", "simetrica", "imputacion_excluye")
    sin = mo.entrenar_fold(train, _configuracion())
    con = mo.entrenar_fold(train, _configuracion(), peso=pd.Series(1.0, index=train.index))
    pd.testing.assert_series_equal(mo.predecir(sin, test), mo.predecir(con, test))
    with pytest.raises(ValueError):
        mo.entrenar_fold(train, _configuracion(), peso=pd.Series(1.0, index=train.index[:-1]))


def test_peso_reponderado_conserva_el_total_de_cada_celda(pares_h1):
    configuracion = _configuracion(criterio="imputacion_excluye_reponderado")
    train, _ = mo.datos_fold_configuracion(pares_h1, 2010, configuracion)
    peso = mo.peso_train_fold(pares_h1, 2010, train, configuracion)
    rol = va.asignar_fold(pares_h1, 2010)
    universo = pares_h1[(rol == "train") & va.mascara_train(pares_h1, "simetrica", "imputacion_conserva")]
    total = universo.groupby(va.CELDAS_REPONDERACION).size()
    retenido = peso.groupby([train[c] for c in va.CELDAS_REPONDERACION]).sum()
    pd.testing.assert_series_equal(retenido.sort_index(), total.astype(float).sort_index(), check_names=False)
    assert mo.peso_train_fold(pares_h1, 2010, train, _configuracion()) is None


def test_peso_propension_externo_exige_todos_los_pares(pares_h1):
    configuracion = _configuracion(criterio="imputacion_excluye_reponderado_propension")
    train, _ = mo.datos_fold_configuracion(pares_h1, 2016, configuracion)
    externos = pd.Series(np.linspace(1, 2, len(train)), index=pd.MultiIndex.from_frame(train[CLAVE_PAR]))
    peso = mo.peso_train_fold(pares_h1, 2016, train, configuracion, externos)
    assert peso.index.equals(train.index) and peso.iloc[-1] == 2.0
    with pytest.raises(ValueError):
        mo.peso_train_fold(pares_h1, 2016, train, configuracion, externos.iloc[1:])
    with pytest.raises(ValueError):
        mo.peso_train_fold(pares_h1, 2016, train, configuracion, None)


def test_correr_con_pesos_escribe_pesos_y_modelo(pares_h1, tmp_path, monkeypatch):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")
    configuracion = _configuracion(criterio="imputacion_excluye_reponderado")
    registro = mo.correr_configuracion(pares_h1, [2010], configuracion, tmp_path, Path("."), "test", guardar_modelo=True)
    carpeta = mo.ruta_fold(mo.directorio_configuracion(tmp_path, configuracion, mo.id_configuracion(configuracion)), 2010).parent
    assert (carpeta / "pesos_train.parquet").exists() and (carpeta / "modelo.txt").exists()
    assert 0 < registro.loc[0, "kish_relativo"] <= 1


def test_aglomerados_fuera_del_train_y_filtro_de_evaluacion(pares_h1, tmp_path, monkeypatch):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")
    base = _configuracion()
    sin_1 = mo.Configuracion(base.objetivo_modelado, base.variable, base.h, base.tecnica, base.criterio_imputacion,
                             base.columnas, base.hiperparametros, aglomerados_fuera_train=(1,))
    train, test = mo.datos_fold_configuracion(pares_h1, 2016, sin_1)
    assert not train["AGLOMERADO_t"].eq(1).any() and test["AGLOMERADO_t"].eq(1).any()
    assert sin_1.nombre == "gradient_boosting|imputacion_excluye_sin_baja_respuesta"
    for configuracion in (base, sin_1):
        mo.correr_configuracion(pares_h1, [2016], configuracion, tmp_path, Path("."), "test")
    resto = mo.evaluar_configuraciones_fold(pares_h1, tmp_path, [base, sin_1], 2016, n_boot=5, excluir_aglomerados=(1,))
    solo = mo.evaluar_configuraciones_fold(pares_h1, tmp_path, [base, sin_1], 2016, n_boot=5, aglomerados=(1,))
    limpio_test = test[va.mascara_evaluacion(test)]
    assert resto["n_pares"].iloc[0] == int((limpio_test["AGLOMERADO_t"] != 1).sum())
    assert solo["n_pares"].iloc[0] == int((limpio_test["AGLOMERADO_t"] == 1).sum())
    assert "gradient_boosting|excluye_sin_baja_respuesta_menos_excluye" in set(resto["configuracion"])


def test_lectura_ponderada_por_propension_usa_peso_test(pares_h1, tmp_path, monkeypatch):
    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")
    base = _configuracion()
    mo.correr_configuracion(pares_h1, [2016], base, tmp_path, Path("."), "test")
    _, test = mo.datos_fold(pares_h1, 2016, "trayectoria", "simetrica", "imputacion_excluye")
    peso = pd.Series(1.0, index=pd.MultiIndex.from_frame(test[CLAVE_PAR]))
    def rmse(tabla):
        return tabla.set_index(["configuracion", "metrica"]).loc[(base.nombre, "rmse"), "valor"]

    uno = mo.evaluar_configuraciones_fold(pares_h1, tmp_path, [base], 2016, ponderacion=cte.PONDERACION_PROPENSION,
                                          n_boot=0, peso_test=peso)
    sin = mo.evaluar_configuraciones_fold(pares_h1, tmp_path, [base], 2016, n_boot=0)
    assert rmse(uno) == pytest.approx(rmse(sin))
    doble_en_mitad = peso * np.where(np.arange(len(peso)) % 2, 3.0, 1.0)
    otro = mo.evaluar_configuraciones_fold(pares_h1, tmp_path, [base], 2016, ponderacion=cte.PONDERACION_PROPENSION,
                                           n_boot=0, peso_test=doble_en_mitad)
    assert rmse(otro) != pytest.approx(rmse(sin))
    with pytest.raises(ValueError):
        mo.evaluar_configuraciones_fold(pares_h1, tmp_path, [base], 2016, ponderacion=cte.PONDERACION_PROPENSION, n_boot=0)


def test_diferencias_generalizadas_y_decil_de_referencia():
    rng = np.random.default_rng(5)
    n = 300
    y = pd.Series((rng.uniform(size=n) < 0.3).astype(float))
    nombres = ["decil_ratio|imputacion_excluye", "gradient_boosting|imputacion_excluye",
               "gradient_boosting|imputacion_excluye_reponderado_propension"]
    predicciones = {nombre: pd.Series(np.clip(0.3 + rng.normal(0, 0.1, n), 0.01, 0.99)) for nombre in nombres}
    vivienda = pd.DataFrame({"CODUSU": np.arange(n), "AGLOMERADO_t": 1})
    tabla = mo.evaluar_fold_comparado(predicciones, y, "entrada", {"imputacion_excluye": 0.3}, vivienda,
                                      n_boot=5).set_index(["configuracion", "metrica"])["valor"]
    assert ("gradient_boosting|excluye_reponderado_propension_menos_excluye", "log_loss") in tabla.index
    assert ("gradient_boosting|imputacion_excluye_reponderado_propension", "auc_roc__menos_decil") in tabla.index


def test_configuracion_gb_de_excluye_es_la_del_bloque_a():
    for objetivo in cte.OBJETIVOS_MODELADO:
        for h in (1, 4):
            referencia = [c for c in mo.configuraciones_referencia(objetivo, h) if c.tecnica == "gradient_boosting"]
            assert mo.id_configuracion(mo.configuracion_gb(objetivo, h, "imputacion_excluye")) == \
                mo.id_configuracion(referencia[0])
            propension = mo.configuracion_gb(objetivo, h, "imputacion_excluye_reponderado_propension")
            assert "parametros_peso" in propension.parametros()


def test_evaluacion_preparada_da_lo_mismo_en_paralelo(pares_h1, tmp_path, monkeypatch):
    from joblib import Parallel, delayed

    monkeypatch.setattr(va, "_salida_git", lambda repo, *args: "")
    base = _configuracion()
    mo.correr_configuracion(pares_h1, [2016, 2021], base, tmp_path, Path("."), "test")
    preparados = [mo.preparar_evaluacion_fold(pares_h1, tmp_path, [base], anio) for anio in (2016, 2021)]
    secuencial = [mo.evaluar_configuraciones_fold(pares_h1, tmp_path, [base], anio, n_boot=10) for anio in (2016, 2021)]
    paralelo = Parallel(n_jobs=2)(delayed(mo.evaluar_preparado)(p, 10) for p in preparados)
    for a, b in zip(secuencial, paralelo):
        pd.testing.assert_frame_equal(a, b)
    assert mo.evaluar_preparado(None).empty


# configuracion_id de las 68 configuraciones de los bloques A y C escritas en data/07_predicciones
# antes del bloque D: no pueden cambiar al agregar los conjuntos de X nuevos.
IDS_BLOQUES_A_C = {
    "02ab2d6a32a2", "06c2d9d35621", "0794ca519456", "0be207d52763", "13ede0558612", "16af5314f28e", "173c1476f42c", "1e30c43483ca",
    "27362d52e237", "2b8a1c99c158", "2f599f91ec01", "331bdd244492", "385786514cb4", "3a67af2a2cae", "3cc77af65c13", "3d491c1cbc05",
    "3e5d1d64712b", "4b3bf0d3f829", "57c773756fde", "59637416d0d9", "5b6707cae1a8", "5e832957c708", "656bb75377d1", "6e3e5d0d9500",
    "6ed6166d0709", "75375cb786a1", "7c400bc32eec", "7cb234e60a7f", "7ce7fce89ea5", "7d0d0c783fe6", "8cabaaddd69f", "8e031540cc12",
    "9020b3d23f99", "91b22cd74041", "923f37867aa4", "9980f6580360", "a0220ac35f4f", "a51303cf75e4", "b4c18d213782", "bd9399b51c74",
    "bef89ff4211a", "c035752b46e4", "c271a8e5f8e3", "caa7b48dfce4", "d28fbf4999a7", "d408c647d17a", "d4b99353df9f", "d5be5486fd10",
    "d84fe74c1e34", "dc4cf503853c", "dd45dfed9fe7", "de3c983c3b50", "e3633ba2779c", "e44f4e00a082", "e4dfb544e727", "e8610781530d",
    "e9188e256b96", "eaa4df159c2e", "ec5b8de381e1", "ec8f05fcd4a6", "f085348da573", "f278dd87164e", "f4676d75fc9d", "f6f0e6348b7a",
    "f8fb658f0006", "f982c4944b14", "fe1517724d52", "ff704fab996b",
}


def _ids_bloques_a_c() -> set[str]:
    ids = set()
    for h in (1, 4):
        for objetivo in cte.OBJETIVOS_MODELADO:
            for variable in (["simetrica", "log"] if objetivo == "trayectoria" else ["simetrica"]):
                ids |= {mo.id_configuracion(c) for c in mo.configuraciones_bloque_a(objetivo, variable, h)}
            for criterio in mo.CRITERIOS_BLOQUE_C:
                ids.add(mo.id_configuracion(mo.configuracion_gb(objetivo, h, criterio)))
            ids.add(mo.id_configuracion(mo.configuracion_gb(objetivo, h, "imputacion_excluye", (2, 3, 4, 17, 32, 33, 34))))
    return ids


def test_configuracion_id_de_bloques_a_y_c_no_cambia():
    assert _ids_bloques_a_c() == IDS_BLOQUES_A_C


def test_x_base_no_cambia_y_construir_matriz_x_default_igual():
    for h, n in ((1, 65), (4, 64)):
        columnas = mo.columnas_x(h)
        assert len(columnas) == n and mo.columnas_x_version(h) == columnas
        assert "n_se_jubila_previo_t" in columnas and "n_inicia_jubilacion_previo_t" not in columnas
        assert not set(columnas) & set(mo.COLUMNAS_AMPLIADAS_X + ["region_t", "aglomerado_t"])
    lista_blanca = [f.nombre for f in ft.CATALOGO_FEATURES if f.en_x]
    assert list(ft.construir_matriz_X(pd.DataFrame(columns=lista_blanca + ["rama_jefe_t", "aglomerado_t"])).columns) \
        == lista_blanca


def test_bloques_x_particionan_x_base():
    for h in (1, 4):
        bloques = mo.bloques_x(h)
        todas = [c for b in bloques.values() for c in b]
        assert sorted(todas) == sorted(mo.columnas_x(h)) and len(todas) == len(set(todas))
        assert set(bloques) == set(mo.BLOQUES_BASE) and all(bloques.values())
        assert "vivienda_precaria_v1_t" in bloques["vivienda"] and "share_precario_A_t" in bloques["laboral"]
        assert bloques["educacion"] == mo.EDUCACION and "era" in bloques["era"]


def test_variantes_bloque_d():
    for h in (1, 4):
        base = [c for c in mo.columnas_x(h) if c != "n_se_jubila_previo_t"]
        bloques = mo.bloques_principal(h)
        v = mo.variantes_bloque_d(h)
        assert v["bloque_d_sin_jubilacion_previa_v1"] == base
        assert not any(c in columnas for columnas in v.values() for c in mo.JUBILACION_DESCARTADAS)
        assert v["bloque_d_ampliada_v2"] == base + mo.COLUMNAS_AMPLIADAS_X
        # Escalón en 2023T4 y corte de CAT_INAC: fuera de X_AMPLIADA.
        for fuera in ("tamano_establecimiento_jefe_t", "cno_jerarquia_jefe_t", "categoria_inactividad_jefe_t",
                      "n_jubilados_t"):
            assert fuera not in v["bloque_d_ampliada_v2"]
        assert set(v["bloque_d_sin_vivienda_v2"]) == set(base) - set(bloques["vivienda"])
        assert v["bloque_d_posicion_mas_laboral_v2"] == bloques["posicion"] + bloques["laboral"]
        assert "share_precario_D_t" in v["bloque_d_precariedad_D_v2"] and "share_precario_A_t" not in v["bloque_d_precariedad_D_v2"]
        assert "vivienda_precaria_v2_t" in v["bloque_d_vivienda_v2_v2"]


def test_x_principal_sin_variables_de_jubilacion_previa():
    for objetivo in cte.OBJETIVOS_MODELADO:
        for h in (1, 4):
            columnas = mo.columnas_x_principal(objetivo, h)
            assert "n_inicia_jubilacion_previo_t" not in columnas and "n_se_jubila_previo_t" not in columnas
            assert set(mo.columnas_x(h)) - {"n_se_jubila_previo_t"} <= set(columnas)
            assert ft.nombres_prohibidos(columnas) == []
            assert (objetivo, h) in mo.X_PRINCIPAL_VERSION


def test_configuracion_bloque_d_nombre_y_version():
    configuracion = mo.configuracion_bloque_d("entrada", 1, "bloque_d_ampliada_v2")
    assert configuracion.nombre == "gradient_boosting|imputacion_excluye@bloque_d_ampliada_v2"
    assert configuracion.parametros()["version_x"] == "bloque_d_ampliada_v2"
    assert list(configuracion.columnas) == mo.variantes_bloque_d(1)["bloque_d_ampliada_v2"]
    assert mo.id_configuracion(configuracion) not in IDS_BLOQUES_A_C


def test_niveles_categoricos_del_bloque_d_cubren_las_categoricas():
    pares = pd.DataFrame({"rama_jefe_t": ["industria", None], "aglomerado_t": ["93", "2"], "region_t": ["44", None],
                          "cno_caracter_jefe_t": ["99", "1"], "recibo_jefe_t": ["5", None]})
    x = mo.preparar_x_gb(pares, list(pares.columns))
    assert all(str(x[c].dtype) == "category" for c in x)


def test_evaluar_contrastes_diferencias_pareadas():
    rng = np.random.default_rng(0)
    n = 400
    y = pd.Series(rng.integers(0, 2, n).astype(float))
    buena = pd.Series(np.clip(0.3 + 0.4 * y + rng.normal(0, 0.1, n), 0.01, 0.99))
    mala = pd.Series(np.full(n, 0.5))
    preparado = {"predicciones": {"a": buena, "b": mala, "decil_ratio|imputacion_excluye": mala}, "y": y,
                 "objetivo_modelado": "entrada", "medias": {"a": 0.5, "b": 0.5, "decil_ratio|imputacion_excluye": 0.5},
                 "vivienda": pd.DataFrame({"CODUSU": [f"v{i // 2}" for i in range(n)], "AGLOMERADO_t": 2}),
                 "peso": None, "etiquetas": {"anio_test": 2020}}
    tabla = mo.evaluar_contrastes(preparado, [("a_menos_b", "a", "b")], n_boot=20).set_index(["configuracion", "metrica"])
    fila = tabla.loc[("a_menos_b", "log_loss")]
    assert fila["valor"] < 0 and fila["ic95_high"] < 0 and bool(fila["es_contraste"])
    assert tabla.loc[("a", "log_loss"), "valor"] - tabla.loc[("b", "log_loss"), "valor"] == pytest.approx(fila["valor"])
    with pytest.raises(ValueError):
        mo.evaluar_contrastes(preparado, [("x", "a", "falta")], n_boot=2)


# configuracion_id de la etapa (0) del bloque D (X_BASE sin n_se_jubila_previo_t, una semilla, ya escritas).
IDS_ETAPA_0 = {"51858f1fe1f1", "d34dc4bea143", "af770d913d3b", "10c599dca907", "5a9b99735d80", "4042351b3ad0"}


def test_semillas_entran_en_el_hash_solo_si_no_estan_vacias():
    ids = {mo.id_configuracion(mo.configuracion_bloque_d(o, h, "bloque_d_sin_jubilacion_previa_v1"))
           for o in cte.OBJETIVOS_MODELADO for h in (1, 4)}
    assert ids == IDS_ETAPA_0
    con = mo.configuracion_bloque_d("entrada", 1, "bloque_d_sin_jubilacion_previa_v1", mo.SEMILLAS_BLOQUE_D)
    assert con.parametros()["semillas"] == list(mo.SEMILLAS_BLOQUE_D) and con.nombre.endswith("~k5")
    assert "semillas" not in mo.configuracion_bloque_d("entrada", 1).parametros()
    assert mo.id_configuracion(con) not in IDS_ETAPA_0 | IDS_BLOQUES_A_C
    assert mo.parametros_semilla(None) == {} and set(mo.parametros_semilla(7)) == {"seed", "bagging_seed",
                                                                                   "feature_fraction_seed"}


def test_semillas_promedian_predicciones(pares_h1):
    import dataclasses

    base = _configuracion()
    train, test = mo.datos_fold_configuracion(pares_h1, 2018, base)
    una = [mo.predecir(mo.entrenar_fold(train, dataclasses.replace(base, semillas=(s,))), test) for s in (11, 22)]
    dos = mo.entrenar_fold(train, dataclasses.replace(base, semillas=(11, 22)))
    assert isinstance(dos.estimador, list) and len(dos.info["por_semilla"]) == 2
    pd.testing.assert_series_equal(mo.predecir(dos, test), (una[0] + una[1]) / 2)
    assert not np.allclose(una[0], una[1])


def test_diferencias_ruido():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300).astype(float)
    predicciones = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.1, (5, 300)), 0.01, 0.99)
    d1 = mo.diferencias_ruido(predicciones, y, "entrada", 1, n_rep=200)
    d5 = mo.diferencias_ruido(predicciones, y, "entrada", 5, n_rep=200)
    assert set(d1.columns) == {"log_loss", "auc_roc", "diferencia_media_predicha"}
    assert d5["log_loss"].abs().quantile(0.95) < d1["log_loss"].abs().quantile(0.95)
    assert list(mo.diferencias_ruido(predicciones, y, "trayectoria", 3, n_rep=5).columns) == ["rmse"]


def test_x_principal_coincide_con_su_version_y_lo_adoptado():
    for (objetivo, h), version in mo.X_PRINCIPAL_VERSION.items():
        assert mo.columnas_x_principal(objetivo, h) == mo.columnas_x_version(h, version)
    assert mo.X_PRINCIPAL_ADOPTADO[("permanencia", 4)] == ()
    assert "aglomerado_t" in mo.columnas_x_principal("permanencia", 1)
    assert set(mo.COLUMNAS_AMPLIADAS_X) <= set(mo.columnas_x_principal("entrada", 4))


@pytest.mark.parametrize("objetivo,penalizacion", [("trayectoria", "lasso"), ("trayectoria", "ridge"),
                                                   ("entrada", "l1"), ("entrada", "l2")])
def test_lineal_con_warm_start_elige_la_misma_fuerza_y_predice_casi_igual(pares_h1, objetivo, penalizacion):
    train, test = mo.datos_fold(pares_h1, 2021, objetivo, "simetrica", "imputacion_excluye")
    configuracion = _configuracion("lineal_regularizado", objetivo=objetivo, penalizacion=penalizacion)
    frio = mo.entrenar_fold(train, configuracion)
    caliente = mo.entrenar_fold(train, configuracion, warm_start_lineal=True)
    assert caliente.info["fuerza"] == frio.info["fuerza"] and caliente.info["warm_start"]
    assert np.max(np.abs(mo.predecir(caliente, test) - mo.predecir(frio, test))) < 1e-3
