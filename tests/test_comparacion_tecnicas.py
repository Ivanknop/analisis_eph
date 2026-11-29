"""Tests de `comparacion_tecnicas`: combinación de semillas, grilla del árbol, RF sin tope,
sensibilidad (umbral y cupo con empates), persistencia y marca de contrastes."""
import numpy as np
import pandas as pd
import pytest

import comparacion_tecnicas as ct
import modelos as mo
import tecnicas as tc
import validacion as va
from test_modelos import COLUMNAS, _pares


@pytest.fixture(scope="module")
def pares_h1():
    return _pares(1)


def test_promedio_semillas_reproduce_k5_desde_k3_y_dos_sueltas():
    rng = np.random.default_rng(0)
    sueltas = [rng.normal(size=50) for _ in range(5)]
    k3 = np.mean(sueltas[:3], axis=0)
    combinado = ct.promedio_semillas(k3, 3, sueltas[3:], "trayectoria")
    assert np.allclose(combinado, np.mean(sueltas, axis=0))


def test_promedio_semillas_recorta_probabilidades_como_rf():
    combinado = ct.promedio_semillas(np.array([0.0, 1.0, 0.5]), 3, [np.array([0.0, 1.0, 0.5])] * 2, "entrada")
    assert combinado[0] == tc.RECORTE_FRECUENCIA and combinado[1] == 1 - tc.RECORTE_FRECUENCIA
    assert combinado[2] == 0.5


def test_control_promedio_guardado_detecta_diferencias_y_recorte():
    sueltas = [np.array([0.2, 0.4, 0.0]), np.array([0.4, 0.4, 0.0]), np.array([0.6, 0.4, 0.0])]
    guardado = np.array([0.4, 0.4, tc.RECORTE_FRECUENCIA])
    control = ct.control_promedio_guardado(guardado, sueltas, "entrada")
    assert control["max_abs"] < 1e-12 and control["filas_en_recorte"] == 1
    control = ct.control_promedio_guardado(guardado + np.array([0.01, 0, 0]), sueltas, "entrada")
    assert control["filas_sobre_1e-6"] == 1


def test_grilla_arbol_ampliada_y_borde():
    assert len(ct.GRILLA_ARBOL_AMPLIADA) == 8
    assert {g["max_depth"] for g in ct.GRILLA_ARBOL_AMPLIADA} == {6, 8, 10, 12}
    assert ct.borde_grilla_arbol({"max_depth": 12, "min_samples_leaf": 100})
    assert not ct.borde_grilla_arbol({"max_depth": 10, "min_samples_leaf": 100})
    assert not ct.borde_grilla_arbol({"max_depth": 12, "min_samples_leaf": 100}, ct.PROFUNDIDAD_BORDE_FINAL)
    assert min(g["max_depth"] for g in ct.GRILLA_ARBOL_PROFUNDA) > ct.PROFUNDIDAD_BORDE
    assert ct.PROFUNDIDAD_BORDE_FINAL == 20
    grilla = ct.GRILLA_ARBOL_AMPLIADA + ct.GRILLA_ARBOL_PROFUNDA
    assert all(hiper in grilla for hiper in ct.HIPERPARAMETROS_ARBOL.values())
    assert set(ct.HIPERPARAMETROS_ARBOL) == {(o, h) for o in ("trayectoria", "entrada", "permanencia") for h in (1, 4)}


def test_registrar_rf_sin_tope(monkeypatch):
    monkeypatch.setattr(mo, "TECNICAS_EXTRA", dict(mo.TECNICAS_EXTRA))
    assert ct.RF_SIN_TOPE not in mo.TECNICAS_EXTRA
    ct.registrar_rf_sin_tope()
    assert mo.TECNICAS_EXTRA[ct.RF_SIN_TOPE][0] is ct.ajustar_rf_sin_tope


def test_rf_sin_tope_usa_bootstrap_completo_y_tiene_id_propio(pares_h1, monkeypatch):
    monkeypatch.setattr(mo, "TECNICAS_EXTRA", dict(mo.TECNICAS_EXTRA))
    ct.registrar_rf_sin_tope()
    # Con un tope chico, el RF de `tecnicas` usa a lo sumo ese número de filas por árbol; el sin tope no.
    monkeypatch.setattr(tc, "MAX_FILAS_POR_ARBOL", 50)
    hiper = (("max_features", 0.5), ("min_samples_leaf", 5))
    con_tope = mo.Configuracion("trayectoria", "simetrica", 1, "random_forest", "imputacion_excluye", COLUMNAS, hiper,
                                semillas=(1,))
    sin_tope = mo.Configuracion("trayectoria", "simetrica", 1, ct.RF_SIN_TOPE, "imputacion_excluye", COLUMNAS, hiper,
                                semillas=(1, 2))
    assert mo.id_configuracion(con_tope) != mo.id_configuracion(sin_tope)
    train, test = mo.datos_fold_configuracion(pares_h1, 2021, sin_tope)
    modelo = mo.entrenar_fold(train, sin_tope)
    assert len(modelo.estimador) == 2 and all(e.max_samples is None for e in modelo.estimador)
    prediccion = mo.predecir(modelo, test)
    assert prediccion.notna().all() and len(prediccion) == len(test)
    modelo_tope = mo.entrenar_fold(train, con_tope)
    assert modelo_tope.estimador[0].max_samples == 50


def test_rf_sin_tope_rechaza_clasificacion(pares_h1):
    configuracion = mo.Configuracion("entrada", "simetrica", 1, ct.RF_SIN_TOPE, "imputacion_excluye", COLUMNAS,
                                     (("max_features", 0.5), ("min_samples_leaf", 5)), semillas=(1,))
    train, _ = mo.datos_fold_configuracion(pares_h1, 2021, configuracion)
    with pytest.raises(ValueError):
        ct.ajustar_rf_sin_tope(train, configuracion)


def test_rf_sin_tope_no_admite_holdout(pares_h1):
    holdout = pares_h1.head(5).assign(ANO4_t=2024, TRIMESTRE_t=1, ANO4_th=2024, TRIMESTRE_th=2)
    configuracion = ct.configuracion_rf_sin_tope(1, (1,))
    with pytest.raises(va.FugaHoldoutError):
        ct.ajustar_rf_sin_tope(holdout, configuracion)


def test_sensibilidad_entrada_con_umbral_y_cupo():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.05, 0.5, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    s = ct.sensibilidad_cambio(y, p, "entrada", prevalencia_train=0.2)
    assert s["sensibilidad_umbral"] == 0.5 and s["precision_umbral"] == 0.5 and s["fraccion_marcada_umbral"] == 0.2
    # Cupo del 20%: las dos filas de mayor puntaje (0,9 y 0,5), una sola es evento.
    assert s["sensibilidad_cupo"] == pytest.approx(0.5) and s["precision_cupo"] == pytest.approx(0.5)


def test_sensibilidad_permanencia_es_sobre_la_salida():
    y = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    p = np.array([0.1, 0.95, 0.5, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95])
    s = ct.sensibilidad_cambio(y, p, "permanencia", prevalencia_train=0.8)
    # Marcadas como salida: p̂ < 0,8 -> filas 0 y 2; salidas observadas: filas 0 y 1.
    assert s["sensibilidad_umbral"] == 0.5 and s["precision_umbral"] == 0.5
    assert s["sensibilidad_cupo"] == pytest.approx(0.5)


def test_cupo_reparte_los_empates_en_el_corte():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.3, 0.3, 0.3, 0.3])
    p[0] = 0.31
    s = ct.sensibilidad_cambio(y, p, "entrada", prevalencia_train=0.5)
    # Cupo de 2 filas: la de 0,31 (evento) y 1 de las 3 empatadas en 0,3 (1/3 evento).
    assert s["sensibilidad_cupo"] == pytest.approx((1 + 1 / 3) / 2)
    assert s["precision_cupo"] == pytest.approx((1 + 1 / 3) / 2)


def test_sensibilidad_ponderada_equivale_a_repetir_filas():
    y = np.array([1, 0, 0, 1])
    p = np.array([0.6, 0.4, 0.2, 0.1])
    ponderada = ct.sensibilidad_cambio(y, p, "entrada", 0.3, w=np.array([2.0, 1.0, 1.0, 1.0]))
    repetida = ct.sensibilidad_cambio(np.array([1, 1, 0, 0, 1]), np.array([0.6, 0.6, 0.4, 0.2, 0.1]), "entrada", 0.3)
    for clave, valor in repetida.items():
        assert ponderada[clave] == pytest.approx(valor)


def test_persistencia_sensibilidad_cero_y_cupo_na(pares_h1):
    entrada = pares_h1[~pares_h1["pobre_t"]].head(30)
    permanencia = pares_h1[pares_h1["pobre_t"]].head(30)
    for objetivo, datos in (("entrada", entrada), ("permanencia", permanencia)):
        p = ct.predecir_persistencia(datos, objetivo).to_numpy()
        y = datos["pobre_th"].astype(float).to_numpy()
        s = ct.sensibilidad_cambio(y, p, objetivo, prevalencia_train=0.3)
        assert s["sensibilidad_umbral"] == 0 and np.isnan(s["precision_umbral"])
        assert np.isnan(s["sensibilidad_cupo"]) and np.isnan(s["precision_cupo"])
    assert (ct.predecir_persistencia(entrada, "trayectoria") == 0).all()


def test_sensibilidad_rechaza_trayectoria():
    with pytest.raises(ValueError):
        ct.sensibilidad_cambio(np.zeros(3), np.zeros(3), "trayectoria", 0.1)


def test_evaluar_con_sensibilidad_contrastes_pareados():
    rng = np.random.default_rng(1)
    n = 400
    y = pd.Series((rng.uniform(size=n) < 0.2).astype(float))
    buena = pd.Series(np.clip(0.2 + 0.5 * (y - 0.2) + rng.normal(0, 0.05, n), 0.01, 0.99))
    decil = pd.Series(np.full(n, 0.2) + rng.normal(0, 0.01, n))
    vivienda = pd.DataFrame({"CODUSU": [f"V{i // 2}" for i in range(n)], "AGLOMERADO_t": 1})
    tabla = ct.evaluar_con_sensibilidad({"decil_ratio": decil, "buena": buena}, y, "entrada", 0.2, vivienda,
                                        [("buena_vs_decil", "buena", "decil_ratio")], n_boot=20)
    dif = tabla[tabla["es_contraste"]].set_index("metrica")
    assert dif.loc["log_loss", "valor"] < 0 and dif.loc["sensibilidad_umbral", "valor"] > 0
    assert {"ic95_low", "ic95_high"} <= set(tabla.columns)


def test_marcar_contrastes_respeta_direccion_banda_y_calibracion():
    dif = pd.DataFrame({
        "metrica": ["log_loss", "log_loss", "auc_roc", "sensibilidad_umbral", "diferencia_media_predicha"],
        "valor": [-0.01, -0.001, 0.02, -0.05, 0.03],
        "ic95_low": [-0.02, -0.002, 0.01, -0.08, 0.01],
        "ic95_high": [-0.005, -0.0005, 0.03, -0.02, 0.05],
        "banda": [0.002, 0.002, 0.005, np.nan, 0.001]})
    marcado = ct.marcar_contrastes(dif)
    assert marcado["mejora"].tolist()[:4] == [True, False, True, False]
    assert marcado["empate"].iloc[1] and marcado["empeora"].iloc[3]
    assert pd.isna(marcado["mejora"].iloc[4])


def test_marcar_contrastes_banda_nan_equivale_a_banda_cero():
    dif = pd.DataFrame({
        "metrica": ["auc_pr_relativa", "auc_pr_relativa", "sensibilidad_umbral", "sensibilidad_umbral"],
        "valor": [0.0004, 0.0004, -0.0003, 0.0001],
        "ic95_low": [0.0001, -0.0002, -0.0005, -0.0002],
        "ic95_high": [0.0008, 0.0009, -0.0001, 0.0004]})
    con_nan = ct.marcar_contrastes(dif.assign(banda=np.nan))
    con_cero = ct.marcar_contrastes(dif.assign(banda=0.0))
    for columna in ("mejora", "empeora", "empate"):
        assert con_nan[columna].tolist() == con_cero[columna].tolist()
    assert con_nan["mejora"].tolist() == [True, False, False, False]
    assert con_nan["empeora"].tolist() == [False, False, True, False]


def test_puesto_pareado():
    puesto = ct.puesto_pareado(pd.Series({"gradient_boosting": 0.0, "random_forest": 0.002, "xgboost": -0.001}))
    assert puesto.to_dict() == {"gradient_boosting": 2, "random_forest": 3, "xgboost": 1}


def test_descomposicion_error_suma_y_separa_el_nivel():
    rng = np.random.default_rng(3)
    y = rng.normal(size=500)
    p = 0.5 * y + rng.normal(0, 0.3, 500)
    base = ct.descomposicion_error(y, p)
    assert base["sesgo2"] + base["varianza_residuo"] == pytest.approx(base["error_cuadratico"])
    corrida = ct.descomposicion_error(y, p + 0.2)
    # Correr el nivel solo cambia el sesgo: la dispersión del residuo y la correlación quedan iguales.
    assert corrida["varianza_residuo"] == pytest.approx(base["varianza_residuo"])
    assert corrida["correlacion"] == pytest.approx(base["correlacion"])
    assert corrida["sesgo"] == pytest.approx(base["sesgo"] - 0.2)
    assert np.isnan(ct.descomposicion_error(y, np.zeros(500))["correlacion"])


def test_folds_train_repetido_detecta_hueco_de_destinos():
    # Orígenes 2003–2006 y 2009 con h=4: ningún destino en 2008, así que los folds 2008 y 2009 comparten el train.
    filas = [{"ANO4_t": a, "TRIMESTRE_t": t, "ANO4_th": a + 1, "TRIMESTRE_th": t, "era": "historica"}
             for a in (2003, 2004, 2005, 2006, 2009) for t in (1, 2, 3, 4)]
    filas += [{"ANO4_t": 2008, "TRIMESTRE_t": 1, "ANO4_th": 2009, "TRIMESTRE_th": 1, "era": "historica"}]
    folds = ct.folds_train_repetido(pd.DataFrame(filas), 4).set_index("anio_test")
    assert folds.loc[2009, "train_igual_al_anterior"] and not folds.loc[2008, "train_igual_al_anterior"]
    assert folds.loc[2009, "ultimo_destino_observado_train"] == folds.loc[2008, "ultimo_destino_observado_train"]


def test_perdidas_fuerzas_en_frio_coincide_con_entrenar_fold(pares_h1):
    configuracion = mo.Configuracion("entrada", "simetrica", 1, "lineal_regularizado", "imputacion_excluye", COLUMNAS,
                                     (), "l2")
    train, _ = mo.datos_fold_configuracion(pares_h1, 2021, configuracion)
    perdidas = ct.perdidas_fuerzas_en_frio(train, configuracion, mo.FUERZAS_LINEAL)
    modelo = mo.entrenar_fold(train, configuracion)
    for fuerza, valor in modelo.info["perdidas_validacion"].items():
        assert perdidas[fuerza] == pytest.approx(valor)


def test_grilla_rf_hoja_amplia_debajo_del_borde_del_09b():
    hojas_09b = {g["min_samples_leaf"] for g in tc.GRILLAS["random_forest"]}
    assert max(g["min_samples_leaf"] for g in ct.GRILLA_RF_HOJA) < min(hojas_09b)
    assert {g["max_features"] for g in ct.GRILLA_RF_HOJA} == {g["max_features"] for g in tc.GRILLAS["random_forest"]}


def test_entrenar_lineal_con_max_iter_reproduce_y_cambia_iteraciones(pares_h1):
    configuracion = mo.Configuracion("trayectoria", "simetrica", 1, "lineal_regularizado", "imputacion_excluye",
                                     COLUMNAS, (), "lasso")
    train, test = mo.datos_fold_configuracion(pares_h1, 2021, configuracion)
    base = mo.entrenar_fold(train, configuracion, warm_start_lineal=True)
    igual, _ = ct.entrenar_lineal_con_max_iter(train, configuracion, 5000)
    assert np.allclose(mo.predecir(base, test), mo.predecir(igual, test))
    corto, avisos = ct.entrenar_lineal_con_max_iter(train, configuracion, 1)
    assert corto.estimador.max_iter == 1 and avisos > 0
    assert mo._estimador_lineal("trayectoria", "lasso", 1.0, 10).max_iter == 5000
