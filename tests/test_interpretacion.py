"""Tests de `interpretacion`: aditividad del SHAP, promedio entre semillas, bloques,
tramos de valor, dependencia, ρ/Jaccard, perfiles y muestreo estratificado."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

import interpretacion as it
import modelos as mo
from test_modelos import COLUMNAS, _pares


@pytest.fixture(scope="module")
def datos():
    pares = _pares(1, por_trimestre=15)
    x = mo.preparar_x_gb(pares, list(COLUMNAS))
    boosters = []
    for semilla in (1, 2, 3):
        parametros = {"objective": "binary", "num_leaves": 7, "min_data_in_leaf": 20, "feature_fraction": 0.8,
                      "bagging_fraction": 0.8, "bagging_freq": 1, "seed": semilla, "verbose": -1,
                      "deterministic": True, "num_threads": 1}
        boosters.append(lgb.train(parametros, lgb.Dataset(x, pares["pobre_th"].astype(float)), num_boost_round=30))
    return pares, x, boosters


def test_contribuciones_suman_la_prediccion_cruda(datos):
    _, x, boosters = datos
    shap, sesgo = it.contribuciones(boosters[0], x)
    np.testing.assert_allclose(shap.sum(axis=1) + sesgo, boosters[0].predict(x, raw_score=True), atol=1e-9)
    assert list(shap.columns) == list(x.columns)


def test_promedio_de_semillas_es_lineal(datos):
    _, x, boosters = datos
    resultado = it.shap_semillas(boosters, x)
    crudas = np.mean([b.predict(x, raw_score=True) for b in boosters], axis=0)
    np.testing.assert_allclose(resultado["promedio"].sum(axis=1) + resultado["sesgo"], crudas, atol=1e-9)
    assert resultado["importancia_semilla"].shape == (3, len(COLUMNAS))
    desvio = it.desvio_logodds(resultado["cruda"])
    assert 0 <= desvio["desvio_mediana"] <= desvio["desvio_max"]


def test_aditividad_rota_falla(datos, monkeypatch):
    _, x, boosters = datos
    original = boosters[0].predict

    def corrida(data, **kw):
        valores = original(data, **kw)
        return valores + 1.0 if kw.get("raw_score") else valores
    monkeypatch.setattr(boosters[0], "predict", corrida)
    with pytest.raises(it.AditividadError):
        it.contribuciones(boosters[0], x)


def test_bloques_shap_particionan_x_principal():
    for objetivo, h in mo.X_PRINCIPAL_VERSION:
        columnas = mo.columnas_x_principal(objetivo, h)
        bloques = it.bloques_shap(columnas, h)
        assert sorted(c for cols in bloques.values() for c in cols) == sorted(columnas)
    assert "ampliada" in it.bloques_shap(mo.columnas_x_principal("entrada", 1), 1)
    assert it.bloques_shap(mo.columnas_x_principal("permanencia", 1), 1)["geografia"] == ["aglomerado_t"]
    with pytest.raises(ValueError):
        it.bloques_shap([*mo.columnas_x_principal("permanencia", 4), "columna_rara"], 4)


def test_importancia_bloques_principal_respeta_cancelaciones():
    shap = pd.DataFrame({"a": [1.0, -1.0], "b": [-1.0, 1.0], "c": [0.5, 0.5]})
    tabla = it.importancia_bloques(shap, {"ab": ["a", "b"], "c": ["c"]}, pd.Series(["x", "y"]))
    total = tabla[tabla["grupo"] == "total"].set_index("bloque")
    assert total.loc["ab", "abs_suma_media"] == 0 and total.loc["ab", "suma_abs_medias"] == 2
    assert set(tabla["grupo"]) == {"total", "x", "y"}


def test_tramos_por_nivel_o_quintiles_con_bordes_unificados():
    assert it.tramos_valor(pd.Series([0, 1, 2, 3, 0]))["tipo"] == "nivel"
    assert it.tramos_valor(pd.Series(pd.Categorical(list("abcdefg"))))["categorica_mas_de_5"]
    continua = it.tramos_valor(pd.Series(np.arange(100, dtype=float)))
    assert continua["tipo"] == "quintil" and len(continua["bordes"]) == 4 and continua["bordes_unificados"] == 0
    concentrada = it.tramos_valor(pd.Series([0.0] * 80 + list(np.arange(1, 21, dtype=float))))
    assert concentrada["bordes_unificados"] == 2 and concentrada["bordes"] == [0.0, pytest.approx(0.2)]
    tramos = it.asignar_tramo(pd.Series([0.0, 5.0, np.nan]), concentrada)
    assert tramos.iloc[2] == it.SIN_DATO and tramos.iloc[0] != tramos.iloc[1]


def test_bandas_de_posicion_y_n_chico():
    bandas = it.banda_posicion(pd.Series([0.2, 0.5, 0.99, 1.0, 1.7, 2.0, np.nan]))
    assert bandas.tolist() == ["<0,5", "0,5-1", "0,5-1", "1-1,5", "1,5-2", ">=2", it.SIN_DATO]
    conteo = it.n_por_banda(bandas)
    assert conteo["n_chico"].all() and conteo["n"].sum() == 7


def test_dependencia_y_cambio_de_signo():
    n = 400
    ratio = pd.Series(np.r_[np.full(n // 2, 0.4), np.full(n // 2, 2.5)])
    x = pd.DataFrame({"v": np.tile([0, 1], n // 2)})
    shap = pd.DataFrame({"v": np.where(ratio < 1, 1.0, -1.0)})
    tabla = it.dependencia(shap, x, ["v"], {"v": it.tramos_valor(x["v"])}, it.banda_posicion(ratio))
    assert tabla["graficable"].all() and set(tabla["banda"]) == {"<0,5", ">=2", "todas"}
    signos = it.cambios_signo(tabla)
    assert signos["cambia_signo"].all()


def test_rho_jaccard_y_todos_los_pares():
    a = pd.Series(np.arange(20, dtype=float), index=[f"v{i}" for i in range(20)])
    identico = it.rho_jaccard(a, a)
    assert identico["rho"] == pytest.approx(1) and identico["jaccard_top10"] == 1 and identico["cumple"]
    invertido = it.rho_jaccard(a, a[::-1].set_axis(a.index))
    assert invertido["rho"] == pytest.approx(-1) and invertido["jaccard_top10"] == 0 and not invertido["cumple"]
    pares = it.pares_estabilidad({"x": a, "y": a, "z": a * 2})
    assert len(pares) == 3 and pares["cumple"].all()


def test_perfiles_bloques_y_composicion():
    sumas = pd.DataFrame({"laboral": [2.0, 2.0, 0.0, 0.0], "vivienda": [0.0, 0.0, 0.0, 0.0]})
    riesgo = np.array([True, True, False, False])
    perfil = it.perfil_bloques(sumas, riesgo).set_index("bloque")
    assert perfil.loc["laboral", "diferencia"] == 1 and perfil.loc["vivienda", "diferencia"] == 0
    datos = pd.DataFrame({"era": ["historica", "historica", "regional_2016", "regional_2016"]})
    composicion = it.perfil_composicion(datos, riesgo, ["era"]).set_index("nivel")
    assert composicion.loc["historica", "diferencia_pp"] == 50 and composicion.loc["historica", "razon"] == 2


def test_muestra_estratificada_proporcional_y_determinista():
    estratos = pd.Series(["a"] * 600 + ["b"] * 300 + ["c"] * 100)
    muestra = it.muestra_estratificada(estratos, 100, semilla=7)
    assert len(muestra) == 100 and muestra.is_unique
    assert estratos[muestra].value_counts().to_dict() == {"a": 60, "b": 30, "c": 10}
    assert muestra.equals(it.muestra_estratificada(estratos, 100, semilla=7))
    assert len(it.muestra_estratificada(estratos.head(50), 100, semilla=7)) == 50
