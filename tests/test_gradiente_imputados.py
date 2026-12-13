"""Tests de `gradiente_imputados`: configuraciones por nivel, banda de K = 1, marca y regla sobre el Δ con
signo, lectura de |sesgo| y tasas del mecanismo (solo train)."""
import numpy as np
import pandas as pd
import pytest

import curva_aprendizaje as ca
import gradiente_imputados as gi
import modelos as mo
import validacion as va


def test_configuraciones_niveles_usan_los_ids_de_los_bloques_a_y_c():
    niveles = gi.configuraciones_niveles("permanencia", 4)
    assert {n: c.criterio_imputacion for n, c in niveles.items()} == gi.NIVELES
    assert len({mo.id_configuracion(c) for c in niveles.values()}) == 3
    assert all(not c.semillas for c in niveles.values())


def test_configuraciones_banda_de_excluye_son_las_del_bloque_d():
    for nivel in gi.NIVELES_BANDA:
        configuraciones = gi.configuraciones_banda("entrada", 1, nivel)
        assert [c.semillas for c in configuraciones] == [(s,) for s in gi.SEMILLAS_BANDA]
    excluye = gi.configuraciones_banda("entrada", 1, "excluye")
    bloque_d = [mo.configuracion_bloque_d("entrada", 1, mo.VERSION_X, (s,)) for s in gi.SEMILLAS_BANDA]
    assert [mo.id_configuracion(c) for c in excluye] == [mo.id_configuracion(c) for c in bloque_d]


def _tabla_banda():
    return pd.DataFrame({"objetivo_modelado": "permanencia", "h": 4, "anio_test": [2020, 2021], "k": 1,
                         "metrica": gi.METRICA_SESGO, "p95": [0.02, 0.01]})


def test_banda_k_propia_mayor_y_absoluto():
    banda = _tabla_banda()
    assert gi.banda_k(banda, "permanencia", 4, 2021, gi.METRICA_SESGO) == 0.01
    assert gi.banda_k(banda, "permanencia", 4, 2009, gi.METRICA_SESGO) == 0.02
    assert gi.banda_k(banda, "permanencia", 4, 2021, gi.METRICA_SESGO_ABSOLUTO) == 0.01
    with pytest.raises(ValueError):
        gi.banda_k(banda, "permanencia", 4, 2021, gi.METRICA_SESGO, k=5)


def test_banda_fold_sigue_el_preregistro():
    assert gi.banda_fold(0.01, 0.015, 1.5) == 0.015
    assert gi.banda_fold(0.01, 0.005, 1.5) == 0.01
    assert gi.banda_fold(0.01, float("nan"), 1.5) == pytest.approx(0.015)
    assert gi.banda_fold(0.01, float("nan"), 0.7) == 0.01


def test_p95_semillas_cero_con_semillas_iguales_y_positivo_si_difieren():
    y = np.array([0, 1, 1, 0, 1, 0, 1, 1], dtype=float)
    iguales = np.tile(np.full(8, 0.6), (5, 1))
    assert gi.p95_semillas(iguales, y, "permanencia", 2021) == 0.0
    distintas = iguales + np.arange(5)[:, None] * 0.01
    assert gi.p95_semillas(distintas, y, "permanencia", 2021) > 0


def test_marcar_direccion_y_clasificar():
    assert gi.marcar_direccion(-0.02, -0.03, -0.01, 0.005) == "baja"
    assert gi.marcar_direccion(-0.004, -0.006, -0.002, 0.005) == "dentro"
    assert gi.marcar_direccion(0.02, 0.01, 0.03, 0.005) == "sube"
    marcas = pd.Series(["baja"] * 7 + ["dentro"] * 4 + ["sube"] * 2)
    deltas = pd.Series([-1.0] * 7 + [0.0] * 4 + [1.0] * 2)
    assert gi.clasificar(marcas, deltas) == "baja"
    tres_en_contra = pd.Series(["baja"] * 7 + ["dentro"] * 3 + ["sube"] * 3)
    assert gi.clasificar(tres_en_contra, deltas) == "no distinguible"
    pocas = pd.Series(["baja"] * 6 + ["dentro"] * 7)
    assert gi.clasificar(pocas, deltas) == "no distinguible"


def test_gradiente_y_lectura_sesgo():
    assert gi.gradiente_supera_ruido("baja", [-0.01, -0.002])
    assert not gi.gradiente_supera_ruido("baja", [-0.01, 0.001])
    assert not gi.gradiente_supera_ruido("no distinguible", [-0.01, -0.01])
    assert gi.lectura_sesgo("sube") == "aleja" and gi.lectura_sesgo("baja") == "acerca"
    assert gi.lectura_sesgo("no distinguible") == "no distinguible"


def test_sesgo_negativo_que_se_aleja_marca_aleja():
    rng = np.random.default_rng(3)
    n = 3000
    y = (rng.random(n) < 0.7).astype(float)
    vivienda = pd.DataFrame({"CODUSU": [f"V{i // 2}" for i in range(n)], "AGLOMERADO_t": 1})
    alineado = pd.DataFrame({"y_observado": y, "excluye": np.full(n, 0.69), "conserva": np.full(n, 0.64)})
    tabla = ca.evaluar_fold(alineado, ["excluye", "conserva"], "permanencia",
                            [("conserva_menos_excluye", ["conserva"], ["excluye"])], vivienda, n_boot=100)
    fila = tabla[tabla["variante"] == "conserva_menos_excluye"].set_index("metrica")
    con_signo, absoluto = fila.loc[gi.METRICA_SESGO], fila.loc[gi.METRICA_SESGO_ABSOLUTO]
    assert gi.marcar_direccion(con_signo["valor"], con_signo["ic95_low"], con_signo["ic95_high"], 0.005) == "baja"
    marca = gi.marcar_direccion(absoluto["valor"], absoluto["ic95_low"], absoluto["ic95_high"], 0.005)
    assert gi.lectura_sesgo(gi.clasificar(pd.Series([marca] * 3), pd.Series([absoluto["valor"]] * 3))) == "aleja"


def _pares_mecanismo():
    filas = []
    for i, (era, punta, pobre_t, pobre_th) in enumerate([
            ("historica", "ninguna", True, True), ("historica", "ninguna", True, False),
            ("historica", "ambas", True, False), ("historica", "solo_t", True, False),
            ("historica", "solo_th", False, True), ("regional_2016", "ninguna", True, True),
            ("regional_2016", "ninguna", False, False), ("historica", "ninguna", True, None)]):
        filas.append({"CODUSU": f"V{i}", "NRO_HOGAR_t": 1, "NRO_HOGAR_th": 1, "ANO4_t": 2010 if era == "historica"
                      else 2018, "TRIMESTRE_t": 1, "ANO4_th": 2011 if era == "historica" else 2019, "TRIMESTRE_th": 1,
                      "era": era, "pobre_t": pobre_t, "pobre_th": pobre_th,
                      "imputado_t": punta in ("ambas", "solo_t"), "imputado_th": punta in ("ambas", "solo_th"),
                      "fraccion_max_par": 0.0 if punta == "ninguna" else (0.8 if punta == "ambas" else 0.3),
                      "peso_normalizado_trimestre": 1.0 + i})
    return pd.DataFrame(filas)


def test_tasa_por_imputacion_permanencia_y_entrada():
    tabla = gi.tasa_por_imputacion(_pares_mecanismo(), "permanencia")
    puntas = tabla[(tabla["corte"] == "punta") & (tabla["era"] == "historica")].set_index("valor")
    assert puntas.loc["ninguna", "n"] == 2 and puntas.loc["ninguna", "tasa_sin_ponderar"] == 0.5
    assert puntas.loc["ninguna", "tasa_ponderada"] == pytest.approx(2 / 3)
    assert puntas.loc["ambas", "tasa_sin_ponderar"] == 1.0 and "solo_th" not in puntas.index
    tramos = tabla[(tabla["corte"] == "tramo_fraccion") & (tabla["era"] == "historica")].set_index("valor")
    assert tramos.loc[">0,5", "n"] == 1 and tramos.loc["≤0,5", "n"] == 1
    entrada = gi.tasa_por_imputacion(_pares_mecanismo(), "entrada")
    assert set(entrada["evento"]) == {"entrada"}
    assert entrada[(entrada["era"] == "historica") & (entrada["valor"] == "solo_th")]["tasa_sin_ponderar"].item() == 1.0


def test_tasa_por_imputacion_rechaza_holdout():
    pares = _pares_mecanismo()
    pares.loc[0, ["ANO4_t", "ANO4_th"]] = 2023
    with pytest.raises(va.FugaHoldoutError):
        gi.tasa_por_imputacion(pares, "permanencia")
