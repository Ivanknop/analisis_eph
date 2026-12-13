"""Tests de `serie_pobreza`: semestres, tasas con exclusiones, lectura del Cuadro 1 del INDEC, brechas por
período (semestral y anual), corte de la línea en el hueco y formato con coma."""
import numpy as np
import pandas as pd
import pytest

import serie_pobreza as sp


def test_semestres_y_componentes():
    assert sp.componentes_semestre(2019, 2) == ((2019, 3), (2019, 4))
    semestres = sp.semestres_regulares((2016, 2), (2018, 1))
    assert semestres == [(2016, 2), (2017, 1), (2017, 2), (2018, 1)]
    assert len(sp.semestres_regulares()) == 19


def _hogares():
    return pd.DataFrame({"AGLOMERADO": [1, 1, 38, 2], "pobre": [True, False, True, True],
                         "indigente": [False, False, True, True], "PONDIH": [1.0, 1.0, 2.0, 0.0],
                         "n_miembros": [4, 1, 3, 2], "ingreso_no_declarado": [False, False, False, True]})


def test_tasas_pondera_por_hogar_y_personas_y_excluye():
    todas = sp.tasas(_hogares(), "PONDIH")
    assert todas["pobreza_hogares"] == pytest.approx(100 * 3 / 4)
    assert todas["pobreza_personas"] == pytest.approx(100 * (4 + 6) / (4 + 1 + 6))
    comparables = sp.tasas(_hogares(), "PONDIH", sp.AGLOMERADOS_NO_COMPARABLES, excluir_no_declarado=True)
    assert comparables["pobreza_hogares"] == pytest.approx(50.0)
    assert comparables["indigencia_personas"] == 0.0


@pytest.mark.parametrize("etiqueta,esperado", [
    ("2do. semestre 2016", (2016, 2, False)), ("1er semestre 2020", (2020, 1, False)),
    ("2do. semestre 2019 (1)", (2019, 2, False)), ("2do semestre 2024", (2024, 2, False)),
    ("1er. semestre 2026*", (2026, 1, True))])
def test_semestre_desde_etiqueta(etiqueta, esperado):
    assert sp.semestre_desde_etiqueta(etiqueta) == esperado


def test_semestre_desde_etiqueta_rechaza_otra_cosa():
    with pytest.raises(ValueError):
        sp.semestre_desde_etiqueta("Indicador")


def test_leer_cuadro_1_indec(tmp_path):
    crudo = pd.DataFrame(np.nan, index=range(12), columns=range(3), dtype=object)
    crudo.iloc[0, 0] = "Cuadro 1. Pobreza e indigencia. Total 31 aglomerados urbanos"
    crudo.iloc[2] = ["Indicador", "2do. semestre 2016", "1er. semestre 2017"]
    for indicador, fila in sp.FILAS_CUADRO_1.items():
        crudo.iloc[fila, 1:] = [fila + 0.5, fila + 1.5]
    ruta = tmp_path / "cuadro.xlsx"
    crudo.to_excel(ruta, sheet_name="Cuadro 1", header=False, index=False)
    tabla = sp.leer_cuadro_1_indec(ruta)
    assert len(tabla) == 8
    fila = tabla[(tabla["ANO4"] == 2017) & (tabla["indicador"] == "pobreza_personas")].iloc[0]
    assert fila["SEMESTRE"] == 1 and fila["valor"] == 7.5


def test_brechas_resumen_semestral_y_anual():
    tabla = pd.DataFrame({"ANO4": [2003, 2004, 2004, 2010, 2010], "brecha": [-1.0, -2.0, 0.0, -0.4, -0.6]})
    resumen = sp.brechas_resumen(tabla, "brecha", {"p1": (2003, 2009), "p2": (2010, 2015)})
    assert resumen["p1_media_semestral"] == pytest.approx(-1.0)
    assert resumen["p1_media_anual"] == pytest.approx(-1.0)
    assert resumen["p2_media_anual"] == pytest.approx(-0.5)
    assert resumen["max_abs_anual"] == pytest.approx(1.0)
    assert resumen["max_abs_semestral"] == pytest.approx(2.0)


def test_cortar_en_hueco_y_posicion():
    assert sp.posicion_semestre(2016, 2) == 2016.75
    xs, ys = sp.cortar_en_hueco(np.array([2015.25, 2016.75, 2017.25]), np.array([1.0, 2.0, 3.0]))
    assert len(xs) == 4 and np.isnan(xs[1]) and np.isnan(ys[1])
    sin_hueco, _ = sp.cortar_en_hueco(np.array([2003.75, 2004.25]), np.array([1.0, 2.0]))
    assert not np.isnan(sin_hueco).any()


def test_con_coma():
    assert sp.con_coma(30.0) == "30"
    assert sp.con_coma(-0.954, 1) == "-1,0"
