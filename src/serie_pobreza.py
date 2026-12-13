"""Figura 1 del informe (notebook 05g): tasas semestrales de pobreza e indigencia desde la capa `02b` (solo
lectura), contraste con la serie comparable de Tornarolli (2018) y con la serie oficial del INDEC."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from distancia_linea_pobreza import tasa_ponderada

# Agregados por INDEC en 2006T3: fuera de una serie de aglomerados constantes desde 2003 (05c).
AGLOMERADOS_NO_COMPARABLES = frozenset({38, 91, 93})
GRAN_RESISTENCIA = 8
USHUAIA_RIO_GRANDE = 31
INDICADORES = ("pobreza_hogares", "pobreza_personas", "indigencia_hogares", "indigencia_personas")
CLAVE_HOGAR = ["CODUSU", "NRO_HOGAR"]
FILAS_CUADRO_1 = {"pobreza_hogares": 5, "pobreza_personas": 6, "indigencia_hogares": 9, "indigencia_personas": 10}
FILA_ENCABEZADO_CUADRO_1 = 2


def componentes_semestre(anio: int, semestre: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Trimestres (año, trimestre) que forman el semestre."""
    return ((anio, 1), (anio, 2)) if semestre == 1 else ((anio, 3), (anio, 4))


def semestres_regulares(desde: tuple[int, int] = (2016, 2), hasta: tuple[int, int] = (2025, 2)) -> list[tuple[int, int]]:
    """Semestres (año, semestre) de `desde` a `hasta`, inclusive."""
    salida, actual = [], desde
    while actual <= hasta:
        salida.append(actual)
        actual = (actual[0], 2) if actual[1] == 1 else (actual[0] + 1, 1)
    return salida


def leer_trimestre(raiz_02b: Path, raiz_nucleo: Path, anio: int, trimestre: int) -> pd.DataFrame:
    """Hogares del trimestre en `02b`, con `n_miembros` (la capa histórica lo trae; en la regular se cuenta en
    `02_nucleo/individual`)."""
    hogar = pd.read_parquet(raiz_02b / f"ANO4={anio}" / f"TRIMESTRE={trimestre}" / "data.parquet")
    if "n_miembros" in hogar.columns:
        return hogar
    individual = pd.read_parquet(raiz_nucleo / f"ANO4={anio}" / f"TRIMESTRE={trimestre}" / "data.parquet",
                                 columns=CLAVE_HOGAR)
    miembros = individual.groupby(CLAVE_HOGAR).size().rename("n_miembros").reset_index()
    return hogar.merge(miembros, on=CLAVE_HOGAR, how="left", validate="one_to_one")


def tasas(hogares: pd.DataFrame, peso_hogar: str, excluir_aglomerados: frozenset | set = frozenset(),
          excluir_no_declarado: bool = False) -> dict[str, float]:
    """Las cuatro tasas (%) del conjunto: hogares ponderados por `peso_hogar`, personas por `peso_hogar` ×
    `n_miembros`."""
    datos = hogares[~hogares["AGLOMERADO"].isin(excluir_aglomerados)]
    if excluir_no_declarado:
        datos = datos[~datos["ingreso_no_declarado"].astype("boolean").fillna(False).to_numpy(bool)]
    datos = datos.assign(peso_personas=datos[peso_hogar] * datos["n_miembros"])
    return {"pobreza_hogares": tasa_ponderada(datos, "pobre", peso_hogar),
            "pobreza_personas": tasa_ponderada(datos, "pobre", "peso_personas"),
            "indigencia_hogares": tasa_ponderada(datos, "indigente", peso_hogar),
            "indigencia_personas": tasa_ponderada(datos, "indigente", "peso_personas")}


def semestre_desde_etiqueta(etiqueta: str) -> tuple[int, int, bool]:
    """(año, semestre, provisorio) de una etiqueta del Cuadro 1 del INDEC ("2do. semestre 2019 (1)",
    "1er. semestre 2026*")."""
    encontrado = re.search(r"(1er|2do)\.?\s+semestre\s+(\d{4})(\*?)", str(etiqueta))
    if encontrado is None:
        raise ValueError(f"etiqueta de semestre no reconocida: {etiqueta!r}")
    return int(encontrado.group(2)), 1 if encontrado.group(1) == "1er" else 2, encontrado.group(3) == "*"


def leer_cuadro_1_indec(ruta: Path) -> pd.DataFrame:
    """Cuadro 1 (total 31 aglomerados) en formato largo: `ANO4`, `SEMESTRE`, `etiqueta`, `provisorio`,
    `indicador`, `valor`."""
    crudo = pd.read_excel(ruta, sheet_name="Cuadro 1", header=None)
    encabezado = crudo.iloc[FILA_ENCABEZADO_CUADRO_1]
    filas = []
    for columna in range(1, crudo.shape[1]):
        etiqueta = encabezado.iloc[columna]
        if pd.isna(etiqueta):
            continue
        anio, semestre, provisorio = semestre_desde_etiqueta(etiqueta)
        for indicador, fila in FILAS_CUADRO_1.items():
            filas.append({"ANO4": anio, "SEMESTRE": semestre, "etiqueta": str(etiqueta).strip(),
                          "provisorio": provisorio, "indicador": indicador,
                          "valor": float(crudo.iloc[fila, columna])})
    return pd.DataFrame(filas)


def brechas_resumen(tabla: pd.DataFrame, columna: str, cortes: dict[str, tuple[int, int]]) -> dict[str, float]:
    """Por período de `cortes` ({nombre: (año_desde, año_hasta)}): media semestral, media de los promedios
    anuales y máximo |promedio anual|."""
    anual = tabla.groupby("ANO4")[columna].mean()
    salida = {}
    for nombre, (desde, hasta) in cortes.items():
        semestral = tabla.loc[tabla["ANO4"].between(desde, hasta), columna]
        promedios = anual[anual.index.to_series().between(desde, hasta)]
        salida[f"{nombre}_media_semestral"] = float(semestral.mean())
        salida[f"{nombre}_media_anual"] = float(promedios.mean())
        salida[f"{nombre}_max_abs_anual"] = float(promedios.abs().max())
    salida["max_abs_anual"] = float(anual.abs().max())
    salida["max_abs_semestral"] = float(tabla[columna].abs().max())
    return salida


def posicion_semestre(anio: int | pd.Series, semestre: int | pd.Series):
    """Posición en el eje temporal: punto medio del semestre (2016-II → 2016,75)."""
    return anio + (semestre - 1) * 0.5 + 0.25


def cortar_en_hueco(x: np.ndarray, y: np.ndarray, salto_maximo: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Inserta NaN donde dos puntos consecutivos están a más de `salto_maximo` años, para que la línea no los una."""
    orden = np.argsort(x)
    x, y = np.asarray(x, float)[orden], np.asarray(y, float)[orden]
    cortes = np.where(np.diff(x) > salto_maximo + 1e-9)[0] + 1
    return np.insert(x, cortes, np.nan), np.insert(y, cortes, np.nan)


def con_coma(valor: float, decimales: int = 0) -> str:
    """Número con coma decimal (formato del informe impreso)."""
    return f"{valor:.{decimales}f}".replace(".", ",")
