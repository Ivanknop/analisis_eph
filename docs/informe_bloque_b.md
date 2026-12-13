# Bloque B: universo del train y curva de aprendizaje (informe, 2026-12-13)

Pregunta: ¿sumar 2003–2015 al train mejora la predicción del GB, y si mejora, viene del volumen o de la variedad de
épocas? El bloque es descriptivo y no cambia ninguna configuración del 14. Además entrena y guarda el GB final del
universo 2016+ (U1), que el 14 evalúa en el holdout como lectura descriptiva, fuera del ranking.

Alcance:
- todo es validación walk-forward dentro de train (destino ≤ 2022T4);
- el holdout no se abrió: 0 eventos `apertura_holdout` en `corridas.csv`, verificado antes de cada etapa y al final;
- todo es contribución predictiva, no efecto causal.

Marco (preregistro en `.claude/decisiones.md`, sección "Bloque B"):
- GB con X_PRINCIPAL por (objetivo, h), K = 5 (`SEMILLAS_X_PRINCIPAL`), `HIPERPARAMETROS_GB` fijos,
  `imputacion_excluye`, sin ponderar;
- todas las variantes se evalúan sobre las mismas filas (test limpio del fold, verificado por `CLAVE_PAR`);
- U1 = train con origen ≥ 2016; U2 = train completo 2003–2025 (las predicciones de X_PRINCIPAL del bloque D);
  U3 = U2 submuestreado por vivienda al N de U1 (3 extracciones);
- curva: 10, 25, 50 y 100% del train, submuestreado por vivienda, anidado, 3 extracciones;
- IC95% de un bootstrap de cluster por vivienda (200 réplicas, uno por fold); banda = banda de K = 5 del bloque D,
  combinada con el p95 entre extracciones donde hay submuestreo;
- regla (h=1, 4 folds): "mejora" si la mediana de Δ va a favor, ≥ 3 de 4 folds mejoran más allá del IC y de la
  banda y ≤ 1 empeora; "empeora", lo simétrico; si no, "no distinguible". h=4 (1 fold) sin regla.

Fuentes: notebook `13b_universo_curva_aprendizaje`, módulos `src/curva_aprendizaje.py` y `src/modelo_final.py`;
tablas en `data/meta/curva_*.csv`; figuras `figuras/13b_*.png`.

## 1. Folds comparables [confirmado, `curva_folds_comparables.csv`]

Con la regla de validación interna vigente (`modelos.validacion_utilizable`), U1 es entrenable en h=1 2019–2022 y en
h=4 2021, igual que lo anticipado en el preregistro. El notebook frena si la lista difiere; no frenó.

| (objetivo, h) | Fold | N train U2 | N train U1 | U1 / U2 | N test limpio |
|---|---|---|---|---|---|
| trayectoria 1 | 2019 / 2020 / 2021 / 2022 | 263.542 – 320.157 | 51.130 – 107.745 | 0,19 – 0,34 | 13.771 – 22.240 |
| entrada 1 | 2019 – 2022 | 186.920 – 227.348 | 40.132 – 80.560 | 0,21 – 0,35 | 10.000 – 16.031 |
| permanencia 1 | 2019 – 2022 | 76.622 – 92.809 | 10.998 – 27.185 | 0,14 – 0,29 | 3.771 – 6.209 |
| trayectoria 4 | 2021 | 236.718 | 68.502 | 0,29 | 15.523 |
| entrada 4 | 2021 | 166.321 | 52.483 | 0,32 | 11.091 |
| permanencia 4 | 2021 | 70.397 | 16.019 | 0,23 | 4.432 |

U3 iguala el N de U1 con viviendas enteras: N(U3) / N(U1) entre 1,000 y 1,00006 en las 45 extracciones. El desvío
máximo de la proporción por trimestre de origen frente al train completo es 0,39pp en U3, 1,65pp en la fracción del
10% de U2 y 1,95pp en la del 10% de U1 (`curva_submuestra.csv`).

## 2. Universo: U2 − U1, U3 − U1, U2 − U3 [confirmado, `curva_contrastes_resumen.csv`, `curva_contrastes_fold.csv`]

### Regla sobre la métrica principal (h=1, 4 folds)

Mediana de Δ (negativo = a favor de la primera); folds que mejoran / empeoran más allá del IC y de la banda.

| Objetivo | Métrica | U2 − U1 | U3 − U1 | U2 − U3 |
|---|---|---|---|---|
| trayectoria | RMSE | −0,00031; 1 / 0 → no distinguible | +0,00138; 0 / 1 → no distinguible | −0,00154; 2 / 0 → no distinguible |
| entrada | log loss | −0,00134; 2 / 1 → no distinguible | +0,00000; 0 / 0 → no distinguible | −0,00119; 2 / 0 → no distinguible |
| permanencia | log loss | −0,00263; 2 / 0 → no distinguible | +0,00229; 0 / 1 → no distinguible | **−0,00553; 3 / 0 → mejora** |

AUC (entrada, permanencia), misma regla:
- U2 − U1: +0,0014 y +0,0016, no distinguible;
- U3 − U1: +0,0002 y −0,0052, no distinguible;
- U2 − U3: +0,0016 (no distinguible) y +0,0071 (mejora en 3 de 4 folds).

Por fold (métrica principal), los folds que mejoran o empeoran más allá de ambos:
- trayectoria U2 − U1: mejora 2022. U3 − U1: empeora 2020. U2 − U3: mejora 2020 y 2022.
- entrada U2 − U1: mejora 2019 y 2022, empeora 2020. U2 − U3: mejora 2019 y 2021.
- permanencia U2 − U1: mejora 2019 y 2020. U3 − U1: empeora 2021. U2 − U3: mejora 2019, 2021 y 2022.

En los tres objetivos la mediana de U2 − U1 va a favor de U2 y la de U3 − U1 en contra de U3 (o en cero en entrada),
pero solo permanencia U2 − U3 pasa la regla.

### h=4, fold 2021 (descriptivo, sin regla)

| Objetivo | U2 − U1 | U3 − U1 | U2 − U3 |
|---|---|---|---|
| trayectoria (RMSE) | −0,0030, mejora | −0,0027, dentro | −0,0002, dentro |
| entrada (log loss) | −0,0023, mejora | −0,0012, dentro | −0,0012, dentro |
| permanencia (log loss) | −0,0019, dentro | +0,0045, dentro | −0,0063, dentro |

En h=4 la banda de U3 (√(banda_K5² + p95 entre extracciones²)) es 0,004–0,009, varias veces la de U2 − U1: con
3 extracciones y un solo fold, el ruido del submuestreo domina [inferido].

### Calibración de nivel (media predicha − observada) [confirmado, `curva_metricas_fold.csv`]

| Objetivo (h=1) | Fold | U1 | U2 | U3 (mediana de 3) |
|---|---|---|---|---|
| trayectoria | 2019 | +0,028 | +0,025 | +0,030 |
| | 2020 | +0,046 | +0,063 | +0,066 |
| | 2021 | −0,017 | −0,005 | +0,002 |
| | 2022 | +0,049 | +0,048 | +0,050 |
| entrada | 2019 | −0,018 | −0,012 | −0,014 |
| | 2020 | −0,019 | −0,026 | −0,025 |
| | 2021 | +0,010 | +0,003 | +0,002 |
| | 2022 | −0,017 | −0,012 | −0,016 |
| permanencia | 2019 | −0,047 | −0,033 | −0,033 |
| | 2020 | −0,020 | −0,024 | −0,020 |
| | 2021 | −0,014 | −0,014 | −0,014 |
| | 2022 | −0,022 | −0,017 | −0,013 |

En |sesgo|, U2 queda más cerca de la tasa observada que U1 en 2019 en los tres objetivos y más lejos en 2020 en los
tres. La expectativa de una ganancia "más visible en la calibración de 2019–2020" no se sostiene: el efecto cambia
de signo entre esos dos años. En 2021–2022, U2 está igual o más cerca en los 6 casos (permanencia 2021, empate).

Contrastes de |sesgo| (`sesgo_nivel_absoluto`, Δ = |sesgo| de A − |sesgo| de B, IC del mismo bootstrap; negativo =
A más cerca de la tasa) [confirmado, `curva_contrastes_resumen.csv`]. La calibración no entra en la regla ni en las
expectativas: es una lectura descriptiva.

| Objetivo (h=1) | U2 − U1 | U3 − U1 | U2 − U3 |
|---|---|---|---|
| trayectoria | −0,0019; 2 / 1 (empeora 2020) | +0,0018; 1 / 3 | −0,0022; 3 / 0 |
| entrada | −0,0050; 3 / 1 (empeora 2020) | −0,0024; 1 / 0 | −0,0006; 0 / 0 |
| permanencia | −0,0025; 2 / 1 (empeora 2020) | −0,0045; 2 / 0 | +0,0019; 0 / 1 |

(mediana de Δ; folds que mejoran / empeoran más allá del IC y la banda). En trayectoria no hay banda: las marcas usan
solo el IC, así que cuentan más folds. Aplicada a título descriptivo, la regla daría "mejora" en entrada U2 − U1 y en
trayectoria U2 − U3, y "empeora" en trayectoria U3 − U1.

En h=4 (2021), trayectoria: U2 − U1 −0,0070, U3 − U1 −0,0062 y U2 − U3 −0,0008, los tres "mejora" solo con IC.
Entrada y permanencia: los tres "dentro".

## 3. Curva de aprendizaje [confirmado, `curva_curva.csv`, `curva_contrastes_resumen.csv`]

Paso 50% → 100% del train de U2: folds dentro de la banda y mediana de Δ.

| (objetivo, h) | Folds dentro de la banda | Mediana Δ 50→100 | Mediana Δ 10→25 | Meseta (≥ ⌈n/2⌉) |
|---|---|---|---|---|
| trayectoria 1 | 6 de 17 | −0,00158 | −0,00314 | no |
| entrada 1 | 11 de 17 | −0,00089 | −0,00326 | sí |
| permanencia 1 | 8 de 17 | −0,00293 | −0,00851 | no |
| trayectoria 4 | 11 de 13 | −0,00072 | −0,00316 | sí |
| entrada 4 | 11 de 13 | −0,00135 | −0,00386 | sí |
| permanencia 4 | 12 de 13 | −0,00097 | −0,00783 | sí |

- En los seis (objetivo, h) la curva es creciente y cóncava en la mediana: el paso 10% → 25% gana más que el
  50% → 100%.
- Permanencia es la más empinada al principio (Δ 10→25 de −0,008, contra −0,003 a −0,004 en los otros dos).
- En trayectoria y permanencia h=1 el paso 50% → 100% sigue mejorando más allá de la banda en los folds tempranos
  (2006–2013, train chico e histórico) y queda dentro de la banda en la mayoría de los recientes (2014–2021). La
  meseta aparece cuando el train es grande [inferido: patrón por fold en `curva_contrastes_fold.csv`].

Curva de U1 (h=1, 4 folds), con la misma regla que los contrastes de universo:
- 10% → 25%: mejora en los tres objetivos;
- 25% → 50%: mejora en trayectoria, no distinguible en entrada y permanencia;
- 50% → 100%: no distinguible en los tres (dentro de la banda en 2, 3 y 2 de 4 folds).

En `figuras/13b_curva_aprendizaje.png` las líneas gruesas son medianas de niveles entre folds, no medianas de los
pasos. En trayectoria h=4 la mediana de niveles sube al 100%, mientras que la mediana del paso pareado 50→100 es
−0,0007. La lectura va por los pasos pareados.

## 4. Expectativas preregistradas [confirmado, `curva_expectativas.csv`]

| Lectura | Expectativa | Resultado | Estado |
|---|---|---|---|
| U2 − U1 | U2 mejora o empata | no distinguible en los tres; mediana a favor de U2 en los tres | **confirmada** (3/3); la parte de la calibración de 2019–2020 no se sostiene (§2) |
| U3 − U1 | con igual N, la variedad de épocas no ayuda | no distinguible en los tres | **confirmada** (3/3) |
| U2 − U3 | el volumen aporta | mejora en permanencia; no distinguible en trayectoria y entrada | **confirmada en 1/3**, refutada en trayectoria y entrada |
| Curva U2 | cóncava, con meseta entre 50 y 100% | cóncava en los seis; meseta en entrada h=1 y en los tres h=4 | **confirmada en 4/6**; refutada en trayectoria y permanencia h=1 |

### Lectura de conjunto [inferido]

- Sumar 2003–2015 no empeora a ningún objetivo y tiende a ayudar, con ganancias del orden de la banda de semillas.
  En ningún objetivo pasa la regla.
- La ganancia de U2 sobre U1 parece venir del volumen más que de la variedad: U3, con el N de U1 y la variedad de U2,
  no mejora a U1 en ningún objetivo y su mediana va en contra en trayectoria y permanencia.
- Permanencia es donde el volumen más pesa: es la población más chica (U1 de 11.000 a 27.000 pares), la curva más
  empinada y el único U2 − U3 que pasa la regla.
- Esto concuerda con el GB con decaimiento temporal del bloque A': los pesos que favorecen lo reciente dan
  diferencias leves, sin mejora clara.
- Concuerda también con el SHAP del bloque E: la estabilidad entre folds cae con la distancia en años (falla el
  Jaccard del top-10, ρ se mantiene). Que las épocas viejas aporten poco por fila sería coherente con esa deriva en
  qué variables pesan.
- Las dos son concordancias, no pruebas: ni el A' ni el E aíslan la variedad de épocas.

## 5. Sensibilidad de hiperparámetros [confirmado, `curva_sensibilidad*.csv`]

La grilla (`GRILLA_GB`, 8 combinaciones, una semilla) se reeligió en la validación interna de U1 y de la fracción
del 10% de U2 en h=1 2019 y 2022, y se reajustó con K = 5.

- **Elección:** distinta de la fija en U1 en los 6 casos y en 4 de las 18 extracciones del 10%. En U1 se eligió
  (15, 100, 0,6) en 5 de 6; en entrada 2022, (63, 100, 0,9).
- **Efecto directo:** la grilla reelegida contra la fija en U1 da |Δ| ≤ 0,0009 en la métrica principal. Está dentro
  del IC o de la banda en los 6 casos.
- **Fracción del 10%:** misma lectura, |Δ| ≤ 0,0018.
- **Marcas por fold:** cambian 6 de 66 (contraste × métrica × fold; el sesgo con signo no tiene marca). Sobre la
  métrica principal cambian dos, ambas de "mejora" a "dentro":
  - permanencia U2 − U1 en 2019;
  - permanencia F25 − F10 en 2022.
  Las otras cuatro: dos de AUC (entrada 2019) y dos de |sesgo| (trayectoria 2022, U2 − U1 de "dentro" a "mejora" y
  F25 − F10 de "empeora" a "mejora").
- **Lecturas:**
  - Con el cambio de 2019, permanencia U2 − U1 queda con 1 fold que mejora en lugar de 2. Sigue "no distinguible".
  - Ninguna lectura de la regla cambia [inferido: la regla se recalculó solo sobre los dos folds de la sensibilidad;
    los otros dos quedan como en el resultado principal].
- **Resultado principal:** queda con los hiperparámetros fijos, como estaba preregistrado.

## 6. GB final de U1 (para el 14) [confirmado, `curva_modelo_final_u1.csv`]

X_PRINCIPAL, K = 5, origen ≥ 2016, destino ≤ 2022T4, embargo de h, `imputacion_excluye`. Se usó el mismo
procedimiento que en el 13c (`modelo_final.entrenar_y_guardar_final`, parámetro `universo`), con validación interna
en el último año de origen y reajuste.

| (objetivo, h) | id | N train | Validación (año, N) | Iteraciones por semilla | Recarga máx \|Δ\| |
|---|---|---|---|---|---|
| trayectoria 1 | `a9bcd0c1c912` | 126.015 | 2022, 13.771 | 175–246 | 0 |
| entrada 1 | `c93727cbcfbd` | 93.871 | 2022, 10.000 | 147–320 | 0 |
| permanencia 1 | `472fcb49a6ad` | 32.144 | 2022, 3.771 | 183–249 | 0 |
| trayectoria 4 | `7405ebe64c9f` | 98.100 | 2021, 15.523 | 176–239 | 0 |
| entrada 4 | `6226ea481a99` | 73.602 | 2021, 11.091 | 98–128 | 0 |
| permanencia 4 | `27b5631970e8` | 24.498 | 2021, 4.432 | 111–171 | 0 |

- Guardados en `data/08_modelo_final/universo_2016/{objetivo}/h={h}/configuracion={id}/`, con `manifest.json`,
  `ajuste.json` (`hash_train`, versión de LightGBM, `universo`) y 5 boosters cada uno.
- Fracción histórica del train: 0 en los seis.
- `cargar_modelo_final` los recarga y verifica id, hash y versión; los modelos del 13c, sin campo `universo`, siguen
  cargando (test en `tests/test_modelo_final.py`).

## 7. Tiempos [confirmado, `curva_tiempos.csv`]

| Etapa | Estimado (etapa `costo`) | Real |
|---|---|---|
| universo | ~0,26 h | 0,49 h |
| curva | ~2,3 h | 4,96 h |
| sensibilidad de hiperparámetros | ~0,15 h | 0,21 h |
| GB final U1 | ~0,12 h | 0,06 h |
| evaluación | — | 0,26 h |
| **total** | ≈ 2,85 h | 6,0 h (más 0,11 h de la etapa `costo`) |

- La estimación quedó corta por un factor de ~2 en universo y curva. La razón medida/lineal de la etapa `costo` (máx.
  1,11) no anticipó ese desvío.
- Hipótesis no verificadas: el costo fijo por ajuste en las fracciones chicas y la competencia por CPU con 5
  semillas [inferido, no medido].
- No se superó el tope de 8 h y no se cambió el diseño.
- Disco: `data/07_predicciones/` ocupa 3,0 GB; `universo_2016/`, 14 MB; quedan 38 GB libres.

## 8. Anomalías y hallazgos

1. **Marca del sesgo de nivel: corregida (2026-12-13)** [confirmado, `curva_aprendizaje.marcar_fold`]:
   - Problema: en la primera corrida, la marca de `diferencia_media_predicha` comparaba el signo. "Mejora" era un Δ
     de media predicha − observada negativo más allá del IC y la banda, no un |sesgo| más chico. Con un sesgo
     negativo (casi todos los de entrada y permanencia), una "mejora" podía ser alejarse de la tasa.
   - Cambio:
     - `metricas_variante` agrega `sesgo_nivel_absoluto` (= |media predicha − observada|, menor es mejor). Sus
       contrastes son Δ|sesgo| con IC del mismo bootstrap y se marcan con la regla de siempre.
     - `banda_k5` le asigna la banda del sesgo con signo, que la acota por arriba (||a| − |b|| ≤ |a − b|), así que es
       conservadora.
     - `marcar_fold` deja el sesgo con signo en `sin_direccion` (675 filas).
     - Test nuevo con dos sesgos negativos donde la variante A se aleja de la tasa con Δ con signo negativo: marca
       "empeora" en |sesgo| y `sin_direccion` en el signo.
     - Se volvió a correr solo la etapa `evaluacion`.
   - Qué cambió en los resultados:
     - Las marcas de calibración (tabla de |sesgo| en §2 y dos marcas de la sensibilidad en §5).
     - No cambió ninguna lectura de la regla ni ninguna expectativa: esas marcas no entraban en ellas.
     - Tampoco cambiaron las métricas ni los Δ de la métrica principal y el AUC.
2. **Sesgo de nivel de trayectoria sin banda**: la banda del bloque D no cubre esa métrica. El |sesgo| de
   trayectoria se marca solo con el IC (banda 0 en las tablas, no NaN), así que cuenta más folds que en entrada y
   permanencia.
3. **Ajustes de 1 iteración en entrada** [confirmado, `curva_ajustes.csv`]:
   - En la fracción del 10% de los primeros folds (h=1 2006–2007, h=4 2008–2009, 3 extracciones cada uno) la parada
     temprana se queda en 1 iteración (2 tras el reajuste).
   - Causa: `min_data_in_leaf` = 1000 de entrada con un train de parada temprana de 885 a 1.900 filas, que no
     permite ninguna división [inferido: la cota se lee de los N].
   - En 2006 h=1 la predicción es constante (AUC 0,5 exacto).
   - Además, U1 F10 de 2019 (extracción 1) se queda en 2,8 iteraciones de media.
   - No se descartan. Inflan el paso 10% → 25% de entrada en esos folds; las medianas de 17 y 13 folds casi no se
     mueven.
   - Es un límite de los hiperparámetros fijos con N muy chico, no un error.
4. **Empates en la grilla de la sensibilidad**: con `min_data_in_leaf` = 1000 y N chico, `num_leaves` 15 y 63
   producen el mismo árbol, y la pérdida empata (entrada 2019, F10 extracciones 0 y 1). Se toma la primera
   combinación del orden de la grilla [confirmado, `curva_sensibilidad_ajustes.csv`].
5. **Validación interna chica en la fracción del 10%**: 942–1.660 filas en entrada y trayectoria, 319–435 en
   permanencia. La elección de la grilla ahí es ruidosa: cada extracción elige algo distinto.
6. **Permanencia U3 − U1, AUC**: mediana −0,0052, con 2019 peor más allá de ambos. Es la señal más clara de que, con
   igual N, mezclar épocas no ayuda en permanencia. No pasa la regla.
7. **El efecto de U2 en la calibración cambia de signo entre 2019 y 2020** en los tres objetivos (§2): en |sesgo|,
   U2 mejora a U1 en 2019 y empeora en 2020, en los dos casos más allá del IC y la banda.

## 9. Límites

- Cuatro folds en h=1 y uno en h=4: la regla exige 3 de 4, así que un efecto real pero chico (del orden de la banda)
  queda "no distinguible".
- U2 son las predicciones del bloque D (sin reentrenar) y U1/U3 se entrenaron en esta corrida, con el mismo código y
  los mismos hiperparámetros. Las validaciones internas de U1 y U2 son las mismas filas en los folds comparables
  [confirmado, preregistro].
- U3 iguala el N, no la composición por era dentro del train de parada temprana. Su validación interna (último año de
  origen, 2016+) es regular igual que la de U1, pero sobre una submuestra.
- Los folds comparables son todos 2019–2022 (con pandemia en 2020). No dicen cómo se comportaría U1 en otros
  contextos.
- Con 3 extracciones, el p95 entre extracciones es una cota gruesa del ruido del submuestreo.

## 10. Archivos

- Notebook: `notebooks/13b_universo_curva_aprendizaje.ipynb` (etapas por env `BLOQUE_B_ETAPAS`).
- Módulos: `src/curva_aprendizaje.py` (nuevo), `src/modelo_final.py` (parámetro `universo`, aditivo).
- Tests: `tests/test_curva_aprendizaje.py` (15), `tests/test_modelo_final.py` (+3).
- Predicciones: `data/07_predicciones/{objetivo}/h={h}/configuracion={id}/` con `manifest.json` (`universo`,
  `submuestra`, `sensibilidad` en los parámetros); float32 + zstd; sin boosters de los folds.
- Modelo final U1: `data/08_modelo_final/universo_2016/`.
- Tablas (`data/meta/`):
  - `curva_folds_comparables`, `curva_costo_medido`, `curva_costo_estimado`;
  - `curva_ajustes`, `curva_submuestra`;
  - `curva_metricas_fold`, `curva_contrastes_fold`, `curva_contrastes_resumen`;
  - `curva_expectativas`, `curva_curva`;
  - `curva_sensibilidad_grilla`, `curva_sensibilidad_ajustes`, `curva_sensibilidad`;
  - `curva_modelo_final_u1`, `curva_tiempos`.
- Figuras: `figuras/13b_universo_folds.png`, `figuras/13b_curva_aprendizaje.png`,
  `figuras/13b_calibracion_nivel.png`.
