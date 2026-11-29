# Bloque A' reducido: seis configuraciones en walk-forward (informe, 2026-11-29)

Cierre del bloque A' con un conjunto cerrado de seis configuraciones por (objetivo, h). Las referencias son la
persistencia y el decil. Las técnicas son el lineal regularizado, el árbol de decisión, el random forest (RF) y el
gradient boosting (GB, LightGBM). Todas usan X_PRINCIPAL, `imputacion_excluye`, el universo 2003–2025 y los folds
walk-forward de la referencia: h=1 2006–2022 (17 folds) y h=4 2008–2014 + 2016–2021 (13 folds).

Alcance:
- todo lo de este informe es validación dentro de train;
- el holdout (2023T1–2025T4) no se abrió: 0 eventos `apertura_holdout` en `corridas.csv`;
- se usa una sola vez, en el notebook 14, según `docs/protocolo_holdout.md`;
- los resultados se leen como desempeño predictivo, no como efectos causales.

Fuentes:
- notebooks `09c_arbol_random_forest` (ajustes) y `13_comparacion_tecnicas` (evaluación, versión definitiva);
- tablas en `data/meta/arbol_rf_*.csv` y `data/meta/comparacion_tecnicas_*_definitiva.csv`;
- figura `figuras/13_comparacion_tecnicas_folds_definitiva.png`.

Las marcas [confirmado] o [inferido] siguen la regla del repo.

## 1. Resultado principal

Mediana entre todos los folds de la métrica principal (RMSE en trayectoria, log loss en entrada y permanencia), sin
ponderar. Δ es la mediana de la diferencia pareada fold a fold contra el GB (negativo = mejor que el GB). "Gana /
pierde" cuenta los folds donde el Δ queda a la vez fuera del IC95% (bootstrap por vivienda, 200 réplicas) y de la
banda de ruido de semillas [confirmado, `comparacion_tecnicas_tabla_resumen_definitiva.csv`].

| Objetivo | h | Persistencia | Decil | Lineal | Árbol | RF (K = 5) | GB (K = 5) |
|---|---|---|---|---|---|---|---|
| trayectoria | 1 | 0,4863 (Δ +0,082; 0/17) | 0,4608 (+0,053; 0/17) | 0,4283 (+0,0070; 0/17) | 0,4321 (+0,018; 0/17) | 0,4188 (+0,0033; 1/13) | **0,4166** |
| trayectoria | 4 | 0,5173 (+0,082; 0/13) | 0,4781 (+0,043; 0/13) | 0,4405 (+0,0035; 1/9) | 0,4506 (+0,015; 1/11) | 0,4375 (+0,0025; 4/7) | **0,4440** |
| entrada | 1 | NA | 0,2699 (+0,028; 0/17) | 0,2429 (+0,0041; 1/13) | 0,2532 (+0,016; 0/17) | 0,2420 (+0,0038; 0/11) | **0,2403** |
| entrada | 4 | NA | 0,2861 (+0,025; 0/13) | 0,2721 (+0,0020; 0/6) | 0,2700 (+0,012; 0/12) | 0,2604 (+0,0021; 1/8) | **0,2594** |
| permanencia | 1 | NA | 0,5502 (+0,063; 0/17) | 0,5039 (+0,0052; 0/9) | 0,5149 (+0,026; 0/17) | 0,5043 (+0,0072; 0/14) | **0,4979** |
| permanencia | 4 | NA | 0,6078 (+0,056; 0/13) | 0,5518 (+0,0045; 0/6) | 0,5677 (+0,027; 0/12) | 0,5490 (+0,0044; 0/6) | **0,5436** |

Cómo leer la tabla:
- Cada celda trae la mediana del nivel, el Δ contra el GB y el conteo de folds que gana o pierde, en ese orden. En la
  columna del GB solo va el nivel.
- La mediana del nivel mezcla folds distintos para cada configuración, porque el nivel cambia mucho entre años. Por
  eso en trayectoria h=4 el GB tiene una mediana de nivel peor que el RF y el lineal, pero queda primero por la
  diferencia pareada.
- El orden se lee por Δ.

Lectura de los contrastes [confirmado salvo donde se indica]:

- **El GB queda primero en los seis (objetivo, h) por la diferencia pareada.** Ninguna configuración le gana en la
  mayoría de los folds. La que más se le acerca es el RF en trayectoria h=4, que gana en 4 de 13 folds y pierde en 7
  (sección 4).
- **El segundo puesto se lo reparten el RF y el lineal, a distancias de 0,002–0,007.**
  - El RF queda segundo en trayectoria h=1 y h=4, entrada h=1 y permanencia h=4.
  - El lineal queda segundo en entrada h=4 y permanencia h=1.
  - En clasificación h=4, el lineal y el RF pierden contra el GB más allá de IC y banda en solo 6–8 de 13 folds. La
    brecha del h=4 es chica comparada con la variación entre años.
- **El árbol queda cuarto en los seis.** Mejora al decil en todos los folds salvo uno (entrada h=1: 16/17) y pierde
  contra el GB en 11–17 folds. Esto confirma la expectativa preregistrada ("apenas por encima del decil, peor que el
  GB en ≥ ⌈n/2⌉ folds"), con un margen sobre el decil mayor que "apenas": Δ contra el decil de −0,014 a −0,037.
- **El decil y la persistencia quedan últimos.**
  - Las cuatro técnicas mejoran al decil en 12–17 de 12–17 folds.
  - En trayectoria, la persistencia (variación 0) es peor que el decil en todos los folds.
  - En entrada y permanencia, la persistencia predice 0 o 1. Su log loss y su AUC quedan en NA (degenerados), así que
    no tiene puesto. Solo se reportan su sensibilidad al umbral (0) y su media predicha.
- **Expectativa preregistrada del RF ("algo debajo del GB, mejor que el lineal").**
  - La primera mitad se confirma en los seis: Δ > 0 en la mediana.
  - La segunda se cumple en trayectoria h=1 y h=4 y en entrada h=1. En entrada h=4 y permanencia h=4 la diferencia es
    de ≤ 0,0002, un empate de hecho, y en permanencia h=1 el lineal es mejor (+0,0052 contra +0,0072).
  - [inferido] Esta comparación usa las medianas de Δ contra el GB, no un contraste pareado RF − lineal, que no se
    calculó.

Métricas secundarias (mediana entre folds, `comparacion_tecnicas_secundarias_definitiva.csv`):
- **Discriminación.** El GB tiene la AUC-ROC más alta en los cuatro (objetivo, h) de clasificación (0,750–0,862). En
  AUC-PR relativa el lineal le gana en entrada h=4 (0,340 contra 0,338).
- **Sensibilidad al cambio, umbral = prevalencia del train del fold.**
  - El RF es el que más casos detecta (0,806–0,822) porque marca más hogares (fracción marcada 0,29–0,57).
  - El GB tiene la mayor precisión al umbral en los cuatro (0,296–0,468).
  - Con cupo top-q (q = prevalencia del train), el GB tiene la mayor sensibilidad en los cuatro. En precisión el
    lineal le gana en entrada h=4 (0,433 contra 0,421) y en permanencia h=4 (0,561 contra 0,558).
  - La sensibilidad y la AUC-PR no tienen banda de semillas medida para el GB; sus contrastes se marcan solo con el
    IC.

Lectura descriptiva de la descomposición del error (sección del 13, sin IC ni banda):
- La pérdida contra el GB es casi toda dispersión del residuo: incluye la discriminación y no es un problema de nivel.
- El Δ sesgo² mediano está entre −0,0002 y +0,0003 en todas las configuraciones.
- El sesgo domina en pocos folds: 0–4 de 13–17.
- El caso distinto es trayectoria h=4, en la sección 4.

![Δ contra GB por fold](../figuras/13_comparacion_tecnicas_folds_definitiva.png)

La franja gris de la figura es la banda del GB sola (K = 5). La marca de mejora o empeora usa la banda del
contraste, √(banda_a² + banda_b²): igual a la del GB contra las deterministas, más ancha contra el RF.

La figura no está versionada (`figuras/` está en `.gitignore`); se regenera con el 13.

## 2. Hiperparámetros elegidos y presupuesto de búsqueda

Todo se eligió en la validación interna (último año de origen del train, embargo de h) de los 6 últimos folds, por
pérdida media. Nunca se eligió en los tests. En h=4 esos 6 folds dan 5 validaciones distintas: 2016 y 2017 comparten
la de 2014 (anomalía 2).

| Objetivo | h | Árbol (`max_depth`, `min_samples_leaf`) | RF (`max_features`, `min_samples_leaf`) | GB (`num_leaves`, `min_data_in_leaf`, `feature_fraction`) |
|---|---|---|---|---|
| trayectoria | 1 | 12, 100 | 0,2, 5 | 63, 100, 0,9 |
| trayectoria | 4 | 10, 100 | 0,2, 5 | 15, 100, 0,6 |
| entrada | 1 | 10, 1000 | 0,2, 20 | 15, 1000, 0,6 |
| entrada | 4 | 10, 1000 | 0,2, 20 | 15, 1000, 0,6 |
| permanencia | 1 | 8, 1000 | 0,2, 20 | 15, 100, 0,9 |
| permanencia | 4 | 6, 100 | 0,4, 50 | 15, 100, 0,6 |

Árbol (`comparacion_tecnicas.HIPERPARAMETROS_ARBOL`; reemplaza a la elección del 09b, que había quedado en
`max_depth` 6, borde de {3, 4, 5, 6}):
- La grilla ampliada del 09c fue profundidad {6, 8, 10, 12} × hoja {100, 1000}.
- Trayectoria h=1 eligió el borde (12). Con la conformidad del usuario, ahí y solo ahí se probaron {14, 16, 20} ×
  {100, 1000}. 12/100 quedó como mínimo interior: MSE 0,18111, contra 0,18143 en 14/100 y 0,18363 en 20/100.
- Ningún (objetivo, h) queda en el borde.
- En permanencia, con hoja 1000 la pérdida es idéntica en profundidad 10 y 12 (h=1), y en 8, 10 y 12 (h=4). La hoja
  de 1000 detiene el crecimiento antes que la profundidad.

RF:
- Grilla del 09b: `max_features` {0,2, 0,4} × `min_samples_leaf` {5, 20, 50, 200}.
- 100 árboles por semilla, a lo sumo 100.000 filas por árbol. K = 5 = (3·K3 del 09b + semillas 4 y 5) / 5.
- En trayectoria la hoja elegida, 5, era el extremo inferior de la grilla. En el cierre previo al holdout se amplió
  la hoja a {1, 2} × `max_features` {0,2, 0,4}, con el mismo procedimiento (1 semilla, 6 últimos folds, pérdida
  media; `arbol_rf_grilla_rf_hoja_resumen.csv`). 0,2/5 sigue siendo el mínimo en h=1 (MSE 0,170787, contra
  0,171232 de la mejor nueva, 0,4/2) y en h=4 (0,193667, contra 0,194204 de 0,2/2). La hoja 1 queda peor que la 2 en
  las cuatro combinaciones: 5 es mínimo interior y la elección no cambia [confirmado].
- `n_estimators` no se buscó. En un RF, más árboles no suben el error esperado, solo bajan la varianza del promedio.
  El tamaño efectivo es 500 árboles, y la banda de K = 5 (p95 0,0004–0,0010) mide el ruido que queda.

Presupuesto de búsqueda frente al GB:

| Técnica | Combinaciones | Semillas en la selección | Folds de validación | Además |
|---|---|---|---|---|
| GB (bloque A) | 8 | 1 | 6 | early stopping elige las iteraciones |
| Árbol | 14 distintas (8 del 09b + 8 del 09c, 2 compartidas); 20 en trayectoria h=1 | 1 | 6 | — |
| RF | 8; 12 en trayectoria (hoja {1, 2} en el cierre) | 1 | 6 | — |

El árbol tuvo más búsqueda que el GB; el RF, la misma en clasificación y más en trayectoria. La selección del RF
usó una semilla (`mo.SEMILLA`), como la del GB; los folds, K = 3 en el 09b y K = 5 en el 09c. La comparación no favorece al GB por presupuesto [inferido].

Lineal:
- Penalización del bloque A: L1 (lasso en trayectoria h=1 y h=4; logística L1 en entrada h=1 y h=4 y en permanencia
  h=1) y L2 (logística, permanencia h=4).
- La fuerza se elige por fold en {0,1, …, 100.000}, con warm start.
- Conteo de folds en el borde inferior (0,1) por (objetivo, h): trayectoria 4/17 y 1/13, entrada 4/17 y 1/13,
  permanencia 3/17 y 7/13.
- Solo permanencia h=4 pasa la mayoría. Tratamiento en la sección 4.

## 3. Tiempos de cómputo

Tiempos de reloj tomados de `arbol_rf_tiempos.csv`, `corridas.csv` y los logs. Sin paradas ni folds fallidos: todos
los ajustes del 09c entraron al primer intento.

| Etapa | Tiempo | Detalle |
|---|---|---|
| Control K3 | 4 s | |
| RF, semillas 4 y 5 | 71 min | 156 ajustes |
| Banda RF K = 5 | 33 s | |
| Grilla ampliada del árbol | 16 min | |
| Ampliación de trayectoria h=1 | 6 min | |
| Folds del árbol | 5,5 min | 90 ajustes |
| Costo del RF sin tope | 77 s | una semilla en 2021, extrapolado a 0,52 h |
| RF sin tope | 25 min | 30 ajustes |
| Lineal en los folds restantes | 3,8 h | 54 ajustes; estimado 5–7 h |
| Curva de fuerzas en frío, permanencia h=4 | 3,5 min | |
| Notebook 13 | 10–11 min (provisorias), 17 min (definitiva) | |
| `pytest tests/` | ~2 min | |

Total ≈ 6,6 h de cómputo. Disco libre: 34 GB al empezar y 34 GB al cierre. Las predicciones nuevas son float32 y
zstd, y no se guardó ningún modelo.

## 4. Anomalías y hallazgos

1. **Control del RF K3 guardado contra las semillas 1–3** [confirmado, `arbol_rf_control_k3.csv`].
   - En trayectoria y en permanencia h=4 coinciden a ≤ 8e-8.
   - En entrada, entre 47 y 152 filas por fold difieren hasta 5,5e-4 (≈ 1%), y en permanencia h=1 2022 difiere 1 fila
     (2e-4).
   - Causa: el RF recorta las probabilidades a [0,001, 0,999] después de promediar; promediar sueltas ya recortadas
     no es lo mismo cerca del borde. Error medio 1,5e-6, despreciable.
   - El K = 5 se arma con `promedio_semillas`, que recorta igual que el RF.
2. **Folds h=4 2016 y 2017 con el mismo train** [confirmado].
   - Ningún par h=4 tiene destino entre 2015T3 y 2016T4: los orígenes 2015T3–2016T1 no se publicaron y los de
     2015T1–T2 cruzan el corte de `CODUSU`.
   - Los dos trains terminan en el destino 2015T2: 168.216 pares en trayectoria, 100% históricos, validación interna
     en 2014. Los 175 ajustes h=4 escritos lo confirman, con el mismo `n_final`.
   - En h=4 hay 13 folds pero 12 ajustes distintos, y los conteos cuentan dos veces ese modelo.
   - La validación interna también es la misma (año de origen 2014; pérdida de validación idéntica en cada
     combinación, p. ej. `arbol_rf_grilla_rf_hoja.csv`). La selección de la grilla en h=4 se hizo entonces sobre 5
     validaciones distintas, con 2014 pesando doble. Afecta a todas las técnicas por igual, GB del bloque A incluido;
     no se reajusta nada.
   - No es un error de `generar_folds` y no se cambió nada. Lo detecta `comparacion_tecnicas.folds_train_repetido`
     (`comparacion_tecnicas_folds_train.csv`). Está documentado en el 13, en el protocolo y en `decisiones.md`.
3. **El GB pierde contra el RF en trayectoria h=4 en 2017, 2018 y 2020** (Δ RMSE −0,011, −0,011, −0,008)
   [confirmado; diagnóstico en el 13 y en `diag_gb_h4.py` del scratchpad].
   - En 2017 y 2018 es sesgo de nivel: el GB predice una variación media de +0,056/+0,063, y la observada fue
     −0,07/−0,13 (destinos de caída). Δ sesgo² −0,0104/−0,0127, con la varianza del residuo y la correlación a favor
     del GB.
   - En 2020 es dispersión: la validación interna cae en 2018 y el early stopping cortó en ~53 iteraciones (≈ 89 en
     2019), contra ~400–500 en los folds normales.
   - [inferido] El RF achica las predicciones hacia el centro del train; en años de caída eso es una ventaja de
     calibración de nivel, no de ordenamiento.
   - En los 6 últimos folds el RF queda primero (mediana −0,0049). En los 13 queda segundo (+0,0025), porque antes
     de 2016 pierde por dispersión en todos los folds.
4. **Lineal en permanencia h=4: 7 de 13 folds en el borde inferior de la fuerza** [confirmado].
   - La pérdida con 0,1 y con 1,0 es exactamente igual en esos 7 folds. Con warm start (de mayor a menor fuerza) y
     n ≈ 54 mil, el término L2 de lbfgs a C ≥ 1 está debajo de la tolerancia, el ajuste en 0,1 no itera y el empate
     se resuelve hacia el primero de la lista [inferido sobre el mecanismo].
   - Con la conformidad del usuario se midió la curva en frío con {0,001, 0,01} más la grilla, en los 13 folds
     (`arbol_rf_lineal_curva_permanencia_h4.csv`). Ninguna fuerza nueva mejora más de 0,0002, contra el umbral de
     0,0005 fijado antes de medir, y la curva es plana entre 0,001 y 1: es el límite sin regularización.
   - Se declara el borde y no se reajusta.
   - Contando ajustes distintos (anomalía 2), quedan 6 de 12 folds en el borde.
5. **Avisos de convergencia del lasso** en 33 ajustes de trayectoria del 09c (h=1: 18, h=4: 15), por duality gap
   con `max_iter` 5000 [confirmado].
   - En el 09b, el mismo lineal en los 6 últimos folds tuvo 13 y 13, solo en trayectoria. Clasificación no tiene
     ninguno.
   - No se cambió `modelos.py`.
   - El lineal de trayectoria queda tercero y su brecha con el GB (+0,0035/+0,0070) es mayor que la que podría
     explicar una convergencia incompleta.
   - Verificación en el cierre previo al holdout (`comparacion_tecnicas.entrenar_lineal_con_max_iter`, sin tocar
     `modelos.py`; `arbol_rf_lasso_max_iter.csv`) [confirmado]. Se reajustaron tres folds con avisos, h=4 2011 y h=1
     2012 y 2022, con `max_iter` 20.000:
     - la fuerza elegida no cambia en ninguno;
     - el ΔRMSE contra lo guardado es de 3,3e-6, 2,6e-6 y −4,0e-7, entre 240 y 1.300 veces por debajo de la banda
       del GB de K = 5 de cada fold (0,0021, 0,0006 y 0,0005);
     - los avisos siguen (2–3 por ajuste): el duality gap queda apenas sobre la tolerancia, sin efecto en la
       predicción (|Δ| máximo por fila 0,025);
     - el control con 5000 en h=4 2011 reproduce lo guardado (ΔRMSE −1,4e-11).
   - No se reajusta ningún fold.
6. **RF sin tope de filas (trayectoria h=4, 6 últimos folds, K = 5)** [confirmado,
   `comparacion_tecnicas_rf_sin_tope_fold.csv`].
   - Empata con el RF con tope en 5 de 6 folds (|Δ| ≤ 0,0006).
   - En 2018 empeora +0,0007, apenas fuera de la banda.
   - Contra el GB da lo mismo que con tope. El tope de 100.000 filas no cuesta nada y se mantiene declarado.
   - La banda del sin tope se tomó de la del RF con tope (supuesto declarado).
7. **Registro de técnicas** [confirmado]. `comparacion_tecnicas` registraba el RF sin tope al importarse, y eso hacía
   fallar en la suite completa `test_tecnicas::test_todas_las_tecnicas_nuevas_pasan_por_el_registro_con_candado`,
   que exige el registro exacto del 09b. Se corrigió con registro explícito (`registrar_rf_sin_tope`) y sin tocar el
   test versionado.
8. **Hiperparámetros del árbol en dos lugares.** `tecnicas.HIPERPARAMETROS_TECNICA` conserva la elección del 09b
   (versionado, no se modificó). La elección vigente está en `comparacion_tecnicas.HIPERPARAMETROS_ARBOL`. El 13
   verifica que coincide con el resumen de la grilla del 09c, y el 14 tiene que leer de ahí.

## 5. Anexo: técnicas del 09b fuera del cuerpo

Puesto pareado por (objetivo, h): mediana de Δ contra el GB en los 6 últimos folds, entre 10–11 técnicas, con GB = 0
(`comparacion_tecnicas_anexo_ranking.csv`).
- El árbol y el RF del anexo son los del cuerpo: el árbol de la grilla ampliada y el RF K = 5.
- Se ordena por Δ pareado y no por la mediana del nivel, por la misma razón que en la sección 1.
- Diferencias de 0,001 o menos son empates dentro de la banda.
- Las técnicas del 09b salen de su propio resumen (su conjunto limpio y su bootstrap); las del cuerpo, del 13 (índice
  común a las seis). Los puestos entre técnicas de fuentes distintas pueden diferir levemente.

Puestos, en el orden trayectoria h1 / h4, entrada h1 / h4, permanencia h1 / h4:

- **XGBoost** (boosting por histograma, K = 3): 3 / 4, 1 / 1, 2 / 4; Δ entre −0,0013 y +0,0011. No se distingue del
  GB (expectativa "igual dentro de la banda" confirmada en el 09b).
- **GB con decaimiento temporal** (pesos 0,5^(años/vida media), K = 5): 1 / 2, 2 / 3, 1 / 1; Δ entre −0,0035 y +0,0001.
  - El mejor del anexo por Δ, con mejora más allá de IC y banda en 1–3 de 6 folds y empeora en 0–2.
  - Salvedad: la vida media se eligió por la regla literal. En entrada y permanencia h=4 la validación eligió ∞ (= la
    referencia) y se corrió 4 como lectura descriptiva.
  - Que el promedio mejore no confirma la expectativa preregistrada (calibración en crisis), que se evalúa aparte en
    el 09b.
- **GB cuantílico** (P10/P50/P90, solo trayectoria): 6 / 7; su P50 tiene RMSE +0,0047–0,0049. Aporta la alerta por
  P10, no el promedio. Salvedad: el P90 de trayectoria h=4 quedó en el tope de iteraciones.
- **Perceptrón** (MLP adam, K = 3): 5 / 3, 6 / 5, 4 / 3; Δ entre −0,0007 y +0,0041. Salvedad: su banda de ruido es 5–30
  veces la del RF y XGBoost (p95 0,005–0,026), así que la expectativa "no supera al GB" se confirma con poca potencia.
- **EBM** (GAM con interacciones, interpret-core): 8 / 9, 5 / 6, 5 / 7; Δ entre +0,0036 y +0,0125.
  - Queda entre el lineal y el GB, más cerca del lineal en trayectoria.
  - Salvedad de costo: 9,95 h, por encima del tope de 8 h por técnica. Por eso tuvo una grilla reducida
    (`interactions` {0, 10}, `max_leaves` fijo en 2) y solo 2 folds de selección.
- **kNN** (k = 100, por distancia): 10 / 10, 10 / 10, 9 / 8; Δ entre +0,0135 y +0,0367, el último o casi.
  - Salvedad: usa una submuestra de 100.000 pares del train.
  - Con el train completo mejora 0,0025–0,0054 en trayectoria y entrada (sensibilidad del 09b), pero sigue lejos del
    lineal.

**No se entrenó ningún SVM (ni kernel ni lineal) ni Naive Bayes** [confirmado]:
- el registro de técnicas (`tecnicas.TECNICAS_NUEVAS` + lineal) no los incluye;
- `corridas.csv` y `data/07_predicciones/` tampoco tienen configuraciones de esas técnicas.

## 6. Archivos

Nuevos:
- `src/comparacion_tecnicas.py`:
  - combinación de semillas y control del K3;
  - grillas y elección del árbol;
  - RF sin tope;
  - sensibilidad al cambio (umbral y cupo);
  - persistencia;
  - evaluación con bootstrap único y marca de contrastes;
  - puesto pareado;
  - descomposición del error;
  - folds con train repetido;
  - curva de fuerzas en frío.
- `tests/test_comparacion_tecnicas.py`: 20 tests.
- `notebooks/09c_arbol_random_forest.ipynb`: ajustes por etapas (`ARBOL_RF_ETAPAS`), guardas de disco y candado.
- `notebooks/13_comparacion_tecnicas.ipynb`: evaluación de las seis configuraciones, versión provisoria o
  definitiva.
- `docs/protocolo_holdout.md`: protocolo del notebook 14.
- `docs/informe_bloque_a2_reducido.md`: este informe.

Salidas no versionadas (`data/meta/*.csv`, `figuras/`, `data/07_predicciones/**/*.parquet`):
- `arbol_rf_*.csv`;
- `comparacion_tecnicas_*.csv`;
- la figura del 13;
- las predicciones nuevas del árbol, el RF (semillas 4–5 y sin tope) y el lineal;
- `corridas.csv` (versionado) recibió una fila por corrida del 09c y del 13.

Modificado fuera del repo versionado: `.claude/decisiones.md`, que recibió una sección nueva al final ("Bloque A'
reducido — cierre").
