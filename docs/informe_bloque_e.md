# Bloque E: SHAP, estabilidad y perfiles de entrada contra permanencia (informe, 2026-12-12)

Lectura de los GB de X_PRINCIPAL (K = 5, `SEMILLAS_X_PRINCIPAL`) con TreeSHAP de LightGBM (`pred_contrib=True`).
Cierra tres cosas que quedaron abiertas:
- la dirección y magnitud por variable del objetivo 3 (complementa la ablación del bloque D);
- el criterio de importancia del objetivo 4, que el notebook 11 dejó para este bloque;
- los perfiles de riesgo del objetivo 5 (entrar a la pobreza contra no salir).

El bloque también entrena y guarda el GB final que va a cargar el notebook 14.

Alcance:
- todo es validación dentro de train (destino ≤ 2022T4);
- el holdout no se abrió: 0 eventos `apertura_holdout` en `corridas.csv`, al empezar y al terminar cada etapa;
- todo es contribución predictiva, no efecto causal: SHAP reparte la predicción del modelo, no mide qué pasaría si
  una variable cambiara;
- entre predictores correlacionados (posición, composición, laboral, ingresos) el reparto es arbitrario: un bloque
  puede "llevarse" lo que otro también predice.

Escalas:
- trayectoria: variación simétrica de la razón a la línea;
- entrada y permanencia: log-odds de `pobre_th`. En permanencia, un SHAP positivo significa más chance de seguir
  pobre.

Fuentes:
- notebook `13c_shap_perfiles`, módulos `src/interpretacion.py` y `src/modelo_final.py`;
- tablas `data/meta/shap_*.csv` y figuras `figuras/13c_*.png`;
- preregistro en `.claude/decisiones.md` ("Bloque E — SHAP y perfiles"), escrito antes de cualquier corrida.

Las marcas [confirmado] o [inferido] siguen la regla del repo.

## 1. Modelo final y reproducibilidad

### Modelo final (lo carga el 14)

GB de X_PRINCIPAL con K = 5, entrenado una vez por (objetivo, h) sobre todo el train: `imputacion_excluye`, sin
ponderar, con la validación interna y el reajuste del walk-forward. Se guarda en
`data/08_modelo_final/{objetivo}/h={h}/configuracion={id}/`, con el mismo id que el bloque D
[confirmado, `shap_modelo_final.csv`].

| Objetivo | h | Configuración | n train | Año de validación | Iteraciones por semilla | % histórica |
|---|---|---|---|---|---|---|
| trayectoria | 1 | `f5c8447e961c` | 338.427 | 2022 | 294, 434, 244, 267, 415 | 62,8 |
| entrada | 1 | `613b3a432e72` | 240.659 | 2022 | 368, 511, 377, 794, 670 | 61,0 |
| permanencia | 1 | `68366b80dc4b` | 97.768 | 2022 | 589, 333, 470, 548, 456 | 67,1 |
| trayectoria | 4 | `6f67a05595d8` | 266.316 | 2021 | 188, 231, 183, 318, 204 | 63,2 |
| entrada | 4 | `67be55e15b3f` | 187.440 | 2021 | 128, 116, 128, 113, 124 | 60,7 |
| permanencia | 4 | `f5d1d290ff37` | 78.876 | 2021 | 183, 189, 171, 164, 180 | 68,9 |

- Recarga de los 5 boosters desde disco: Δ máximo de predicción 0 en los seis [confirmado].
- `ajuste.json` guarda el `hash_train` (SHA-256 de las claves de par ordenadas), la versión de LightGBM (4.7.0), los
  hilos y el commit.
- `modelo_final.cargar_modelo_final` frena si cambia el id, el hash o la versión.

### Referencias del objetivo 4 reentrenadas

El bloque A no guardó modelos. `excluye` y `conserva` (X_BASE, una semilla) se reentrenaron con la configuración de
su `manifest.json` en los 90 folds × 2 criterios.

- Las 180 reproducen la predicción guardada (float64) con max |Δ| = 0, contra una tolerancia de 1e-9
  [confirmado, `shap_referencia_verificacion.csv`].
- Están en `data/08_modelo_final/referencia_bloque_c/`.
- Los otros cuatro niveles (bloque C) ya tenían `modelo.txt` por fold.

### Aditividad

En cada semilla y cada fila, Σ contribuciones + sesgo = predicción cruda, con tolerancia 1e-6. Pasó en todas las
explicaciones: un solo fallo habría frenado la corrida [confirmado].

### Desvío del SHAP promediado en clasificación

El SHAP promedio de las 5 semillas explica la media de sus log-odds, no el logit de la probabilidad media (que es lo
que se evalúa). La diferencia entre las dos [confirmado, `shap_desvio_logodds.csv`]:

| (objetivo, h) | Mediana | Máximo |
|---|---|---|
| entrada h=1 | 0,0037 | 0,133 |
| entrada h=4 | 0,0033 | 0,124 |
| permanencia h=1 | 0,0018 | 0,152 |
| permanencia h=4 | 0,0012 | 0,064 |

Es despreciable frente a los SHAP que se discuten (0,1–0,8). Los máximos son filas aisladas donde las semillas
discrepan mucho.

## 2. Importancia por bloque (objetivo 3)

Modelo final sobre su train. Medida principal: media de |Σ SHAP del bloque|
[confirmado, `shap_importancia_bloque.csv`, figura `13c_importancia_bloques.png`].

| Bloque | tray. h1 | tray. h4 | entr. h1 | entr. h4 | perm. h1 | perm. h4 |
|---|---|---|---|---|---|---|
| posición | **0,202** | **0,212** | **0,760** | **0,800** | **0,543** | 0,446 |
| composición | 0,046 | 0,052 | 0,267 | 0,230 | 0,469 | **0,482** |
| laboral | 0,052 | 0,032 | 0,306 | 0,155 | 0,221 | 0,147 |
| ampliada | 0,059 | 0,053 | 0,350 | 0,293 | — | — |
| previa | 0,031 | 0,028 | 0,228 | 0,160 | 0,156 | 0,148 |
| contexto | 0,061 | 0,027 | 0,219 | 0,070 | 0,258 | 0,148 |
| ingresos | 0,036 | 0,029 | 0,089 | 0,074 | 0,190 | 0,150 |
| educación | 0,032 | 0,032 | 0,150 | 0,103 | 0,134 | 0,139 |
| geografía | — | — | — | — | 0,176 | — |
| vivienda | 0,010 | 0,009 | 0,046 | 0,021 | 0,094 | 0,099 |
| era | 0,009 | 0,026 | 0,029 | 0,057 | 0,015 | 0,062 |

"—" significa que el bloque no está en el X_PRINCIPAL de ese (objetivo, h).

Lectura:
- **La posición domina en cinco de los seis** [confirmado]: `ratio_linea_pobreza_t` y su log son las dos primeras
  variables en entrada y trayectoria. En permanencia h=4, la composición queda primera: `n_menores_18_t` (0,327)
  supera a `log_ratio_linea_pobreza_t` (0,305).
- **Coincide con la ablación del bloque D en lo cualitativo** [inferido]:
  - la vivienda pesa poco y casi todo lo que predice lo cubren otros bloques;
  - lo ampliado pesa en entrada y trayectoria (X_AMPLIADA adoptada) más que el bloque laboral de X_BASE en
    entrada h=4. Las variables que más pesan son `n_sin_cobertura_t`, `cno_caracter_jefe_t` y `cobertura_jefe_t`;
  - `aglomerado_t`, en permanencia h=1, es la tercera variable (0,176).
- **El bloque era pesa poco** (≤ 0,06), aunque en h=4 duplica o triplica su peso de h=1.
- **Las dos eras dan el mismo orden de bloques** en los seis (objetivo, h) (tabla por era en la misma CSV).
  Diferencias de nivel:
  - en permanencia, la posición y la composición pesan más en la histórica (0,565 contra 0,498 en h=1);
  - el contexto pesa más en la histórica en permanencia h=1 (0,284 contra 0,206) y menos en entrada h=4 (0,053
    contra 0,096).

Complemento: la suma de las medias de |SHAP| por variable infla los bloques con muchas variables que se compensan.
Se reporta en la misma tabla (`suma_abs_medias`) y no cambia el primer puesto.

## 3. Dirección por banda de posición

SHAP medio por tramo de valor × banda de `ratio_linea_pobreza_t`, en los bloques laboral, vivienda, posición y
composición, del modelo final sobre su train [confirmado, `shap_dependencia.csv`, `shap_cambio_signo.csv`, figuras
`13c_dependencia_{bloque}.png`].

### N por banda

Trayectoria (todos los pares, h=1):
- < 0,5: 32.242;
- 0,5–1: 65.526;
- 1–1,5: 61.297;
- 1,5–2: 49.947;
- ≥ 2: 129.415.

h=4 tiene el mismo orden, con alrededor de 0,8 veces esas filas.

Entrada (población no pobre en `t`) solo tiene las tres bandas ≥ 1; permanencia (pobre en `t`) solo las dos < 1.
`shap_bandas_n.csv` marca como "N chico" las bandas vacías: son **vacías por construcción**, no muestras chicas.
Ninguna banda poblada tiene menos de 1.000 filas.

### Dirección: estable y con el signo esperado

| Variable | Trayectoria (variación de la razón) | Entrada (log-odds) | Permanencia (log-odds) |
|---|---|---|---|
| `situacion_laboral_t`: algún asalariado formal | +0,025 a +0,040 | −0,10 a −0,17 | −0,18 a −0,27 |
| `situacion_laboral_t`: independiente sin formal / solo informales | −0,03 a −0,05 | +0,23 a +0,41 | +0,07 a +0,14 |
| `vivienda_precaria_v1_t` = 1 | −0,017 a −0,031 | +0,08 a +0,18 | +0,10 a +0,24 |
| `n_menores_18_t` ≥ 3 (permanencia) / ≥ 2 (trayectoria) | −0,023 a −0,054 | (≥ 1) +0,05 a +0,13 | +0,44 a +0,61 |
| `share_precario_A_t` en el quintil alto | −0,003 a −0,017 | +0,04 a +0,10 | +0,04 a +0,09 |

Rangos sobre las bandas pobladas y los dos h. Ser asalariado formal acerca o aleja la razón de la línea en el sentido
esperado en los tres objetivos [confirmado]. Matices [inferido]:
- **Entrada:** el efecto de la situación laboral crece con la distancia a la línea (+0,32 en 1–1,5 a +0,41 en ≥ 2
  para independientes en h=1). En la banda alta, casi solo la inserción laboral distingue a quien cae.
- **Trayectoria:** el efecto de los menores se achica con la distancia (−0,043 en < 0,5 contra −0,023 en ≥ 2,
  h=1).
- **Permanencia, h=4:** "sin ocupados" pesa más (+0,105) que en h=1 (+0,082), en la banda < 0,5.
- **Vivienda:** su efecto propio (|Σ SHAP| medio) es chico porque muy pocos hogares tienen déficit. En los que lo
  tienen, el SHAP es grande (+0,24 en permanencia h=4).

### Cambios de signo entre bandas

Celdas con n ≥ 100 donde el SHAP medio del tramo cambia de signo entre bandas:

| (objetivo, h) | Composición | Laboral | Posición | Vivienda |
|---|---|---|---|---|
| trayectoria h=1 | 10/28 | 1/28 | 1/31 | 0/24 |
| trayectoria h=4 | 4/28 | 1/28 | 3/31 | 0/24 |
| entrada h=1 | 1/26 | 3/27 | 2/27 | 0/24 |
| entrada h=4 | 0/26 | 3/27 | 3/27 | 0/24 |
| permanencia h=1 | 4/30 | 1/30 | 1/28 | 0/24 |
| permanencia h=4 | 1/30 | 1/30 | 1/28 | 0/24 |

Casi todos son tramos intermedios cuyo SHAP medio cruza el cero con valores ≤ 0,01 en valor absoluto, es decir, sin
dirección [confirmado]. Los que tienen magnitud:
- `unidades_adulto_equivalente_t` en el quintil bajo (trayectoria h=1): de −0,007 a +0,032. Un hogar chico en la
  banda < 0,5 tiende a mejorar (regresión a la media de hogares de un perceptor) y en la banda ≥ 2 a empeorar
  [inferido].
- `ratio_linea_indigencia_t` en el quintil bajo (trayectoria h=1 y h=4, +0,17 a +0,18 en la banda < 0,5): es la
  misma posición medida contra otra canasta. Un reparto arbitrario entre predictores correlacionados, no un hallazgo.
- Los tramos centrales de `ratio_linea_pobreza_t` y su log en entrada (−0,10 a +0,12): el tramo cruza la frontera
  de la banda, así que el signo cambia por construcción.

### Anomalía de los tramos [confirmado, `shap_tramos.csv`]

La regla preregistrada (más de 5 valores distintos → quintiles del train, unificando bordes repetidos) colapsa a un
solo tramo en los conteos muy concentrados en 0:
- `n_desocupados_t` (bordes [0], los seis (objetivo, h));
- `n_mayores_65_t` en permanencia h=1.

Para esas variables no hay dirección legible por tramo. Se reportan igual y no se reemplazó la regla: hacerlo
después de ver los datos sería un cambio no preregistrado. Las demás unificaciones (de 1 a 3 bordes, en conteos y
en `share_precario_A_t`) dejan 2 a 4 tramos y quedan registradas.

## 4. Estabilidad (descriptiva, no preregistrada)

Umbrales del objetivo 4: Spearman ρ ≥ 0,8 sobre el |SHAP| medio por variable y Jaccard del top-10 ≥ 0,6.
Modelos de X_PRINCIPAL, K = 5, sobre el test limpio de cada fold
[confirmado, `shap_estabilidad_folds.csv`, `shap_estabilidad_folds_distancia.csv`, `shap_estabilidad_semillas.csv`,
figura `13c_estabilidad_folds.png`].

### Entre folds (todos los pares)

| (objetivo, h) | Pares | Cumplen | ρ mediana | Jaccard mediana |
|---|---|---|---|---|
| trayectoria h=1 | 136 | 102 | 0,952 | 0,667 |
| trayectoria h=4 | 78 | 45 | 0,925 | 0,667 |
| entrada h=1 | 136 | 129 | 0,918 | 0,818 |
| entrada h=4 | 78 | 68 | 0,917 | 0,667 |
| permanencia h=1 | 136 | 113 | 0,930 | 0,667 |
| permanencia h=4 | 78 | 52 | 0,922 | 0,667 |

- **La estabilidad cae con la distancia en años**, en todos [confirmado].
  - A un año: cumplen 10 de 11 a 16 de 16 pares.
  - Desde ~8–10 años, la mayoría no cumple. En trayectoria h=4: 0 de 9 a partir de 10 años; en trayectoria h=1, el
    par 2006–2022 tiene Jaccard 0,43.
- **Lo que falla es el top-10, no el orden general.** ρ queda ≥ 0,8 casi siempre (la mediana a 16 años es 0,79–0,87).
  Las variables del fondo de la lista cambian de lugar entre épocas; las de arriba (posición y situación laboral)
  no.
- [inferido] Es coherente con una relación que deriva con el tiempo (dos eras, crisis 2009/2018–2020): un argumento
  más para la ventana expansiva y para leer el holdout con cautela.
- **El par h=4 2016–2017 es el mismo modelo** (mismo train, ver la anomalía de los folds en `decisiones.md`). Da
  ρ 0,988–0,996 y Jaccard 0,82–1,0: es solo la variación por filas de test distintas, una cota inferior de lo que
  mide la estabilidad entre folds. Está marcado en la CSV (`mismo_modelo_2016_2017`).

### Entre semillas (10 pares por fold)

| (objetivo, h) | Pares | Cumplen | ρ mediana | ρ p05 | Jaccard mediana |
|---|---|---|---|---|---|
| trayectoria h=1 | 170 | 170 | 0,993 | 0,980 | 1,000 |
| trayectoria h=4 | 130 | 127 | 0,984 | 0,938 | 0,818 |
| entrada h=1 | 170 | 170 | 0,984 | 0,971 | 1,000 |
| entrada h=4 | 130 | 130 | 0,983 | 0,965 | 0,818 |
| permanencia h=1 | 170 | 170 | 0,980 | 0,958 | 0,818 |
| permanencia h=4 | 130 | 125 | 0,973 | 0,920 | 0,818 |

Dos semillas del mismo fold coinciden casi siempre: 892 de 900 pares. Los 8 que fallan son de h=4 (train más chico)
y fallan por el Jaccard. Una sola semilla ya ordena bien las variables importantes; K = 5 agrega poco a la
interpretación [inferido].

## 5. Objetivo 4: niveles de no respuesta contra `imputacion_excluye` (criterio preregistrado)

Cada nivel contra la referencia `excluye`, por fold, con X_BASE y una semilla, sobre las mismas filas (test limpio
del fold). Coinciden si ρ ≥ 0,8 y Jaccard del top-10 ≥ 0,6. Los umbrales no se cambiaron
[confirmado, `shap_no_respuesta.csv`, `shap_no_respuesta_resumen.csv`].

| Nivel | trayectoria h1 / h4 | entrada h1 / h4 | permanencia h1 / h4 | Total |
|---|---|---|---|---|
| `imputacion_conserva` | 17/17 · 12/13 | 16/17 · 12/13 | 14/17 · 13/13 | 84/90 |
| `imputacion_excluye_fraccion_max_0.5` | 17/17 · 13/13 | 17/17 · 13/13 | 17/17 · 13/13 | 90/90 |
| `imputacion_excluye_reponderado` | 17/17 · 13/13 | 17/17 · 13/13 | 17/17 · 13/13 | 90/90 |
| `imputacion_excluye_reponderado_propension` | 17/17 · 13/13 | 17/17 · 13/13 | 16/17 · 13/13 | 89/90 |
| **Preregistrados** | | | | **353/360** |
| `imputacion_excluye_sin_baja_respuesta` (descriptivo) | 17/17 · 13/13 | 17/17 · 13/13 | 15/17 · 13/13 | 88/90 |

**El criterio de importancia se cumple en 353 de 360 pares preregistrados (98%)** [confirmado]. La forma de tratar
la no respuesta casi no cambia qué variables usa el GB. Los niveles que solo reponderan o recortan la fracción
imputada coinciden siempre. Las ρ medianas van de 0,978 a 0,994 contra ρ 0,973–0,993 entre semillas, así que están
dentro del ruido del ajuste.

Los 7 fallos (más 2 del nivel descriptivo):
- todos tienen **Jaccard 0,538** (7 de 10 variables compartidas en el top-10) con ρ alta (0,866–0,979);
- 6 de los 7 son de `conserva`: entrada h=1 2006, entrada h=4 2012, permanencia h=1 2013, 2016 y 2017, y
  trayectoria h=4 2019. El restante es `reponderado_propension` en permanencia h=1 2013;
- `conserva` es el único nivel que cambia la población de entrenamiento con pares imputados por INDEC, así que es
  esperable que mueva el fondo del top-10, sobre todo en permanencia, la población más chica [inferido].

**Advertencia sobre el término de ruido** [inferido]. La estabilidad entre semillas de las tablas sale de
X_PRINCIPAL con K = 5, pero la comparación de niveles es X_BASE con una sola semilla. Sirve como referencia
aproximada, no como banda exacta del contraste. Un ruido de X_BASE con K = 1 sería algo más ancho (menos filas de
importancia promediadas, distinto conjunto de variables), lo que haría a los 7 fallos todavía menos distinguibles
del ruido.

### Cierre del objetivo 4: los dos criterios preregistrados

El experimento de no respuesta preregistró dos criterios de coincidencia contra `imputacion_excluye`: importancia y
perfiles.

- **Importancia** (|SHAP| medio: ρ ≥ 0,8 y Jaccard del top-10 ≥ 0,6), en este bloque: 353 de 360 pares
  (niveles × folds) [confirmado, arriba].
- **Perfiles** (Jaccard del 10% de mayor riesgo ≥ 0,7 y ninguna composición con más de 5pp de diferencia), en el
  notebook 11: **267 de 270** folds × niveles [confirmado, `experimento_no_respuesta_perfiles_top10.csv`].
  - Cubre `fraccion_max_0.5`, `reponderado` y `reponderado_propension` (3 niveles × 90 folds).
  - Los 3 incumplimientos son aislados. Dos son por Jaccard apenas debajo de 0,7 (trayectoria h=1 2016
    `reponderado`, 0,677; permanencia h=1 2016 `fraccion_max_0.5`, 0,675). Uno es por composición (trayectoria h=4
    2020 `reponderado`, 6,2pp).

**Corrección al reporte del bloque C** [confirmado]. `.claude/reportes/bloque_c_no_respuesta.md` decía "228 de
231". La CSV del 11 tiene 270 filas (3 niveles × 90 folds) y las mismas 3 que no coinciden, así que el 231 era un
error de conteo del reporte, no otra corrida: su propia tabla por (objetivo, h) suma 270. Se corrigió a 267 de 270
el 2026-12-12.

**Hueco de cobertura** [confirmado]. El criterio de perfiles del 11 no incluye `imputacion_conserva`, que corre
dentro del bloque A y no entró en `experimento_no_respuesta_perfiles_top10.csv`. Para `conserva` solo está el
criterio de importancia: 84 de 90, el nivel con más fallos.

Con los dos criterios, los tres niveles del bloque C coinciden con `excluye` en casi todos los folds. Elegir cómo
tratar la no respuesta no cambia ni qué variables usa el GB ni a qué hogares marca como de mayor riesgo. Esto
sostiene `imputacion_excluye` como criterio principal y deja los demás niveles como sensibilidad [inferido].
`conserva` queda cerrado solo por importancia.

## 6. Objetivo 5: entrar a la pobreza contra no poder salir

Riesgo = probabilidad predicha alta de `pobre_th`: en entrada, caer; en permanencia, no salir. Las dos poblaciones
son disjuntas (no pobres y pobres en `t`).

### Rankings sobre las variables comunes (X_P0)

Spearman entre el |SHAP| medio de entrada y el de permanencia [confirmado, `shap_entrada_permanencia.csv`]:
- h=1: ρ 0,800, Jaccard del top-10 0,538;
- h=4: ρ 0,789, Jaccard 0,667.

Con los umbrales del objetivo 4, los dos perfiles **no coinciden**. Por comparación, entre semillas de un mismo
objetivo el p05 de ρ es ≥ 0,92.

Esta comparación es **descriptiva, no preregistrada**. Los umbrales 0,8 / 0,6 se fijaron para dos modelos del mismo
objetivo, entrenados sobre casi las mismas filas, donde la coincidencia es la hipótesis nula natural. Entrada y
permanencia tienen poblaciones disjuntas (no pobres contra pobres en `t`) y X distintas (X_AMPLIADA en entrada,
`aglomerado_t` en permanencia h=1; el ranking se restringe a las comunes de X_P0). No había razón para esperar que
coincidieran.

Los umbrales sirven como escala para decir cuán distintos son, no como contraste de una hipótesis. La evidencia de
que los perfiles difieren está en (c) y (a), no en el incumplimiento del umbral.

### (c) Lectura principal: por qué el decil de mayor riesgo es riesgoso

Σ SHAP medio del bloque en el decil de mayor riesgo predicho, menos el de su población (log-odds)
[confirmado, `shap_perfil_bloques.csv`, `shap_entrada_permanencia_bloques.csv`, figura `13c_perfil_bloques.png`].

| Bloque | Entrada h1 | Permanencia h1 | Entrada h4 | Permanencia h4 |
|---|---|---|---|---|
| posición | **1,27** (1,30) | 0,81 (0,82) | **1,30** (1,25) | 0,73 (0,74) |
| composición | 0,31 (0,25) | **0,82** (0,73) | 0,28 (0,29) | **0,81** (0,78) |
| ampliada | 0,55 (0,56) | — | 0,49 (0,56) | — |
| previa | 0,29 (0,29) | 0,18 (0,17) | 0,21 (0,23) | 0,17 (0,17) |
| laboral | 0,21 (0,22) | 0,15 (0,13) | 0,13 (0,14) | 0,09 (0,08) |
| contexto | 0,14 (0,10) | 0,20 (0,08) | 0,02 (0,03) | 0,10 (0,05) |
| ingresos | 0,12 (0,13) | 0,10 (0,15) | 0,10 (0,13) | 0,10 (0,16) |
| vivienda | 0,04 (0,03) | 0,12 (0,10) | 0,02 (0,03) | 0,16 (0,11) |
| educación | 0,09 (0,09) | 0,09 (0,07) | 0,07 (0,09) | 0,08 (0,07) |
| geografía | — | 0,06 (0,06) | — | — |

Entre paréntesis, el control fuera de muestra: modelos de cada fold sobre su test, con el decil calculado por fold y
los folds agrupados.

**Perfiles** [inferido, salvo los números]:
- **Entrada** es sobre todo cercanía a la línea (posición, 1,3) más una inserción laboral sin cobertura ni
  formalidad (ampliada 0,5 + laboral 0,1–0,2): hogares apenas por encima de la línea con ingreso laboral precario.
- **Permanencia** se reparte entre profundidad de la pobreza (0,7–0,8) y **composición** (0,8): hogares con muchos
  menores (`n_menores_18_t` ≥ 3, +0,44 a +0,61) y con más peso relativo de vivienda deficitaria y contexto del
  aglomerado. La composición pesa casi tres veces más que en entrada.
- La lectura fuera de muestra reproduce el orden y el tamaño de los bloques en los cuatro casos. La diferencia más
  grande es el contexto en permanencia (0,20 en train contra 0,08 fuera de muestra): es probable que parte de su
  aporte en train sea ajuste al período y no se transfiera [inferido].

### (a) Complemento: composición del decil de mayor riesgo

Diferencia en pp entre el decil y su población, modelo final sobre el train; entre paréntesis, folds sobre su test
[confirmado, `shap_perfil_composicion.csv`].

| Variable: nivel | Entrada h1 | Permanencia h1 | Entrada h4 | Permanencia h4 |
|---|---|---|---|---|
| jefe con secundario incompleto o menos | +23,9 (+25,1) | +19,9 (+18,2) | +21,9 (+24,0) | +18,8 (+17,8) |
| algún asalariado formal | −17,9 (−18,5) | −19,1 (−20,1) | −17,5 (−18,9) | −19,2 (−18,9) |
| solo asalariados informales | +16,6 (+17,2) | +18,6 (+15,3) | +17,8 (+18,3) | +16,3 (+12,1) |
| algún independiente sin asalariado formal | +15,4 (+16,3) | +2,6 (+3,2) | +17,7 (+18,2) | +2,2 (+2,0) |
| sin ocupados | −14,1 (−15,0) | −2,1 (+1,6) | −18,0 (−17,6) | +0,7 (+4,9) |
| jefe ocupado | +11,6 (+11,6) | +2,3 (−3,5) | +15,9 (+14,6) | +0,5 (−5,1) |
| solo perceptores previsionales | −16,1 (−16,5) | −5,6 (−4,5) | −18,9 (−18,6) | −5,6 (−4,4) |
| sin perceptores | +2,0 (+1,6) | +3,4 (+6,0) | +0,9 (+1,0) | +6,3 (+9,2) |
| era histórica | −0,2 (0,0) | +15,8 (0,0) | −6,9 (0,0) | +12,8 (0,0) |

- **Entrada:** el decil de riesgo es de hogares ocupados en la informalidad o la cuenta propia (+15 a +18pp), con
  menos jubilados y menos hogares sin ocupados. El riesgo de caer está en el trabajo precario, no en la inactividad.
- **Permanencia:** el decil de riesgo tiene menos asalariados formales y más informales, pero la cuenta propia casi
  no se sobrerrepresenta (+2pp). Los hogares sin perceptores y sin ocupados pesan algo más fuera de muestra (+5 a
  +9pp).
- **Rasgos comunes a los dos:** educación del jefe (+19 a +25pp) y falta de un asalariado formal (−18 a −20pp).
- **Era** [inferido]: en el train, el decil de mayor riesgo de permanencia está sobrerrepresentado en la era
  histórica (+13 a +16pp). El bloque era aporta casi nada (0,002–0,005 en (c)), así que el modelo no "usa" la era:
  los pobres de 2003–2015 eran más profundamente pobres y con más menores. En los folds la diferencia es 0 por
  construcción: cada test tiene una sola era y el decil se calcula por fold.

## 7. Tiempos de cómputo

[confirmado, `shap_tiempos.csv`, `shap_tiempos_shap.csv`]

| Etapa | Segundos |
|---|---|
| final (6 modelos × 5 semillas) | 800 |
| reentreno de referencias (180 ajustes) | 1.371 |
| costo | 54 |
| shap | 10.201 (2,83 h; estimación de la etapa costo: 2,76 h) |
| evaluación | 35 |

Dentro de la etapa shap:
- trayectoria h=1: 7.487 s;
- entrada h=1: 1.057 s;
- trayectoria h=4: 795 s;
- entrada h=4: 406 s;
- permanencia h=1: 311 s;
- permanencia h=4: 145 s.

No hizo falta submuestrear: la estimación quedó lejos del tope de 8 h. Disco: 39 GB libres al terminar, por
encima de la parada de 5 GB.

## 8. Anomalías y hallazgos

1. **Lectura de `"NA"` como faltante** [confirmado, corregido]. La primera corrida de la etapa `evaluacion` se
   cortó al graficar: `pd.read_csv` convertía en NaN la etiqueta `"NA"` (tramo o nivel sin dato, `it.SIN_DATO`).
   - Antes del corte, esa conversión ya había dejado afuera de `shap_cambio_signo.csv` los 96 tramos sin dato.
   - Se corrigió la lectura del notebook (`leer`, con `keep_default_na=False`) y se volvió a correr solo
     `evaluacion`, que lee las CSV ya escritas.
   - Las tablas de este informe son las de esa segunda corrida. Las CSV de la etapa shap no cambiaron: se escriben
     desde memoria.
2. **Salidas del notebook por etapas** [confirmado]. Cada corrida por etapas (`BLOQUE_E_ETAPAS`) reescribe el
   notebook con `--inplace`, así que el `.ipynb` muestra solo las salidas de la última (`evaluacion`). Los números
   de `final`, `reentreno_referencia`, `costo` y `shap` están en las CSV y en `corridas.csv` (una fila por corrida).
3. **Bandas vacías marcadas como "N chico"** (§3): son vacías por definición de la población, no un problema de
   muestra.
4. **Tramos colapsados** de `n_desocupados_t` y `n_mayores_65_t` (§3): limitación de la regla preregistrada,
   reportada y no corregida.
5. **El par h=4 2016–2017** (§4) es el mismo modelo y se marcó. En h=4 también cuenta dos veces en la estabilidad
   entre semillas (los dos folds tienen las mismas 5 semillas sobre el mismo train).
6. **Permanencia h=1: dos señales de posible ajuste al período** [inferido].
   - **Contexto con más aporte en train que fuera de muestra** (§6): en (c), 0,20 sobre el train del modelo final
     contra 0,08 en los tests de los folds. Es la única brecha grande entre las dos lecturas.
   - **`aglomerado_t` adoptado justo en el umbral:** el bloque D lo adoptó en el mismo (objetivo, h) con 9 de 17
     folds, umbral 9, y 1 fold que empeora. `docs/protocolo_holdout.md` ya declara como límite que su aporte puede
     no sostenerse en el holdout.
   - Las dos señales son información a nivel de aglomerado. El bloque contexto tiene tasas del aglomerado ×
     trimestre en el año móvil; el bloque geografía tiene el código del aglomerado. Las dos apuntan a que, en
     permanencia h=1, parte de lo que el modelo aprende del aglomerado y su contexto es propio del período de
     entrenamiento.
   - Matiz: el SHAP de geografía no muestra esa brecha (0,06 en train y fuera de muestra). La señal más fuerte es la
     del contexto, y es la adopción de `aglomerado_t` la que quedó en el borde de la regla.
   - Lectura para el 14: si permanencia h=1 pierde más que los otros (objetivo, h) en el holdout, este es el primer
     candidato a revisar. No se cambia nada antes de abrirlo.

## 9. Límites

- **Predictivo, no causal.** SHAP describe cómo el modelo usa cada variable, no lo que pasaría si cambiara.
- **Predictores correlacionados:** el reparto entre posición (razón, log de la razón, razón de indigencia, decil,
  `deccfr_t`), composición e ingresos es arbitrario. Por eso la lectura principal es por bloque.
- **Promedio de semillas en log-odds** (§1): desvío mediano < 0,004.
- **Objetivo 4:** el término de ruido es aproximado (K = 5 de X_PRINCIPAL contra K = 1 de X_BASE).
- **Lectura principal sobre el train del modelo final.** Los controles fuera de muestra reproducen el orden pero no
  cada valor.
- **Nada de esto mira el holdout.** La deriva de importancia entre épocas (§4) sugiere que el orden fino del fondo de
  la lista puede cambiar en 2023–2025.

## 10. Archivos

Versionados o para versionar:
- `src/modelo_final.py`: GB final, carga verificada, reentreno de referencias con verificación de reproducción.
- `src/interpretacion.py`: SHAP por semilla con aditividad, importancia, dependencia por banda, estabilidad y
  perfiles.
- `tests/test_modelo_final.py` y `tests/test_interpretacion.py`.
- `notebooks/13c_shap_perfiles.ipynb`: etapas `guardas`, `final`, `reentreno_referencia`, `costo`, `shap` y
  `evaluacion`.
- `data/08_modelo_final/**/manifest.json` y `ajuste.json`.
- `docs/informe_bloque_e.md` (este informe) y `docs/protocolo_holdout.md` (desvío del 2026-12-12).
- `README.md` (fila del 13c), `scripts/regenerar.sh` (corre el 13c) y `.gitignore` (`data/08_modelo_final/**/*.txt`).
- `data/meta/corridas.csv`: una fila por corrida del 13c.

No versionados:
- `data/08_modelo_final/**/*.txt` (boosters) y `*.parquet` (muestra de SHAP, 2.000 filas por fold);
- `data/meta/shap_*.csv`;
- `figuras/13c_*.png`.

Fuera del repo versionado: `.claude/decisiones.md`, que recibió el preregistro antes de correr.
