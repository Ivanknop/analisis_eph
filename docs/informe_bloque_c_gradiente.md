# Bloque C, pendiente: gradiente de la permanencia predicha según los ingresos imputados (informe, 2026-12-13)

En el bloque C quedó abierto un único efecto sistemático: cuanto más ingreso imputado por INDEC entra en el train,
más baja la permanencia predicha. Este informe responde dos preguntas:
1. ¿El gradiente supera el ruido de ajuste?
2. Si lo supera, ¿acerca o aleja la predicción de la permanencia observada?

Alcance:
- todo es validación walk-forward dentro de train (destino ≤ 2022T4);
- el holdout no se abrió: 0 eventos `apertura_holdout` en `corridas.csv`, verificado antes de cada etapa y al final;
- es descriptivo: no cambia el criterio principal (`imputacion_excluye`);
- todo es contribución predictiva y asociación, no efecto causal.

Preregistro en `.claude/decisiones.md`, sección "Bloque C — gradiente de la permanencia predicha según los ingresos
imputados". **No es ciego**: las medianas del sesgo por nivel ya se conocían por el reporte del bloque C y la auditoría
del 2026-12-13. Lo que decide la regla es la lectura fold a fold contra IC y banda, que no se conocía.

Marco:
- GB de X_BASE con una semilla. Se usan las predicciones ya escritas, sin reentrenar: `excluye` y `conserva` del
  bloque A, `fraccion_max_0.5` ("fmax") del bloque C.
- Entrada (control) y permanencia, h ∈ {1, 4}, folds h=1 2006–2022 (17) y h=4 2008–2014 + 2016–2021 (13).
- Las tres variantes se alinearon por `CLAVE_PAR` + `y_observado` sobre el test limpio de cada fold, sin diferencias
  en ningún fold [confirmado]: el gradiente no viene de la composición del test.
- Un bootstrap de cluster por vivienda (200 réplicas) por fold.
- Sesgo de nivel = media predicha − tasa observada.

Fuentes: notebook `11b_gradiente_imputados`, módulo `src/gradiente_imputados.py`; tablas en
`data/meta/gradiente_*.csv`; figura `figuras/11b_gradiente_imputados.png`.

## 1. Banda de K = 1 [confirmado, `gradiente_banda.csv`, `gradiente_banda_razones.csv`]

Se verificó la banda del bloque D reentrenando `conserva` con las 5 semillas del bloque D en h=1 2021–2022 y h=4
2020–2021. Las de `excluye` son las mismas configuraciones del bloque D y se reanudaron (10 de 10 por (objetivo, h)).

| (objetivo, h) | Fold | Banda D | Propia `excluye` | Propia `conserva` | Razón `conserva` / D |
|---|---|---|---|---|---|
| permanencia 1 | 2021 | 0,0078 | 0,0078 | 0,0083 | 1,07 |
| | 2022 | 0,0037 | 0,0037 | 0,0090 | **2,40** |
| permanencia 4 | 2020 | 0,0214 | 0,0214 | 0,0147 | 0,69 |
| | 2021 | 0,0101 | 0,0101 | 0,0047 | 0,46 |
| entrada 1 | 2021 | 0,0023 | 0,0023 | 0,0019 | 0,83 |
| | 2022 | 0,0035 | 0,0035 | 0,0019 | 0,55 |
| entrada 4 | 2020 | 0,0029 | 0,0029 | 0,0045 | 1,58 |
| | 2021 | 0,0034 | 0,0034 | 0,0050 | 1,45 |

- La propia de `excluye` reproduce exactamente la del D (razón 1,00 en los 8 casos): el procedimiento es el mismo.
- Razón máxima por (objetivo, h): permanencia h=1 **2,40**, entrada h=4 1,58, permanencia h=4 y entrada h=1 1,00
  (sin escalar).
- Aplicando la regla preregistrada, la banda de permanencia h=1 en los 15 folds no verificados es la del D × 2,40
  (0,0186). Queda varias veces la del D: es la lectura más exigente.

## 2. ¿Supera el ruido? [confirmado, `gradiente_resumen.csv`, `gradiente_lectura.csv`]

Regla por (objetivo, h): un contraste "baja" si la mediana de Δ < 0, ≥ ⌈n/2⌉ folds bajan más allá del IC y de la
banda y ≤ 2 suben. El gradiente supera el ruido si `conserva − excluye` baja y los dos pasos tienen mediana < 0.

| (objetivo, h) | `fmax − excluye` | `conserva − fmax` | `conserva − excluye` | Gradiente |
|---|---|---|---|---|
| permanencia 1 | −0,0063; 2 / 0 | −0,0138; 10 / 0 | **−0,0220; 15 / 0 → baja** | **supera el ruido** |
| permanencia 4 | −0,0090; 0 / 0 | −0,0156; 4 / 0 | **−0,0259; 10 / 0 → baja** | **supera el ruido** |
| entrada 1 | −0,0012; 0 / 0 | +0,0056; 0 / 12 | +0,0036; 0 / 11 → **sube** | no (no monótono) |
| entrada 4 | −0,0022; 0 / 1 | +0,0039; 0 / 1 | +0,0015; 2 / 1 → no distinguible | no |

Mediana de Δ; folds que bajan / suben más allá del IC y la banda.

- **Permanencia:** el gradiente supera el ruido en los dos h. `conserva − excluye` baja en 15 de 17 folds (h=1) y
  10 de 13 (h=4), sin ningún fold en contra.
- **Los dos pasos tienen mediana negativa.** El primero (`fmax − excluye`, hasta 50% imputado) es chico frente a la
  banda: baja en 2 y 0 folds. El segundo (todo el imputado) concentra el efecto.
- **El efecto se achica en los folds recientes** [confirmado por fold]: en permanencia h=1, de −0,02 a −0,05 hasta
  2016, a −0,007 en 2020–2021 y +0,005 en 2022 (dentro de la banda).
  - [inferido] Coherente con que la fracción histórica del train baja a medida que se suman años regulares, sin
    imputación INDEC.

## 3. ¿Acerca o aleja? [confirmado, `gradiente_contrastes_marcados.csv`]

Misma regla sobre Δ|sesgo| de `conserva − excluye`:

| (objetivo, h) | Mediana Δ\|sesgo\| | Folds que acercan / alejan | Lectura |
|---|---|---|---|
| permanencia 1 | +0,0070 | 5 / 8 | no distinguible |
| permanencia 4 | +0,0168 | 2 / 6 | no distinguible |
| entrada 1 | +0,0026 | 3 / 5 | no distinguible |
| entrada 4 | +0,0016 | 1 / 2 | no distinguible |

- Ningún (objetivo, h) pasa la regla. La mediana va en la dirección de "aleja" en los cuatro.
- Por qué no pasa: el gradiente es un corrimiento de nivel hacia abajo; si acerca o aleja depende del signo del
  sesgo de `excluye` en cada fold [confirmado].
  - **Permanencia h=1:** `excluye` sobrepredice en 7 de 17 folds (2006–2008, 2011, 2015–2017). Ahí `conserva` acerca
    en 5. En los 10 donde subpredice, `conserva` aleja en 8.
  - **Permanencia h=4:** sobrepredice en 6 de 13 y subpredice en 7. `conserva` aleja en 6 de los 7.
  - **Folds recientes** (2018–2022, h=1): `excluye` subpredice en los cinco. `conserva` aleja en 2018, 2019 y 2020 y
    queda dentro en 2021–2022.
- Respuesta a la pregunta 2: el efecto no es ni sesgo ni corrección de forma uniforme. Es un corrimiento hacia abajo
  que aleja de lo observado en los folds donde `excluye` ya subpredice, que son la mayoría de los recientes.
- [inferido] Para el holdout (origen ≥ 2023) importa la situación de los folds recientes: ahí incluir imputados no
  mejoraría la calibración de nivel. Esto apoya mantener `imputacion_excluye`, que ya era el criterio principal.

## 4. Control: entrada [confirmado]

- La expectativa era "no distinguible" en `conserva − excluye`. Se cumple en h=4 y **no en h=1**: ahí `conserva`
  sube la entrada predicha en 11 de 17 folds (mediana +0,0036, banda 0,0035).
- El efecto se concentra en 2006–2016 (+0,003 a +0,018) y se achica desde 2017 (≤ +0,004, y negativo en 2020–2021).
- No es monótono: `fmax − excluye` tiene mediana −0,0012, así que el paso a `conserva` es el que sube.
- En |sesgo| no se distingue del ruido.
- [inferido] Encaja con el mecanismo de §5: entre los no pobres con ingreso imputado en `t`, la entrada observada es
  mayor. La imputación mueve a los hogares hacia el centro en las dos direcciones, no solo en permanencia. El control
  no queda limpio: la distorsión también existe en entrada, más chica.

## 5. Mecanismo (descriptivo, train, era histórica) [confirmado, `gradiente_mecanismo.csv`]

Tasa observada del evento en el train (pares válidos con `imputacion_conserva`, destino ≤ 2022T4), sin ponderar. La
lectura con `peso_normalizado_trimestre` difiere en ≤ 0,02 en todas las celdas salvo el tramo NA.

**Permanencia, tasa de salida de la pobreza** (entre `pobre_t` = True):

| Punta imputada | h=1 (n) | h=4 (n) |
|---|---|---|
| ninguna (histórica) | 0,241 (65.624) | 0,292 (54.378) |
| solo `t` | 0,370 (7.687) | 0,419 (6.668) |
| solo `t+h` | 0,442 (8.079) | 0,471 (7.136) |
| ambas | 0,498 (5.027) | 0,562 (3.641) |
| regional 2016 (sin imputación) | 0,283 (32.144) | 0,300 (24.498) |

Por tramo de `fraccion_max_par` (histórica): 0 → 0,241 / 0,292; ≤ 0,5 → 0,355 / 0,408; > 0,5 → 0,463 / 0,500
(h=1 / h=4).

**Entrada, tasa de entrada** (control): ninguna 0,106 / 0,107; solo `t` 0,146 / 0,134; solo `t+h` 0,115 / 0,113;
ambas 0,103 / 0,103.

Lectura [inferido; asociación, no causa]:
- En los pares con alguna punta imputada, la salida de la pobreza observada es 1,4 a 2,1 veces la de los pares sin
  imputar de la misma era. Crece con la fracción imputada y es máxima con las dos puntas imputadas.
- La tasa de los limpios históricos (0,24 / 0,29) está cerca de la de la era regular (0,28 / 0,30), que no tiene
  imputación INDEC. Lo que se aparta son los imputados.
- Es lo que predice la hipótesis: el hot-deck exagera la regresión a la media (pendiente casi el doble en el 05d), así
  que en los imputados aparecen más salidas. Un modelo entrenado con ellos aprende una permanencia menor.
- No se descarta que los hogares imputados sean también distintos en lo real (selección de la no respuesta). Esta
  tabla no separa las dos cosas.

## 6. Tiempos [confirmado, `gradiente_tiempos.csv`, `gradiente_costo.csv`]

| Etapa | Tiempo |
|---|---|
| carga | 11 s |
| evaluación (60 folds en total) | 3,5 min |
| costo (estimado para la banda: 0,13 h) | 53 s |
| banda (36 ajustes nuevos de `conserva`) | 7,9 min |
| mecanismo | 2 s |
| resumen | 3 s |
| **total** | **≈ 12,5 min** |

## 7. Anomalías y hallazgos

1. **El control de entrada falla en h=1** (§4). No cambia la lectura de permanencia: el gradiente de permanencia es
   unas 6 veces más grande en h=1 y monótono. Muestra que la distorsión por imputación no es exclusiva de permanencia.
2. **Banda de `conserva` en permanencia h=1 2022: 2,40 veces la del D.** Por la regla, escala la banda de los otros
   15 folds. Es un solo fold con test chico (3.771 pares), así que la escala puede ser exagerada. Aun así, el
   gradiente pasa en 15 de 17.
3. **En permanencia h=4 la banda propia de `conserva` es menor que la del D** (razón 0,46–0,69). Se usa la del D, como
   fija la regla (la mayor).
4. **El paso `fmax − excluye` no se distingue del ruido fold a fold** (2 y 0 folds), aunque su mediana es negativa.
   La monotonía se cumple en las medianas, que es lo que pide la regla. Con el umbral de 0,5 de fracción imputada
   entra poco ingreso imputado.
5. **Tramo NA de `fraccion_max_par`**: 78 pares (h=1) y 72 (h=4) en permanencia, y 103 / 91 en entrada, son imputados
   sin fracción válida. Se reportan con su tasa y no se descartan. Su lectura ponderada difiere más (0,35 contra
   0,28) por el N chico.
6. **El costo midió un ajuste ya incluido en la banda**: la primera semilla de `conserva` del último fold verificado
   se escribió en la etapa `costo` y la etapa `banda` la reanudó (1 de 10 por (objetivo, h)).
7. **Formato de `gradiente_lectura.csv`**: la columna `mediana_pasos` salió como `np.float64(...)` en la primera
   corrida. Se corrigió y se volvió a correr solo `resumen`, sin cambiar ningún valor.

## 8. Límites

- Una semilla por nivel en las predicciones evaluadas (K = 1); la banda se verificó en 2 folds por h.
- La pregunta 2 depende del signo del sesgo de `excluye` en cada fold, que varía con el contexto (crisis 2018–2020).
  Con 13–17 folds no hay una respuesta única.
- El mecanismo es una asociación en el train. No separa la distorsión del hot-deck de diferencias reales entre
  hogares que responden y que no.
- El gradiente se midió con X_BASE (bloques A y C), no con X_PRINCIPAL. [inferido] La diferencia entre las dos X es
  chica frente al efecto, pero no se verificó.

## 9. Archivos

- Notebook: `notebooks/11b_gradiente_imputados.ipynb` (etapas por env `GRADIENTE_ETAPAS`).
- Módulo: `src/gradiente_imputados.py` (nuevo); tests en `tests/test_gradiente_imputados.py` (10).
- Predicciones de la banda: `data/07_predicciones/{entrada,permanencia}/h={1,4}/configuracion={id}/` de `conserva`
  con semilla, con `manifest.json`; float32 + zstd; sin modelos.
- Tablas (`data/meta/`):
  - `gradiente_metricas_fold`, `gradiente_contrastes_fold`, `gradiente_contrastes_marcados`;
  - `gradiente_banda`, `gradiente_banda_ajustes`, `gradiente_banda_razones`;
  - `gradiente_resumen`, `gradiente_lectura`, `gradiente_mecanismo`;
  - `gradiente_costo`, `gradiente_tiempos`.
- Figura: `figuras/11b_gradiente_imputados.png`.
- Preregistro: `.claude/decisiones.md`.
