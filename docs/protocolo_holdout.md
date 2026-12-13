# Protocolo de la evaluación en el holdout (notebook 14)

Fijado el 2026-11-28, antes de abrir el holdout y con la selección del walk-forward cerrada (notebooks 09–13). Este
documento declara qué se evalúa, cómo se compara y qué se espera que falle. No se modifica después de abrir el
holdout. Si hace falta un cambio, se agrega como desvío fechado al final, con el motivo y sin borrar lo anterior.

## Alcance y candado

- Holdout: pares con origen `t` ≥ 2023T1 y destino `t+h` ≤ 2025T4 (orígenes 2023T1–2025T3 en h=1 y 2023T1–2024T4
  en h=4), conjunto limpio (`imputacion_excluye`), sin ponderar como
  criterio principal y `peso_normalizado_trimestre` como lectura poblacional.
- El holdout solo se abre con `validacion.abrir_holdout(..., notebook="14_evaluacion_holdout", motivo=...)`. La
  apertura queda registrada en `data/meta/corridas.csv`, y una segunda apertura para el mismo `h` exige `reapertura`
  con su justificación. Ningún otro notebook lo lee. Las funciones de ajuste y selección llevan `@solo_train`.
- Se abre una vez por h, con todo lo de abajo ya fijado. Ningún hiperparámetro, umbral, ventana ni configuración se
  elige o reajusta mirando el holdout.

## Entrenamiento final

Cada configuración se reentrena una sola vez por (objetivo, h) sobre todo el train (destino `t+h` ≤ 2022T4, con el
embargo de h: 2022T4 en h=1 y todo 2022 en h=4). La validación interna, el reajuste y las semillas son los del
walk-forward:

- validación interna en el último año de origen del train (`modelos.particion_validacion_interna`), con embargo
  interno de h;
- reajuste del GB sobre todo el train con `round(mejor_iteracion × min(n_final/n_es, 1,5))`;
- la fuerza del lineal se elige en la validación interna y no se reescala.

## Las seis configuraciones, por (objetivo, h)

Todas usan X_PRINCIPAL (`modelos.X_PRINCIPAL_VERSION`), `imputacion_excluye` y el universo 2003–2025.

| Configuración | Definición | Hiperparámetros |
|---|---|---|
| persistencia | trayectoria: variación 0; entrada y permanencia: `pobre_t` como probabilidad (`validacion.predecir_linea_base`) | — |
| decil | media (o tasa) del train por decil de `ratio_linea_pobreza_t` en la subpoblación | — |
| lineal regularizado | preprocesamiento del lineal (indicador de faltante, valor neutro, recorte 0,5/99,5, estandarización) | penalización `PENALIZACION_LINEAL`: L1 (lasso en trayectoria h=1 y h=4; logística L1 en entrada h=1 y h=4 y permanencia h=1) y L2 (logística, permanencia h=4); fuerza en {0,1, 1, …, 100.000} por validación interna |
| árbol de decisión | sklearn, NA nativo, one-hot de `NIVELES_CATEGORICOS`, probabilidades recortadas a [0,001, 0,999] | `comparacion_tecnicas.HIPERPARAMETROS_ARBOL` (tabla abajo) |
| random forest | sklearn, 100 árboles por semilla, a lo sumo 100.000 filas por árbol (`MAX_FILAS_POR_ARBOL`), K = 5 semillas `SEMILLAS_X_PRINCIPAL`, promedio de las 5 y recorte a [0,001, 0,999] | `tecnicas.HIPERPARAMETROS_TECNICA` (tabla abajo) |
| gradient boosting (referencia) | LightGBM, NA nativo, K = 5 semillas `SEMILLAS_X_PRINCIPAL`, lr 0,05, paciencia 100 | `modelos.HIPERPARAMETROS_GB` (tabla abajo) |

Hiperparámetros por (objetivo, h):

| Objetivo | h | Árbol (`max_depth`, `min_samples_leaf`) | RF (`max_features`, `min_samples_leaf`) | GB (`num_leaves`, `min_data_in_leaf`, `feature_fraction`) | X_PRINCIPAL |
|---|---|---|---|---|---|
| trayectoria | 1 | 12, 100 | 0,2, 5 | 63, 100, 0,9 | X_P0 + X_AMPLIADA |
| trayectoria | 4 | 10, 100 | 0,2, 5 | 15, 100, 0,6 | X_P0 + X_AMPLIADA |
| entrada | 1 | 10, 1000 | 0,2, 20 | 15, 1000, 0,6 | X_P0 + X_AMPLIADA |
| entrada | 4 | 10, 1000 | 0,2, 20 | 15, 1000, 0,6 | X_P0 + X_AMPLIADA |
| permanencia | 1 | 8, 1000 | 0,2, 20 | 15, 100, 0,9 | X_P0 + `aglomerado_t` |
| permanencia | 4 | 6, 100 | 0,4, 50 | 15, 100, 0,6 | X_P0 |

El árbol se eligió en la grilla ampliada del `09c`, profundidad {6, 8, 10, 12} × hoja {100, 1000}, con la validación
interna de los 6 últimos folds y la pérdida media. Trayectoria h=1 cayó en el borde (12). Ahí, y solo ahí, se probaron
{14, 16, 20} × {100, 1000}, y 12/100 quedó como mínimo interior. El RF eligió en la grilla del `09b`
(`max_features` {0,2, 0,4} × `min_samples_leaf` {5, 20, 50, 200}). En trayectoria la hoja elegida, 5, era el extremo
inferior; en el `09c` se amplió a hoja {1, 2} × `max_features` {0,2, 0,4} con el mismo procedimiento, y 0,2/5 siguió
como mínimo en h=1 y h=4 (`arbol_rf_grilla_rf_hoja_resumen.csv`). La hoja 1 es el límite natural de la grilla: no se
amplía más. `n_estimators` no se buscó: en un RF, más árboles no suben el error
esperado, solo bajan la varianza del promedio. El tamaño efectivo es 100 × K = 500 árboles, y la banda de K semillas
mide el ruido que queda.

## Métricas y formato de la comparación

- **Principal**: log loss (entrada, permanencia) y RMSE (trayectoria), sin ponderar. En persistencia, log loss y AUC
  quedan en NA (predicción degenerada 0/1): en entrada y permanencia la persistencia no tiene métrica principal ni
  puesto por ella; se reporta con las métricas que sí aplican.
- **Secundarias**: AUC-ROC y AUC-PR relativa `(AP − π)/(1 − π)` (discriminación); calibración de nivel por separado
  (media predicha − tasa observada, intercepto y pendiente de la logística de y sobre logit(p), ECE); MAE en
  trayectoria.
- **Sensibilidad al cambio** (entrada y permanencia), igual que en el 13:
  - el umbral principal es la prevalencia del train (en el holdout, la del train final);
  - en entrada se marca p̂ ≥ π; en permanencia el evento es la salida (y = 0) y se marca p̂ < π;
  - se reportan sensibilidad, precisión y fracción marcada;
  - como complemento, el cupo top-q, con q igual a la prevalencia del train;
  - persistencia en NA donde no aplica.
- **IC95%**: bootstrap de cluster por vivienda (`CODUSU` + `AGLOMERADO_t`, 200 réplicas, semilla 42) y por aglomerado
  × trimestre. Se reporta el más ancho. En el walk-forward (13) el IC fue solo por vivienda; el del holdout es igual o
  más ancho, así que un contraste que en el walk-forward era mejora puede quedar como empate sin que el ranking haya
  cambiado. Las diferencias son pareadas: un único bootstrap para las seis
  configuraciones.
- **Contrastes**: cada configuración contra el GB y contra el decil. "Mejora" o "empeora" exige que el Δ quede a la
  vez fuera del IC95% y fuera de la banda de ruido. La banda del contraste es √(banda_a² + banda_b²), con la banda de
  K = 5 del GB (bloque D) y la del RF (`09c`), tomada en su mayor valor entre folds. Las configuraciones deterministas
  tienen banda 0. Las métricas de calibración se reportan sin la marca de mejora o empate.
- **Formato**: una tabla por (objetivo, h) con la métrica principal y su IC, la posición de cada configuración y
  la del walk-forward (versión definitiva del 13) lado a lado, más las secundarias. También el holdout por año de
  origen (2023, 2024, 2025), como lectura descriptiva de la deriva.
- **Lecturas descriptivas** (no ordenan ni deciden), igual que en el 13: media del Δ pareado contra el GB entre los
  años de origen y métrica principal agrupada (pooled) sobre todos los pares. En el holdout hay un solo ajuste por
  configuración: la métrica de toda la muestra ya es la agrupada, y el ranking del holdout es por ella con sus
  contrastes.

## Ranking del walk-forward (versión definitiva del 13)

Es el ranking contra el que se compara el holdout. Se ordena por la mediana entre folds del Δ pareado contra el GB
(RMSE en trayectoria, log loss en entrada y permanencia), sobre todos los folds (h=1: 17; h=4: 13, de 12 ajustes
distintos). Entre paréntesis, la mediana de Δ. Persistencia no tiene puesto en entrada ni permanencia (log loss en NA).
Fuente: `comparacion_tecnicas_tabla_resumen_definitiva.csv`.

| Objetivo | h | 1º | 2º | 3º | 4º | 5º | 6º |
|---|---|---|---|---|---|---|---|
| trayectoria | 1 | GB | RF (+0,0033) | lineal (+0,0070) | árbol (+0,0181) | decil (+0,0533) | persistencia (+0,0821) |
| trayectoria | 4 | GB | RF (+0,0025) | lineal (+0,0035) | árbol (+0,0147) | decil (+0,0429) | persistencia (+0,0820) |
| entrada | 1 | GB | RF (+0,0038) | lineal (+0,0041) | árbol (+0,0157) | decil (+0,0283) | — |
| entrada | 4 | GB | lineal (+0,0020) | RF (+0,0021) | árbol (+0,0119) | decil (+0,0254) | — |
| permanencia | 1 | GB | lineal (+0,0052) | RF (+0,0072) | árbol (+0,0257) | decil (+0,0635) | — |
| permanencia | 4 | GB | RF (+0,0044) | lineal (+0,0045) | árbol (+0,0267) | decil (+0,0561) | — |

La media del Δ y la métrica agrupada (pooled) son lecturas descriptivas. Coinciden con el orden por mediana salvo en
dos (objetivo, h):
- trayectoria h=4: por media y por pooled el RF queda primero (media de Δ −0,0006; RMSE agrupado 0,44626 contra
  0,44730 del GB). Mejora contra el GB más allá del IC y la banda en 4 de 13 folds y empeora en 7 (3,5 y
  6,5 de 12 ajustes distintos);
- entrada h=4: por media y por pooled el RF queda segundo y el lineal tercero (media +0,0014 contra +0,0046).

El ranking de referencia sigue siendo el de la mediana.

## Lo que no cambia la configuración

- Los bloques B (curva de aprendizaje, 13b) y C (no respuesta) son descriptivos: no cambian ninguna configuración
  del holdout.
- El bloque E (SHAP y perfiles, 13c) se calcula sobre el modelo final de train. En el holdout es solo descriptivo.

## Regla de lectura

El holdout **confirma el ranking**; no reemplaza la elección del walk-forward.

- Ninguna configuración, hiperparámetro ni X se cambia por el resultado del holdout.
- Si el ranking por la métrica principal coincide con el del walk-forward, se reporta como confirmado. Si difiere,
  el ranking del holdout se reporta como **resultado**, con los contrastes y sus IC. La configuración del informe
  sigue siendo la del walk-forward.
- Un cambio de posición entre configuraciones cuyo contraste es empate (dentro del IC o de la banda) no cuenta como
  ranking distinto.

## Límites conocidos (declarados antes de abrir)

- **Período de crisis y recuperación.** 2023–2025 incluye la aceleración inflacionaria de 2023, el salto de precios
  de fines de 2023 y la recuperación de 2024–2025. Es una deriva fuerte respecto del train. Se espera que todas las
  configuraciones pierdan respecto del walk-forward, y el ranking puede moverse por la deriva.
- **Calibración de nivel.** Se espera que falle: la prevalencia de entrada y permanencia en el holdout difiere de la
  del train, y ningún modelo ve esa información. La media predicha − tasa y el intercepto se reportan, pero no se
  usan para ordenar. La discriminación (AUC) se lee por separado.
- **Sensibilidad al umbral.** Con deriva de prevalencia, el umbral fijo en π del train marca una fracción distinta
  de la observada. El cupo top-q no depende del nivel y es el complemento para esa lectura.
- **`aglomerado_t` en permanencia h=1.** Se adoptó justo en el umbral de la regla del bloque D (9 de 17 folds, umbral
  9, con 1 fold que empeora). Su aporte en el holdout puede no sostenerse.
- **Cuestionario 2023T4.** Cambian las `V*` de estrategias (fuera de X) y la clasificación de `CAT_INAC`
  (`n_se_jubila_previo_t` ya salió de X_PRINCIPAL). Las variables que siguen en X pasaron la prueba de NA como sello
  de era y la tabla de continuidad del 07, pero un cambio de nivel no detectado sigue siendo posible.
- **RF con tope de filas.** El RF ajusta cada árbol con a lo sumo 100.000 filas. La sensibilidad sin tope (`09c`,
  trayectoria h=4, 6 últimos folds) está en el 13. El holdout usa el RF con tope, igual que el walk-forward.
- **Folds h=4 2016 y 2017 con el mismo train.** Ningún par h=4 tiene destino entre 2015T3 y 2016T4: los orígenes
  2015T3–2016T1 no se publicaron y los de 2015T1–T2 cruzan el corte de `CODUSU`. Por eso el train del fold 2016 y el
  del 2017 son idénticos (último destino 2015T2, 100% histórico). Los rankings del walk-forward en h=4 salen de 13
  folds pero de 12 ajustes distintos. Al compararlos con el holdout, ese modelo cuenta dos veces
  (`comparacion_tecnicas_folds_train.csv`).
  - La validación interna de los dos folds también es la misma (año de origen 2014): la pérdida de validación es
    idéntica en cada combinación. Por eso la grilla de cada técnica en h=4 (árbol, RF y los hiperparámetros del GB
    del bloque A) se eligió en los "6 últimos folds" sobre 5 validaciones distintas, con la de 2014 pesando doble en
    la pérdida media. Afecta a todas las técnicas por igual. La fuerza del lineal se elige por fold, así que solo
    queda repetida en 2016 y 2017. No se reajusta nada. El train final del holdout no tiene este problema: llega hasta 2022.
- **Bandas de ruido.** La sensibilidad y la AUC-PR no tienen banda de semillas medida para el GB; esos contrastes se
  marcan solo con el IC.

Versión del 2026-11-29, antes de abrir el holdout.

## Desvío 2026-12-12: entrenamiento final del GB en el 13c

Agregado antes de abrir el holdout (0 eventos `apertura_holdout`). No cambia ninguna configuración, hiperparámetro,
X ni métrica de este protocolo; cambia dónde se entrena el GB final.

- El GB de referencia (X_PRINCIPAL, K = 5 `SEMILLAS_X_PRINCIPAL`) se entrena una sola vez por (objetivo, h) en el
  notebook `13c_shap_perfiles` (bloque E), con el procedimiento de "Entrenamiento final" de arriba, y se guarda en
  `data/08_modelo_final/{objetivo}/h={h}/configuracion={id}/`: un `modelo_semilla=*.txt` por semilla y un
  `ajuste.json` con `n_final`, el hash de las claves de par del train, el commit y la versión de LightGBM. El id es
  el de la configuración del walk-forward (bloque D).
- El 14 carga ese GB con `modelo_final.cargar_modelo_final`, que verifica el id, el hash del train y la versión de
  LightGBM, y falla si algo no coincide. No lo reentrena.
- El 14 entrena las otras cinco configuraciones (persistencia, decil, lineal regularizado, árbol y RF) bajo este
  mismo protocolo. El RF final no se guarda.
- El bloque E usa ese mismo GB final; en el holdout es solo descriptivo, como dice "Lo que no cambia la configuración".

## Desvío 2026-12-12: lectura descriptiva del universo 2016+ en el 14

Decidido antes de abrir el holdout y antes de correr el bloque B (13b).

- El 14 evalúa además, como lectura descriptiva, dos configuraciones entrenadas solo con el universo 2016+ (origen
  ≥ 2016, destino ≤ 2022T4):
  - el GB de X_PRINCIPAL con K = 5, con el mismo procedimiento de "Entrenamiento final";
  - el decil de `ratio_linea_pobreza_t`.
- El GB de U1 lo entrena y lo guarda el 13b en `data/08_modelo_final/universo_2016/{objetivo}/h={h}/configuracion={id}/`.
  El 14 lo carga con `modelo_final.cargar_modelo_final(..., universo="universo_2016_2025")`, que verifica id,
  universo, `hash_train` y versión de LightGBM, y no lo reentrena. El decil de U1 lo ajusta el 14.
- Se reportan las mismas métricas que para las seis configuraciones, sobre las mismas filas del holdout, y el
  contraste pareado contra el GB de 2003–2025 con su IC.
- No cambia nada de lo anterior: ni las seis configuraciones, ni el ranking (que sigue siendo entre ellas, con el
  universo 2003–2025), ni el train final, ni las métricas principales, ni el candado. Las dos configuraciones de U1
  no entran en ninguna elección.
- La comparación de universos con modelos tiene dos partes: los folds comparables del bloque B
  (`docs/informe_bloque_b.md`) y esta lectura del holdout. Ninguna de las dos es criterio de adopción.
