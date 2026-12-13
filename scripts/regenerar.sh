#!/usr/bin/env bash
# Regenera el pipeline corriendo los notebooks en orden de dependencia. No
# modifica el código de ningún notebook: ejecuta con nbconvert --inplace, así
# que los .ipynb versionados quedan con sus salidas actualizadas.
#
# Uso:
#   scripts/regenerar.sh            capas y diagnósticos (01 a 08), ~1 h
#   scripts/regenerar.sh --modelos  además la Fase D (09 a 13), ~30 h o más
#
# Requiere antes de correr:
#   - data/eph_cache/ con los microdatos ya descargados (EphClient, aparte
#     de este script). Los 5 trimestres .rar (2014T1/T3/T4, 2015T1/T2)
#     necesitan además `unar` instalado para extraerse.
#   - Los insumos versionados de data/ (canastas_indec/, insumos_lineas/ y los
#     CSV versionados de data/meta/).
#
# Orden: numérico, salvo que 06c va junto a 06 (escriben la misma capa, una era
# cada uno) antes de los diagnósticos 06b/06d, y que los diagnósticos de no
# respuesta 05d/05e/05f van después de 06c (leen el panel y la capa 05). La
# Fase D va en el orden en que se apoya cada bloque: 09/10 (bloque A), 11
# (bloque C), 12 (bloque D, fija X_PRINCIPAL), 09b (A', usa X_PRINCIPAL y la
# referencia GB K = 5 del 12), 09c (completa árbol, RF y lineal) y 13
# (evaluación). Ninguno abre el holdout (14_evaluacion_holdout no existe todavía
# y no entra acá).
#
# Etapas de la Fase D: las mismas que registra data/meta/corridas.csv para
# llegar al estado actual. Las selecciones de hiperparámetros ya hechas (ETAPA
# "grilla" de 09/10) quedan fijas en src/ y no se vuelven a correr; tampoco la
# etapa "costo" del 09b ni las sensibilidades que no cambiaron la elección
# (folds_rf_hoja del 09c).
#
# No lo regenera ningún notebook: data/meta/arbol_rf_lasso_max_iter.csv (control
# del lasso con max_iter 20.000, citado en .claude/decisiones.md).
#
# Duraciones reales de corridas anteriores en data/meta/corridas.csv.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

MODELOS=false
case "${1:-}" in
    "") ;;
    --modelos) MODELOS=true ;;
    *) echo "uso: $0 [--modelos]" >&2; exit 2 ;;
esac

correr() {
    local nb="$1"
    local ruta="notebooks/${nb}.ipynb"
    echo "=== ${nb} ${2:-} ==="
    local inicio fin
    inicio=$(date +%s)
    jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 "$ruta"
    fin=$(date +%s)
    echo "--- ${nb}: $((fin - inicio))s ---"
}

CAPAS=(
    01_ingesta_armonizacion
    01b_capa_tipada_nucleo
    02_panel_hogares
    03_exploracion_descriptiva
    04_trayectorias
    05_distancia_linea_pobreza
    05b_canastas_retropoladas
    05c_distancia_historica
    05g_figura_serie_pobreza
    06_trayectorias_distancia
    06c_trayectorias_distancia_historica
    05d_no_respuesta_historica
    05e_no_respuesta_cotas
    05f_no_respuesta_propension_imputacion
    06b_diagnosticos_trayectoria
    06d_diagnosticos_dos_universos
    07_features
    08_diseno_validacion
)

for nb in "${CAPAS[@]}"; do
    correr "$nb"
done

if ! $MODELOS; then
    echo "Capas y diagnósticos regenerados (01 a 08). Fase D: scripts/regenerar.sh --modelos"
    exit 0
fi

# Bloque A, C y D (ETAPA por defecto "folds" en 09/10; 11 y 12 sin etapas).
correr 09_modelos_trayectoria
correr 10_modelos_entrada_permanencia
correr 11_experimento_no_respuesta
correr 12_contribucion_predictores
GRADIENTE_ETAPAS='["evaluacion","banda","mecanismo","resumen"]' \
    correr 11b_gradiente_imputados "(evaluacion, banda, mecanismo, resumen)"

# Bloque A': grilla, folds y banda de cada técnica, después la evaluación.
TECNICAS_09B='["arbol_decision","knn","random_forest","xgboost","perceptron","gb_cuantilico","gb_decaimiento","lineal_regularizado","ebm"]'
BLOQUE_A2_TECNICAS="$TECNICAS_09B" BLOQUE_A2_ETAPAS='["grilla","folds","banda"]' \
    correr 09b_otras_tecnicas "(grilla, folds, banda)"
BLOQUE_A2_TECNICAS='["knn"]' BLOQUE_A2_ETAPAS='["sensibilidad_knn"]' \
    correr 09b_otras_tecnicas "(sensibilidad_knn)"
BLOQUE_A2_TECNICAS="$TECNICAS_09B" BLOQUE_A2_ETAPAS='["evaluacion"]' \
    correr 09b_otras_tecnicas "(evaluacion)"

# Bloque A' reducido.
ARBOL_RF_ETAPAS='["control_k3","rf_semillas","banda_rf_k5","grilla_arbol","grilla_arbol_profunda","folds_arbol","costo_rf_sin_tope","rf_sin_tope","lineal_todos","fuerzas_lineal","grilla_rf_hoja"]' \
    correr 09c_arbol_random_forest "(todas las etapas)"
correr 13_comparacion_tecnicas
BLOQUE_B_ETAPAS='["universo","curva","sensibilidad_hiper","final_u1","evaluacion"]' \
    correr 13b_universo_curva_aprendizaje "(universo, curva, sensibilidad, final U1, evaluacion)"
correr 13c_shap_perfiles

echo "Pipeline completo (01 a 13c). El holdout sigue cerrado."
