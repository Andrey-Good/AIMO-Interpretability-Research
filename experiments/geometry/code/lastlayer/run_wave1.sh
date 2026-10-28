#!/usr/bin/env bash
# Wave 1 (exp 19): every DeepSeek feature table for another model, from its g*.npz (to_geom.py) and t*.npz (logits), with the
# same code (env overrides: index, tokenizer, token types, last layer only, final-answer fallback). extra19.py runs separately (GPU).
# usage: run_wave1.sh <model> <tokenizer.json> <gold.json>      (data under A:\Datasets\AIMO\lastlayer\<model>-*)
M=$1; TOK=$2; GOLD=$3
B='A:\Datasets\AIMO\lastlayer'
G="$B\\$M-geom"; T="$B\\$M-logits"; O="$B\\$M-tab"
mkdir -p "$(cygpath -u "$O")"
export AIMO_INDEX="$G\\index.json" AIMO_T6="$B\\$M-types6.npy" AIMO_TOK_JSON="$TOK" AIMO_LAYERS=36 AIMO_FINAL_FALLBACK=1
export JOBS=6 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="C:/Dev/AIMO-Interpretability-Challenge-2026/.venv/Scripts/python.exe -X utf8"
C="$(dirname "$0")/.."
run() { echo "=== $(date +%H:%M:%S) $*"; $PY "$@" || echo "FAILED: $*"; }
run "$C/build_table.py" "$G" "$O\\f209" --workers 6 --shuffle-seeds 1
run "$C/new_feats04.py" "$G" "$O\\f04.csv"
run "$C/shape05.py" "$G" "$O\\f05"
run "$C/text_units07.py" "$G" "$O\\f07.csv"
run "$C/feats08.py" "$G" "$T" "$O\\f08.csv"
run "$C/feats10.py" "$G" "$T" "$O\\f10.csv" "$O\\axes10.json"
run "$C/junk12.py" "$G" "$O\\f12.csv"
run "$C/mathop12.py" "$G" "$O\\f12b.csv"
run "$C/answer13.py" "$G" "$T" "$O\\f13.csv"
run "$C/clusters14.py" "$G" "$O\\f13.csv" "$O\\f14_L36.csv" 36 2 0 p8,p32,p256,st
run "$C/clusters14.py" "$G" "$O\\f13.csv" "$O\\f14_sent.csv" 36 2 0 sent
run "$C/static14.py" "$G" "$O\\f14_static.csv"
run "$C/graph14.py" "$G" "$O\\f13.csv" "$O\\f14_graph.csv" "$O\\modes12.json"
run "$C/split16.py" "$G" "$O\\f16.csv"
run "$C/noopwidth16.py" "$G" "$O\\f16_noop.csv"
echo "=== $(date +%H:%M:%S) WAVE1 DONE"
