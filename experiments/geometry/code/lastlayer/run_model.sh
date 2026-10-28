#!/usr/bin/env bash
# Waves 0-1 (exp 19) for one more model whose last layer is under A:\Datasets\AIMO\lastlayer\<model> (extract_last.py + pull):
# projection (project_last.py), logits (lmhead.py must have run), token types, g*.npz (to_geom.py), all DeepSeek feature
# scripts (run_wave1.sh), extra19.py, then the wave-1 screen and models against the model's labels.
# usage: run_model.sh <model> <tokenizer.json> <plus_one 0|1> <labels.csv> <org.csv> <out_dir> [prep|features|all]
#   prep (one process, mostly GPU / disk) can run beside other jobs; features uses 6 CPU workers (the 6-worker rule)
M=$1; TOK=$2; PLUS=$3; LAB=$4; ORG=$5; OUT=$6; STAGE=${7:-all}
B='A:\Datasets\AIMO\lastlayer'; GOLD='C:\Dev\AIMO-Interpretability-Challenge-2026\.runtime\gold-answers-20261019\gold_answers_209.json'
PY="C:/Dev/AIMO-Interpretability-Challenge-2026/.venv/Scripts/python.exe -X utf8"
C="$(dirname "$0")"; mkdir -p "$(cygpath -u "$OUT")" "$(cygpath -u "$B\\$M-geom")"
step() { echo "=== $(date +%H:%M:%S) $1"; }
if [ "$STAGE" != features ]; then
step projection;  LL_HOME="$B" LL_PROJ_MODELS=$M $PY "$C/project_last.py" || exit 1
step index;       $PY -c "import glob,os,json; t=sorted(os.path.basename(f)[:-4] for f in glob.glob(r'$B\\$M-proj\\*.npz') if not f.endswith('aux.npz')); json.dump([{'i':i,'task_id':x} for i,x in enumerate(t)], open(r'$B\\$M-geom\\index.json','w')); print(len(t))"
step logits;      $PY "$C/logits_last.py" run "$B\\$M" "$B\\$M-lmhead" "$B\\$M-geom\\index.json" "$B\\$M-logits" $PLUS "$TOK" "$B\\texts.json" || exit 1
step types;       AIMO_TOK_JSON="$TOK" $PY "$C/../../../logits/code/toktypes.py" "$B\\$M-types6.npy" | head -1
step to_geom;     $PY "$C/to_geom.py" "$B\\$M" "$B\\$M-proj" "$TOK" "$B\\$M-geom" "$B\\$M-logits" || exit 1
fi
[ "$STAGE" = prep ] && { step "PREP DONE"; exit 0; }
step "wave1, with extra19 beside it (one process)"
if [ -f "$(cygpath -u "$B\\$M-tab\\fx_R.csv")" ]; then echo "extra19 already there"; else
    AIMO_TOK_JSON="$TOK" AIMO_T6="$B\\$M-types6.npy" AIMO_INDEX="$B\\$M-geom\\index.json" OMP_NUM_THREADS=2 \
    $PY "$C/extra19.py" "$B\\$M-geom" "$B\\$M" "$B\\$M-logits" "$B\\$M-proj" "$GOLD" "$B\\$M-tab" > "$OUT\\extra19.log" 2>&1 &
fi
bash "$C/run_wave1.sh" $M "$TOK" "$GOLD"
wait; step "wave1 and extra19 done"
step sanity;      $PY "$C/../sanity19.py" "$B\\$M-tab" "$B\\$M-geom" "$B\\$M-logits" "$OUT\\sanity19.json" > /dev/null
step screen;      $PY "$C/../screen19.py" "$B\\$M-tab" "$LAB" "$ORG" "$OUT\\screen19" 2000 > "$OUT\\screen19.log" 2>&1
step models;      JOBS=6 $PY "$C/../models19.py" "$B\\$M-tab" "$LAB" "$OUT\\models19.json" 20 > "$OUT\\models19.log" 2>&1
step DONE
