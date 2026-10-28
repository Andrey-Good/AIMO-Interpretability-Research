# exp 23: the exp-22 road (select22.py null + fnull) on Qwen organizer-style labels, one threshold per call
T=$1; O=23-qwen-labels/org$T; mkdir -p $O
PY="A:/Dev/AIMO-Interpretability-Challenge-2026/.venv/Scripts/python.exe -X utf8"
A=( 'A:\Datasets\AIMO\lastlayer\qwen-tab' "A:\Datasets\AIMO\lastlayer\labels-org\labels-qwen-org$T.csv" 19-qwen-wave1 20-qwen-wave2/beyond20.json $O )
export AIMO_POS=nr
$PY code/select22.py "${A[@]}" null 0 51 50 > $O/null.log 2>&1
$PY code/select22.py "${A[@]}" merge 50 > $O/merge.log 2>&1
$PY code/select22.py "${A[@]}" fnull 0 31 30 > $O/fnull.log 2>&1
$PY code/select22.py "${A[@]}" fmerge > $O/fmerge.log 2>&1
echo "org $T done"
