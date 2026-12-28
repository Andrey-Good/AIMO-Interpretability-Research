for V in D6 D3 C; do TARGET=cond "python" gru.py $V digit 3 "$AIMO_DATA/runtime/v2-runs-20261021/labels_final.json"; done
TARGET=p "python" gru.py B digit 3 "$AIMO_DATA/runtime/v2-runs-20261021/labels_final.json"
