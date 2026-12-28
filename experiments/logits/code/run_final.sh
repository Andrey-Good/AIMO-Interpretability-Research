for T in cond p; do for V in B A D6 D3 C; do TARGET=$T "python" gru.py $V digit 3 "$AIMO_DATA/runtime/v2-runs-20261021/labels_final.json"; done; done
