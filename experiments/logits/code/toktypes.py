"""Token type per vocab id. 6 classes: 0 digit, 1 letter, 2 space, 3 punct/operator, 4 latex, 5 other. 3 classes: digit / word / other."""
import json, string, sys
import numpy as np
from tokenizers import Tokenizer

import os
TOK = os.environ.get('AIMO_TOK_JSON') or os.path.expanduser('~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-R1-0528-Qwen3-8B/snapshots/6e8885a6ff5c1dc5201574c8fd700323f23c25fa/tokenizer.json')
NAMES6 = ['digit', 'letter', 'space', 'punct', 'latex', 'other']
TO3 = np.array([0, 1, 1, 2, 2, 2])

def classify(s):
    t = s.strip()
    if t == '':
        return 2
    if t.isdigit() and t.isascii():
        return 0
    if chr(92) in t or any(c in t for c in '{}^_$'):
        return 4
    if t.isalpha():
        return 1
    if all(c in string.punctuation or c in '×÷±≤≥≠·−–—…' for c in t):
        return 3
    return 5

def build():
    tk = Tokenizer.from_file(TOK)
    n = tk.get_vocab_size(with_added_tokens=True)
    out = np.full(n + 1024, 5, np.int8)
    for i in range(n):
        out[i] = classify(tk.decode([i], skip_special_tokens=False))
    return out

if __name__ == '__main__':
    t6 = build(); np.save(sys.argv[1] if len(sys.argv) > 1 else 'types6.npy', t6)
    print({NAMES6[k]: int((t6 == k).sum()) for k in range(6)})
    tk = Tokenizer.from_file(TOK)
    for k in range(6):
        ids = np.where(t6 == k)[0][:400:40]
        print(NAMES6[k], [tk.decode([int(i)]) for i in ids])
