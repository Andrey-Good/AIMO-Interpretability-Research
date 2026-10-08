"""Small explicit-path IO for the method snapshot; lifecycle guard is caller-owned."""
from pathlib import Path
import hashlib
import json
OUTPUT = None

def configure_output(path):
    global OUTPUT
    OUTPUT = Path(path).resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)

def save(path, value):
    path = Path(path).resolve()
    if OUTPUT is None or not path.is_relative_to(OUTPUT):
        raise RuntimeError('Explicit private output root required')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
