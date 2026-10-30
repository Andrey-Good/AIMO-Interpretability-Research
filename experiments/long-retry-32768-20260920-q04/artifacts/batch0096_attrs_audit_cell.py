import json
from collections import Counter
from pathlib import Path
import h5py
cases = Path("/kaggle/input/notebooks/urakovandrey/aimo-long-answer-pilot-and-batch-0096/balanced-batch-0096/cases")
files = sorted(p for p in cases.glob("*.h5") if not p.name.endswith(".partial.h5"))
assert len(files) == 39
rows = []
for path in files:
    with h5py.File(path, "r") as h5:
        manifest = json.loads(h5.attrs["manifest"])
        case_id = manifest["case_id"]
        assert path.name == case_id.replace(":", "__") + ".h5"
        rows.append({"case_id": case_id, "stop_reason": manifest["stop_reason"], "generated_tokens": int(manifest["generated_tokens"]), "model": manifest["model"]["model"], "revision": manifest["model"]["revision"], "manifest_sha256": h5.attrs["manifest_sha256"]})
assert len({r["case_id"] for r in rows}) == 39
assert next(r for r in rows if r["case_id"] == "fbb3c34327d7f:v02")["stop_reason"] == "time_budget"
assert {r["model"] for r in rows} == {"deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"}
assert {r["revision"] for r in rows} == {"6e8885a6ff5c1dc5201574c8fd700323f23c25fa"}
result = {"source": "urakovandrey/aimo-long-answer-pilot-and-batch-0096", "script_version_id": 350005580, "artifact": "balanced-batch-0096/cases H5 attributes only", "rows": rows, "stop_reason_counts": dict(Counter(r["stop_reason"] for r in rows))}
Path("/kaggle/working/batch0096-attrs.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({"records": len(rows), "stop_reason_counts": result["stop_reason_counts"]}))
