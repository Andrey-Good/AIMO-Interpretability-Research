"""Import verified, complete EOS H5 cases from a private Kaggle output ZIP.

Only accepted EOS cases are copied into the ignored local corpus. ZIP paths are
never used as filesystem destinations, and existing cases are not overwritten.
"""

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

from build_local_eos_corpus import LONG, ROOT, completed_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("zip_path", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data/eos-corpus")
    args = parser.parse_args()
    accepted = {
        row["case_id"]
        for row in json.loads(
            (LONG / "experiments/long-retry-32768-20260920-q04/artifacts/remainingcoverage.json").read_text()
        )["records"]
        if row["coverage"] == "valid_eos"
    }
    out = args.out.resolve()
    cases = out / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    temporary = out / ".ingest-current.h5"
    counts = {"h5_in_zip": 0, "added": 0, "already_local": 0, "other_or_partial": 0, "invalid": 0}
    if temporary.exists():
        raise RuntimeError(f"Temporary file already exists: {temporary}")
    try:
        with zipfile.ZipFile(args.zip_path) as archive:
            for member in archive.infolist():
                if member.is_dir() or not member.filename.lower().endswith(".h5"):
                    continue
                counts["h5_in_zip"] += 1
                with archive.open(member) as src, temporary.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                try:
                    manifest = completed_manifest(temporary)
                except (OSError, ValueError, KeyError):
                    counts["invalid"] += 1
                    continue
                case_id = manifest.get("case_id")
                if case_id not in accepted or manifest.get("stop_reason") != "eos":
                    counts["other_or_partial"] += 1
                    continue
                target = cases / (case_id.replace(":", "__") + ".h5")
                if target.exists():
                    existing = completed_manifest(target)
                    if existing.get("case_id") != case_id or existing.get("stop_reason") != "eos":
                        raise ValueError(f"Conflicting existing case: {target}")
                    counts["already_local"] += 1
                    continue
                temporary.replace(target)
                counts["added"] += 1
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
