"""Record content digests after all analysis stages finish."""

import hashlib
from pathlib import Path

paths = [
    *Path("data/processed").glob("*"),
    *Path("configs").glob("*.yaml"),
    *Path("reports").glob("*.csv"),
    *Path("reports/tables").glob("*"),
    *Path("reports/figures").glob("*.png"),
]
with Path("reports/derived.sha256").open("w") as out:
    for path in sorted(paths):
        if path.is_file():
            with path.open("rb") as f:
                out.write(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {path}\n")
