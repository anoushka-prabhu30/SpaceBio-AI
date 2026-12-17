import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path("artifacts/phase4")
TABLE = Path("reports/tables/phase4")
FIG = Path("reports/figures/phase4")


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def start() -> dict:
    inputs = {}
    for line in Path("reports/phase4_protocol.sha256").read_text().splitlines():
        value, name = line.split(maxsplit=1)
        if digest(Path(name)) != value:
            raise ValueError(f"Protocol drift {name}")
        inputs[name] = value
    ROOT.mkdir(parents=True, exist_ok=True)
    TABLE.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path("configs/experiments.yaml").read_text())
    rev = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "experiment": "phase4-" + inputs["reports/phase4_protocol.md"][:12],
        "started": datetime.now(UTC).isoformat(),
        "git": rev.stdout.strip() or None,
        "python": platform.python_version(),
        "inputs": inputs,
        "code": {
            str(p): digest(p) for p in [*Path("src").rglob("*.py"), Path("uv.lock")]
        },
        "config": config,
        "models": yaml.safe_load(Path("configs/models.yaml").read_text()),
    }


def save(info: dict) -> None:
    (TABLE / "experiment.json").write_text(json.dumps(info, indent=2, sort_keys=True))
