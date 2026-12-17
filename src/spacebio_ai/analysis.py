"""Run a single analysis stage from the repository root."""

import importlib
import logging
import os
import resource
import sys
import time
from pathlib import Path


def main() -> None:
    os.environ.setdefault("NUMBA_CPU_NAME", "generic")
    os.environ.setdefault("MPLCONFIGDIR", ".cache/mpl")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    stage = sys.argv[1]
    start = time.monotonic()
    module = {
        "sensitivity": "preprocessing.sensitivity",
        "atlas": "preprocessing.atlas",
        "liver": "preprocessing.liver",
        "embed": "visualization.embed",
        "plots": "visualization.plots",
        "splits": "evaluation.splits",
    }[stage]
    importlib.import_module("spacebio_ai." + module).run()
    record = f"{stage},{time.monotonic() - start:.2f},{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f}\n"
    Path(f"reports/tables/resources_{stage}.csv").write_text(
        "stage,seconds,peak_MiB\n" + record
    )


if __name__ == "__main__":
    main()
