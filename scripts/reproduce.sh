#!/usr/bin/env bash
set -euo pipefail
export NUMBA_CPU_NAME=generic NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLCONFIGDIR=.cache/mpl
mkdir -p data/processed reports/{figures,tables}
uv run --no-sync python -m spacebio_ai.ingestion.registry
for stage in atlas sensitivity liver embed plots splits; do
    uv run --no-sync python -m spacebio_ai.analysis "$stage"
done
uv run --no-sync python scripts/checksums.py
