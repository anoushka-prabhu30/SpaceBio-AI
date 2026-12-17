# SpaceBio AI

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB) ![Node.js 24](https://img.shields.io/badge/Node.js-24-43853D) [![MIT software license](https://img.shields.io/badge/software-MIT-146C60)](LICENSE.md) ![Research only](https://img.shields.io/badge/use-research_only-674098)

**Can a model trained on mouse liver RNA from one spaceflight mission recognize flight exposure on another?** SpaceBio AI pairs a cross-mission benchmark with a single-cell atlas. It lets researchers examine which predictions failed, which pathways contributed to each score and how much evidence comes from independent animals.

**Anoushka Prabhu · Johns Hopkins University**

[Quick start](#quick-start) · [Results](#what-transferred-between-missions) · [Dataset guide](docs/DATASETS.md) · [API and tests](#api-and-tests)

## Explore the research viewer

| Study design | Searchable glossary |
|---|---|
| [![Methodology page explaining animal-level summaries and mission splits](docs/screenshots/methods.png)](docs/screenshots/methods.png) | [![Glossary page defining transcriptomics and machine learning terms](docs/screenshots/glossary.png)](docs/screenshots/glossary.png) |

These are captures of the running React application using the synthetic preview. The preview provides the methodology, glossary and a one-row API fixture. The full research workspace additionally supports the following analyses.

- **Atlas** — Compare barcode projections, quality controls and animal-level summaries across three tissues.
- **Prediction audit** — Compare held-out missions, examine calibration and reconstruct frozen decision scores with linear contributions and SHAP.
- **Biological interpretation** — Explore gene membership, immune pathways and overlap networks. Shared genes can contribute to multiple pathway scores.

## Quick start

Use Python 3.11, [uv](https://docs.astral.sh/uv/), Node.js 24 and npm. From the repository root on Linux or WSL, run

```bash
uv sync --locked --python 3.11
(cd frontend && npm ci --ignore-scripts && npm run build)
uv run --no-sync python -m scripts.preview
```

Open the [glossary](http://127.0.0.1:8792/glossary) or [methodology](http://127.0.0.1:8792/methods). Stop with Ctrl+C. No Docker, biological downloads or model weights are needed. Data-dependent pages require separate processed catalogs and can show missing-data errors in preview mode.

## What transferred between missions?

The primary model used mission-balanced pathway features and L2 logistic regression. Each development split held out one of RR-1, RR-3 and RR-6. Training folds determined preprocessing and feature selection. The benchmark used 57 provisional liver sources. RR-9 served as a stress test. STS-135 was assessed once after the model and decision threshold were frozen.

| Evaluation | Recorded result | Interpretation |
|---|---|---|
| Development missions | Macro AUROC **0.730**, pooled AUROC **0.480**, macro balanced accuracy **0.722** | Within-mission ranking can look better than comparison across missions. |
| RR-6 | **19 of 19 ground controls** called flight | The fixed threshold failed for every control on this mission. |
| STS-135 | **4 of 4 correct**, two per class | With only two observations per class, the exact 95% interval for each of sensitivity and specificity spans roughly 16–100% under independent Bernoulli sampling. |

The separate RR-8 atlas retained 52,996 barcodes across 24 tissue libraries from **eight mice**. Counts were aggregated within animal and tissue for pseudobulk comparisons. Pairing across tissues matters because each mouse contributes several libraries.

These are historical research results. Mission, strain, handling, control design and processing can confound exposure. The model is uncalibrated across missions. Attribution describes model behavior and cannot establish a causal effect of microgravity. No clinical or operational use.

## Architecture

```mermaid
flowchart LR
  A[NASA OSDR and NCBI GEO] --> B[Metadata and count QC]
  B --> C[Animal-level atlas]
  B --> D[Held-mission evaluation]
  D --> E[Frozen explanations]
  C --> F[Local Parquet catalogs]
  E --> F
  F --> G[DuckDB and FastAPI]
  S[Synthetic preview fixture] --> G
  G --> H[React research viewer]
  G --> I[OpenAPI]
```

| Layer | Languages and tools |
|---|---|
| Research | Python, AnnData, pandas, NumPy, SciPy, scikit-learn, SHAP, NetworkX, MLflow |
| Data and API | SQL, DuckDB, Parquet, FastAPI, Pydantic |
| Interface | TypeScript, React, JavaScript, HTML, CSS, Plotly, Three.js, Vite |
| Verification | Shell, pytest, Ruff, Vitest, Playwright |

## API and tests

With the preview running, visit [interactive API docs](http://127.0.0.1:8792/api/docs) or query the read-only service.

```bash
curl -fsS http://127.0.0.1:8792/api/health
curl -fsS http://127.0.0.1:8792/api/datasets
```

The dataset endpoint returns a synthetic accession named `SYNTHETIC-CI`. To check the software after the build, run

```bash
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q tests/unit
(cd frontend && npm run lint && npm test)
uv run --no-sync playwright install chromium --only-shell
uv run --no-sync python scripts/ci_smoke.py
```

The browser check uses a temporary catalog on loopback port 8795. Linux systems also need Chromium system libraries.

## Data, credit and citation

The [dataset guide](docs/DATASETS.md) lists the eight NASA accessions, the GEO series and retrieval checks. This source release excludes scientific records, fitted models, historical manifests and container images. Exact replay of the private experiments needs additional reviewed inputs.

Suggested citation — Prabhu, Anoushka (2026). *SpaceBio AI: Cross-mission learning and single-cell analysis of mouse spaceflight transcriptomics* [Computer software]. Cite the commit used and the original studies separately.

Thanks to the contributing investigators, [NASA Open Science Data Repository](https://osdr.nasa.gov/), [NCBI GEO](https://www.ncbi.nlm.nih.gov/geo/), Reactome, Ensembl, MGI and UniProt. This independent project implies no institutional endorsement.

[MIT](LICENSE.md) covers original software and documentation. Third-party scientific data and dependencies retain their [own terms](NOTICE.md).
