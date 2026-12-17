# Obtaining the scientific inputs

The preview and unit tests are self-contained. For independent research, review [NASA OSDR terms](https://science.nasa.gov/reference/osdr-help-terms-and-conditions/), [NCBI policies](https://www.ncbi.nlm.nih.gov/home/about/policies/) and each study's permissions and citations first. Keep downloads outside version control.

| Input | Repository records | Files to select |
|---|---|---|
| RR-8 single-cell libraries | [OSD-918](https://osdr.nasa.gov/osdr/data/osd/files/918), [OSD-922](https://osdr.nasa.gov/osdr/data/osd/files/922), [OSD-924](https://osdr.nasa.gov/osdr/data/osd/files/924) | Match ISA sample records to [GSE295428](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE295428). Use GSM8947776–83, GSM8947824–31 and GSM8947848–55 respectively. For each GSM retrieve matrix.mtx.gz, barcodes.tsv.gz and features.tsv.gz. |
| Development and stress liver matrices | [OSD-47](https://osdr.nasa.gov/osdr/data/osd/files/47), [OSD-137](https://osdr.nasa.gov/osdr/data/osd/files/137), [OSD-242](https://osdr.nasa.gov/osdr/data/osd/files/242), [OSD-245](https://osdr.nasa.gov/osdr/data/osd/files/245) | Select the STAR unnormalized counts CSV for each accession. |
| Independent STS-135 check | [OSD-173](https://osdr.nasa.gov/osdr/data/osd/files/173) | Retrieve separately as described below. |

After installation, in a fresh working directory at the repository root, inspect the metadata and file sizes before requesting counts. The audit also checks candidate studies outside the selected pilot.

```bash
uv run --no-sync spacebio-ai --sizes
# Inspect reports/file_manifest.csv before continuing.
uv run --no-sync python -m spacebio_ai.ingestion.pilot
uv run --no-sync python -m spacebio_ai.ingestion.registry
```

The pilot expects 72 GEO files and four NASA CSVs totaling 229,089,160 bytes. The downloader checks selection and sizes and writes local SHA-256 values to `reports/pilot_files.csv`. Preserve that first receipt. A local digest alone cannot certify publisher identity. If upstream inputs differ, stop and reconcile versions. Use structured sample and assay records for conditions and animal identity. Never infer them from filenames.

For STS-135, use the OSD-173 file listing to download `GLDS-173_rna_seq_STAR_Unnormalized_Counts_GLbulkRNAseq.csv` and the corresponding ISA metadata. Check the count file from its directory with

```bash
echo 'aabfb7cf241259677a5a0ca32d8936e204d301f86415327572a5d3c41b500af2  GLDS-173_rna_seq_STAR_Unnormalized_Counts_GLbulkRNAseq.csv' | sha256sum -c -
```

This digest is from the research receipt. Keep the external cohort separate from training. The published summary already uses this evaluation. An independent replication needs new held-out data.

Acquisition does not recreate the full viewer. The original analysis also used reviewed annotation mappings, frozen splits, manifests, model artifacts and derived tables. Those materials are excluded. Modules that read them are provided for inspection. No download command runs in CI.
