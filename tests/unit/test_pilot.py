"""Synthetic count fixtures and a synthetic acquisition scope test."""

import gzip
from unittest.mock import MagicMock

import pytest

from spacebio_ai.ingestion.pilot import fetch, selection
from spacebio_ai.ingestion.registry import bulk, single


def test_scope(monkeypatch):
    records = []
    for acc in (918, 922, 924):
        for i in range(8):
            for suffix in ("matrix.mtx", "features.tsv", "barcodes.tsv"):
                records.append(
                    {
                        "accession": f"OSD-{acc}",
                        "file_name": f"fake{acc}_{i}_{suffix}.gz",
                        "format": suffix.split(".")[1],
                        "download_url": "https://ftp.ncbi.nlm.nih.gov/synthetic",
                        "size_bytes": 1,
                    }
                )
    for acc in (47, 137, 242, 245):
        records.append(
            {
                "accession": f"OSD-{acc}",
                "file_name": f"GLDS-{acc}_rna_seq_STAR_Unnormalized_Counts_GLbulkRNAseq.csv",
                "format": "csv",
                "download_url": "https://osdr.nasa.gov/synthetic",
                "size_bytes": 1,
            }
        )
    records[0]["size_bytes"] = 229089160 - 75
    monkeypatch.setattr("spacebio_ai.ingestion.pilot.read", lambda _: records)
    rows = selection()
    assert sum(r["format"] == "mtx" for r in rows) == 24
    assert sum(r["format"] == "csv" for r in rows) == 4
    records.pop()
    with pytest.raises(ValueError, match="scope changed"):
        selection()


def test_duplicate_columns(tmp_path):
    path = tmp_path / "bulk.csv"
    path.write_text(",a,a\ngene,1,2\n")
    with pytest.raises(ValueError, match="duplicate"):
        bulk(path, ["a", "b"])


@pytest.mark.parametrize("entry", ["1 1 2", "2 1 2", "1 1 -2"])
def test_coordinates(tmp_path, entry):
    ids = tmp_path / "ids.gz"
    ids.write_bytes(gzip.compress(b"test\n"))
    matrix = tmp_path / "counts.gz"
    matrix.write_bytes(
        gzip.compress(
            f"%%MatrixMarket matrix coordinate integer general\n1 1 1\n{entry}\n".encode()
        )
    )
    if entry == "1 1 2":
        assert single(matrix, ids, ids)[:3] == (1, 1, 1)
    else:
        with pytest.raises(ValueError, match="coordinate"):
            single(matrix, ids, ids)


def test_oversize_not_published(tmp_path):
    session = MagicMock()
    session.get.return_value.__enter__.return_value.iter_content.return_value = [
        b"long"
    ]
    path = tmp_path / "test.csv"
    with pytest.raises(ValueError, match="Oversized"):
        fetch(session, {"size_bytes": "2", "download_url": "https://example.org"}, path)
    assert not path.exists()
