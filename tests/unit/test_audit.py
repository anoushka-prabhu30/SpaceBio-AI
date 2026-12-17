"""All test payloads are synthetic, using real endpoint conventions."""

import gzip
import json
from unittest.mock import MagicMock

import pytest
import requests
from pydantic import ValidationError

from spacebio_ai.ingestion.audit import check_mapping, parse_geo
from spacebio_ai.ingestion.client import AuditError, Client, parse_nasa


def nasa(size=1, count=1):
    detail = {
        "OSD-1": {
            "metadata": {
                "accession": "OSD-1",
                "study title": "Synthetic",
                "project identifier": "Test",
                "mission": {"name": "Test"},
                "study assay technology type": "test",
            }
        }
    }
    listing = {
        "studies": {
            "OSD-1": {
                "file_count": count,
                "study_files": [
                    {
                        "file_name": "fake.csv",
                        "remote_url": "/fake.csv",
                        "file_size": size,
                        "restricted": False,
                        "visible": True,
                        "category": "test",
                        "subcategory": "",
                    }
                ],
            }
        }
    }
    return parse_nasa("OSD-1", json.dumps(detail), json.dumps(listing))


def test_parser():
    study, files = nasa()
    assert study.title == "Synthetic" and files[0].file_size == 1


@pytest.mark.parametrize("size,count", [(-1, 1), (1, 2)])
def test_invalid_listing(size, count):
    with pytest.raises(AuditError):
        nasa(size, count)


def geo(treatment):
    return gzip.compress(
        f"""^SERIES = GSE295428
^SAMPLE = GSM1
!Sample_characteristics_ch1 = tissue: fake
!Sample_characteristics_ch1 = treatment: {treatment}
!Sample_characteristics_ch1 = age: 3
!Sample_characteristics_ch1 = batch: A
!Sample_characteristics_ch1 = sex: female
!Sample_characteristics_ch1 = strain: fake
!Sample_relation = SRA: fake?term=SRX1
!Sample_supplementary_file_1 = https://ftp.ncbi.nlm.nih.gov/geo/samples/fake
""".encode()
    )


def test_unknown_is_never_ground():
    row = {
        "Sample Name": "GSM1",
        "age": "3",
        "Factor Value[Spaceflight]": "Ground Control",
    }
    check_mapping(parse_geo(geo("control"))["GSM1"], row, {"SRX1"})
    with pytest.raises(AuditError):
        check_mapping(parse_geo(geo("unknown"))["GSM1"], row, {"SRX1"})
    with pytest.raises(ValidationError):
        parse_geo(geo("invalid"))


def test_cache_and_errors(tmp_path):
    c = Client(cache=tmp_path)
    assert c.session.get_adapter("https://").max_retries.total == 2
    c.session.request = MagicMock()
    c.session.request.return_value.__enter__.return_value.iter_content.return_value = [
        b"fake"
    ]
    assert c.get("https://example.org") == c.get("https://example.org") == b"fake"
    c.session.request.assert_called_once()
    c.session.request.side_effect = requests.Timeout()
    with pytest.raises(AuditError):
        c.get("https://example.org/failure")
