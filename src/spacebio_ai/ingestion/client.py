import hashlib
import logging
from datetime import UTC, datetime
from pathlib import Path

import requests
from pydantic import BaseModel, Field
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class AuditError(RuntimeError):
    """Metadata could not be retrieved or validated."""


class Study(BaseModel):
    accession: str = Field(pattern=r"^OSD-\d+$")
    title: str = Field(alias="study title", min_length=1)
    mission: dict
    project: str = Field(alias="project identifier")
    modality: str | list[str] = Field(alias="study assay technology type")


class File(BaseModel):
    file_name: str = Field(min_length=1)
    file_size: int = Field(ge=0)
    remote_url: str = Field(pattern=r"^/")
    restricted: bool
    visible: bool
    category: str
    subcategory: str


class Client:
    def __init__(
        self, timeout=30, retries=2, cache=Path(".cache/audit"), refresh=False
    ):
        self.timeout = timeout
        self.refresh = refresh
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=retries,
                    backoff_factor=0.6,
                    status_forcelist=[429, 500, 502, 503, 504],
                    respect_retry_after_header=False,
                )
            ),
        )
        self.sources = {}

    def get(self, url, head=False):
        method = "HEAD" if head else "GET"
        path = self.cache / hashlib.sha256((method + url).encode()).hexdigest()
        if self.refresh or not path.exists():
            logging.getLogger(__name__).info("%s %s", method, url)
            try:
                with self.session.request(
                    method,
                    url,
                    timeout=(8, self.timeout),
                    stream=True,
                    allow_redirects=True,
                ) as r:
                    r.raise_for_status()
                    if head:
                        data = str(int(r.headers["Content-Length"])).encode()
                    else:
                        buf = bytearray()
                        for block in r.iter_content(65536):
                            buf.extend(block)
                            if len(buf) > 16_000_000:
                                raise AuditError(f"Metadata exceeds limit at {url}")
                        data = bytes(buf)
            except (requests.RequestException, KeyError, ValueError) as exc:
                raise AuditError(f"{method} {url}: {exc}") from exc
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        data = path.read_bytes()
        self.sources[url] = {
            "url": url,
            "method": method,
            "retrieved_utc": datetime.fromtimestamp(
                path.stat().st_mtime, UTC
            ).isoformat(),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        return data


def parse_nasa(accession, detail, listing):
    import json

    try:
        meta = json.loads(detail)[accession]["metadata"]
        study = Study.model_validate(meta)
        group = json.loads(listing)["studies"][accession]
        files = [File.model_validate(f) for f in group["study_files"]]
        if (
            study.accession != accession
            or len(files) != group["file_count"]
            or not files
        ):
            raise ValueError("Accession mismatch or incomplete file list")
        return study, files
    except (ValueError, KeyError, TypeError) as exc:
        raise AuditError(f"{accession}: {exc}") from exc
