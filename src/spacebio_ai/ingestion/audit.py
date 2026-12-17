"""Build study, sample and file inventories without fetching expression data."""

import argparse
import csv
import gzip
import io
import logging
import re
import zipfile
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from .client import AuditError, Client, parse_nasa

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE295nnn/GSE295428/"
SOFT = GEO + "soft/GSE295428_family.soft.gz"
ARCHIVE = GEO + "suppl/GSE295428_RAW.tar"
NASA = "https://osdr.nasa.gov"
API = "https://visualization.osdr.nasa.gov/biodata/api/v2/dataset/"
PAPER = "PMID:41644562"


class Sample(BaseModel):
    sample_id: str = Field(pattern=r"^GSM\d+$")
    srx: str = Field(pattern=r"^SRX\d+$")
    tissue: str = Field(min_length=1)
    age: str
    treatment: str = Field(pattern="^(spaceflight|control|unknown)$")
    batch: str
    strain: str
    sex: str
    links: list[str] = Field(min_length=1)


def parse_geo(data):
    blocks = gzip.decompress(data).decode().split("^SAMPLE = ")
    if "^SERIES = GSE295428" not in blocks[0] or len(blocks) == 1:
        raise AuditError("Unexpected GEO series")
    samples = {}
    for block in blocks[1:]:
        gsm = block.splitlines()[0].strip()
        attrs = {
            k.lower(): v.strip()
            for k, v in re.findall(
                r"!Sample_characteristics_ch1 = ([^:\n]+): (.*)", block
            )
        }
        ids = re.findall(r"term=(SRX\d+)", block)
        if gsm in samples or len(ids) != 1:
            raise AuditError(f"Ambiguous sample {gsm}")
        links = [
            u.strip().replace("ftp:", "https:")
            for u in re.findall(r"!Sample_supplementary_file_\d+ = (.*)", block)
        ]
        if any(
            not u.startswith("https://ftp.ncbi.nlm.nih.gov/geo/samples/") for u in links
        ):
            raise AuditError("Unexpected GEO link")
        samples[gsm] = Sample(sample_id=gsm, srx=ids[0], links=links, **attrs)
    return samples


def isa(data, acc):
    with zipfile.ZipFile(io.BytesIO(data)) as z:

        def table(name):
            if z.getinfo(name).file_size > 8_000_000:
                raise AuditError("Oversized ISA member")
            return list(
                csv.reader(
                    io.StringIO(z.read(name).decode("utf-8-sig")), delimiter="\t"
                )
            )

        (assay,) = [n for n in z.namelist() if "_transcription-profiling_" in n]
        hdr, *records = table(assay)
        ids = {r[hdr.index("Sample Name")] for r in records if r}
        header, *rows = table(f"s_{acc}.txt")
        age = header.index(
            "Factor Value[Age]"
            if "Factor Value[Age]" in header
            else "Characteristics[Age at Launch]"
        )
        result = []
        for row in rows:
            if not row:
                continue
            d = dict(zip(header, row))
            if d["Sample Name"] in ids:
                d["age"] = row[age]
                d["age_unit"] = row[age + 1]
                result.append(d)
        if len(result) != len(ids) or not result:
            raise AuditError(f"{acc} assay linkage failed")
        pubs = []
        for r in table("i_Investigation.txt"):
            if r and r[0] in {"Study PubMed ID", "Study Publication DOI"}:
                prefix = "PMID:" if "PubMed" in r[0] else "DOI:"
                pubs.extend(prefix + val for val in r[1:] if val)
        return result, " | ".join(pubs)


def entry(acc, url, source, kind, size="", status="listed", gsm="", category=""):
    name = url.split("file=")[-1].split("/")[-1]
    suffix = Path(name).suffixes
    compression = {".gz": "gzip", ".zip": "zip"}.get(suffix[-1] if suffix else "", "")
    fmt = Path(name.removesuffix(".gz")).suffix.lstrip(".")
    return {
        "accession": acc,
        "sample_id": gsm,
        "file_name": name,
        "format": fmt,
        "compression": compression or "none/unspecified",
        "classification": kind,
        "category": category,
        "size_bytes": size,
        "availability": status,
        "download_url": url,
        "source_url": source,
    }


def classify(f):
    name = f.file_name.lower()
    if "metadata" in f.category.lower():
        return "metadata"
    if "md5" in name:
        return "checksum"
    if "multiqc" in name or "fastqc" in name:
        return "QC"
    if "counts" in name and name.endswith(".csv"):
        return "processed counts"
    if "processed" in f.category.lower():
        return "processed"
    if "raw sequence" in f.subcategory.lower() or name.endswith(
        (".fastq.gz", ".fq.gz")
    ):
        return "raw reads"
    return "unresolved"


def check_mapping(sample, row, srxs):
    expected = {"Ground Control": "control", "Space Flight": "spaceflight"}
    if (
        sample.sample_id != row["Sample Name"]
        or sample.srx not in srxs
        or sample.age != row["age"]
        or sample.treatment != expected.get(row["Factor Value[Spaceflight]"])
        or sample.tissue == "unknown"
    ):
        raise AuditError(f"NASA/GEO conflict for {sample.sample_id}")


def run(c, cfg, sizes):
    geo = parse_geo(c.get(SOFT))
    manifest = []
    inventory = []
    samples = []
    mapped = {}
    animals = {}
    for n in cfg["atlas"] + cfg["external"]:
        acc = f"OSD-{n}"
        detail = API + acc + "/"
        listing = NASA + f"/osdr/data/osd/files/{n}"
        study, files = parse_nasa(acc, c.get(detail), c.get(listing))
        atlas = n in cfg["atlas"]
        for f in files:
            item = entry(
                acc,
                NASA + f.remote_url,
                listing,
                classify(f),
                f.file_size,
                "listed" if f.visible and not f.restricted else "restricted/hidden",
                category=f.category + " / " + f.subcategory,
            )
            item["file_name"] = f.file_name
            manifest.append(item)
        (meta,) = [
            f
            for f in files
            if f.file_name.endswith("ISA.zip")
            and f.category == "Study Metadata Files"
            and f.visible
            and not f.restricted
            and f.file_size < 1000000
        ]
        url = NASA + meta.remote_url
        raw = c.get(url)
        if len(raw) != meta.file_size:
            raise AuditError(f"{acc} metadata size mismatch")
        rows, publication = isa(raw, acc)
        srxs = set(re.findall(r"SRX\d+", " ".join(f.file_name for f in files)))
        common = {
            "accession": acc,
            "title": study.title,
            "mission": study.mission["name"],
            "project": study.project,
            "modality": "single-cell RNA sequencing"
            if atlas
            else "bulk RNA sequencing",
            "publication": PAPER if atlas else publication,
        }
        for row in rows:
            gsm = row["Sample Name"]
            animal = row["Source Name"]
            condition = row["Factor Value[Spaceflight]"]
            if atlas:
                s = geo[gsm]
                check_mapping(s, row, srxs)
                identity = (condition, row["age"])
                if (
                    not animal
                    or animals.setdefault(animal, identity) != identity
                    or gsm in mapped
                ):
                    raise AuditError(f"Conflicting identity {gsm}")
                mapped[gsm] = n
            samples.append(
                dict(
                    **common,
                    sample_id=gsm,
                    animal_id=animal,
                    tissue=row["Characteristics[Material Type]"],
                    cell_type=(
                        "non-myeloid"
                        if n in (930, 931, 932)
                        else "myeloid"
                        if n in (927, 928, 929)
                        else "skeletal stem cells"
                        if n == 933
                        else ""
                    ),
                    condition=condition,
                    control_type=condition if "Control" in condition else "",
                    age=row["age"],
                    age_unit=row["age_unit"],
                    sex=row["Characteristics[Sex]"],
                    strain=row["Characteristics[Strain]"],
                    technical_batch=s.batch if atlas else "",
                    srx=s.srx if atlas else "",
                    source_url=url,
                )
            )

        def count(label, rows=rows):
            return len(
                {
                    r["Source Name"]
                    for r in rows
                    if r["Factor Value[Spaceflight]"] == label
                }
            )

        inventory.append(
            dict(
                **common,
                tissue=" | ".join(
                    sorted({r["Characteristics[Material Type]"] for r in rows})
                ),
                samples=len(rows),
                flight_sources=count("Space Flight"),
                ground_sources=count("Ground Control"),
                files=len(files),
                raw_sequence_bytes=sum(
                    f.file_size for f in files if classify(f) == "raw reads"
                ),
                source_url=detail,
                file_source=listing,
            )
        )
    for gsm, s in geo.items():
        n = mapped.get(gsm)
        for link in s.links:
            measure = sizes and n in cfg["priority"]
            size = int(c.get(link, head=True)) if measure else ""
            manifest.append(
                entry(
                    f"OSD-{n}" if n else "GSE295428",
                    link,
                    SOFT,
                    "processed matrix" if ".mtx." in link else "processed annotation",
                    size,
                    "HEAD verified" if measure else "listed",
                    gsm,
                )
            )
    manifest.append(
        entry(
            "GSE295428",
            ARCHIVE,
            GEO + "suppl/",
            "series archive",
            int(c.get(ARCHIVE, head=True)),
            "HEAD verified",
        )
    )
    manifest.append(
        entry(
            "GSE295428", SOFT, GEO + "soft/", "metadata", len(c.get(SOFT)), "retrieved"
        )
    )
    for name, records in {
        "dataset_inventory": inventory,
        "sample_metadata": samples,
        "file_manifest": manifest,
        "geo_samples": [s.model_dump(exclude={"links"}) for s in geo.values()],
        "sources": list(c.sources.values()),
    }.items():
        path = Path("reports") / (name + ".csv")
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    print(
        f"{len(inventory)} studies, {len(samples)} assay samples, {len(animals)} atlas sources, {len(manifest)} files"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument(
        "--sizes", action="store_true", help="Check priority GEO file sizes using HEAD"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = yaml.safe_load(Path("configs/datasets.yaml").read_text())
    run(Client(cfg["timeout"], cfg["retries"], refresh=args.refresh), cfg, args.sizes)
