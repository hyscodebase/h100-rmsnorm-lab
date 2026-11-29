"""Create a portable evidence ZIP, including frozen code and the prior comparison archive."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import runner as r


def main(snapshot=None):
    d = r.d
    pin = r.read(r.PIN)
    if not snapshot and r.read(d.ARTIFACT / "summary.json")["state"] != "closed":
        raise ValueError("Generate the closing report first")
    dest = d.ARTIFACT / "session-data.zip"
    if snapshot:
        if snapshot.resolve() == dest.resolve():
            raise ValueError("Save an interim snapshot separately from the closing ZIP")
        dest = snapshot
    with (d.ARTIFACT / "units.csv").open() as f:
        covered = {row["key"] for row in csv.DictReader(f)}
    items = {}
    for p in d.ARTIFACT.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".csv", ".md"):
            if snapshot and p.parent.name in ("records", "attempts"):
                key = p.stem if p.parent.name == "records" else p.stem.rsplit("-", 1)[0]
                if key not in covered:
                    continue
            items["results/" + p.relative_to(d.ARTIFACT).as_posix()] = p.read_bytes()
    for name in sorted(pin["manifest"].keys() | pin["controller"].keys()):
        items["pinned/" + name] = r.ev.blob(pin["revision"], name)
    items["prior-session.zip"] = r.ev.blob(
        pin["prior_publication"], "results/projection-paired/session-data.zip"
    )
    if (
        sha256(items["prior-session.zip"]).hexdigest()
        != "7e49373e1608ec70eda015c1931ae62aebe8a23c8af27147a0c4fb28658e4c4f"
    ):
        raise ValueError("Prior data archive differs from the publication")
    for name in (
        "report.py",
        "bundle.py",
        "verify_archive.py",
        "append_pdf.py",
        "terminal.py",
        "TERMINAL.md",
    ):
        items["analysis/" + name] = (d.HERE / name).read_bytes()
    pdf_name = "output/pdf/H100_RMSNorm_연구누적기록.pdf"
    portfolio = (d.ROOT / pdf_name).read_bytes()
    if not snapshot and portfolio == r.ev.blob(pin["prior_publication"], pdf_name):
        raise ValueError("Append the new session pages before bundling the portfolio")
    if not snapshot:
        items["portfolio.pdf"] = portfolio
    items["verify.py"] = items["analysis/verify_archive.py"]
    items["README.md"] = (
        "# Two-hour H100 batch-size follow-up\n\n"
        "Extract the archive, then run `python3 -I verify.py` with Python 3.10 or newer. "
        "The verification uses the standard library and needs no GPU, packages, Git or network. "
        "It checks every file against SHA256SUMS, the pinned sources, producer receipts, calibration, "
        "timing arithmetic, in-period sensor tables, numerical equality and the matched-seed contrasts.\n\n"
        "The results directory contains individual records, original CUDA bursts and NVML slots. "
        "The units, periods, device-samples and contrasts CSVs are derived tables. prior-session.zip "
        "is the original five-hour publication, with its own verification program and data. "
        "pinned contains the two-hour GPU sources and analysis contains the report and packaging scripts.\n"
    ).encode()
    if snapshot:
        items["README.md"] += (
            b"\nThis interim snapshot covers the completed units listed in units.csv. Use `python3 -I verify.py --allow-interim`.\n"
        )
    items["SHA256SUMS"] = "".join(
        sha256(b).hexdigest() + "  " + k + "\n" for k, b in sorted(items.items())
    ).encode()
    dest.parent.mkdir(exist_ok=True, parents=True)
    temp = dest.with_suffix(".tmp")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in sorted(items.items()):
            info = ZipInfo(name, (2026, 11, 29, 12, 38, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, data)
    temp.replace(dest)
    print(dest.name, dest.stat().st_size, len(items), sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot", type=Path, help="Export a verified subset to a separate ZIP during collection"
    )
    main(parser.parse_args().snapshot)
