"""Download the AMI and ICSI annotation releases from the University of Edinburgh.

Both are released under CC BY 4.0:
  https://groups.inf.ed.ac.uk/ami/corpus/license.shtml
  https://groups.inf.ed.ac.uk/ami/icsi/license.shtml
Only annotations (transcripts with word timings, dialogue acts, summaries) are
downloaded; audio is not needed.
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from talklens.config import RAW_DIR

SOURCES = {
    "ami": "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip",
    "icsi": "https://groups.inf.ed.ac.uk/ami/ICSICorpusAnnotations/ICSI_plus_NXT.zip",
}


def _fetch(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.rename(dest)


def _safe_extract(zip_path: Path, target: Path) -> None:
    target = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            out = (target / member).resolve()
            if not str(out).startswith(str(target)):
                raise RuntimeError(f"Refusing to extract {member!r} outside {target}")
        zf.extractall(target)


def download(corpora: list[str] | None = None, raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in corpora or list(SOURCES):
        url = SOURCES[name]
        zip_path = raw_dir / url.rsplit("/", 1)[-1]
        if force or not zip_path.exists():
            print(f"Downloading {name}: {url}")
            _fetch(url, zip_path)
        out_dir = raw_dir / name
        if force or not out_dir.exists():
            print(f"Extracting {zip_path.name} -> {out_dir}")
            _safe_extract(zip_path, out_dir)
        print(f"{name}: ready at {out_dir}")
