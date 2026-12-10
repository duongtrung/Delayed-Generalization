"""Fetch selected official archives and verify against upstream release metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen
from shutil import copyfileobj


def verify(path, expected):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "md5").hexdigest() == expected


def fetch(name, meta):
    dest = Path("data") / name
    dest.parent.mkdir(exist_ok=True)
    if dest.exists() and verify(dest, meta["md5"]):
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            with urlopen(meta["url"], timeout=120) as source:
                copyfileobj(source, out)
            out.flush()
            if not verify(temp, meta["md5"]):
                raise ValueError(f"Checksum mismatch: {name}")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    archives = json.loads(Path("archives.json").read_text())
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", choices=list(archives))
    for name in p.parse_args().names:
        fetch(name, archives[name])
        print("Verified", name)
