"""Locations, integrity and single-file publication for the paper products."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
INPUTS = Path(os.environ.get("PRD_INPUTS", PAPER / "inputs"))
QA = PAPER / "qa"
OUTPUT = Path(os.environ.get("PRD_OUTPUT", PAPER))
CHAINS = Path(os.environ.get("PRD_CHAINS", INPUTS / "chains"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    data = json.dumps(value, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def checked(root, hashes):
    for name, expected in hashes.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing required artifact {path}")
        if sha(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
