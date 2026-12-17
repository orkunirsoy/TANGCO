"""Verify integrity of tracked experimental inputs and processed artifacts."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parents[1]
lines = (root / "SHA256SUMS").read_text().splitlines()
for line in lines:
    expected, name = line.split("  ", 1)
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Checksum failed for {name}")
print(f"Verified {len(lines)} files")
