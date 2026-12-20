"""Step 1a: download the original Hangu files at a pinned commit and verify them.

The files come from the data authors' repository (Feng et al., 2023). Pinning the commit and checking
SHA-256 hashes means everyone on the team preprocesses byte-identical input.

Run from anywhere:  python get_raw_data.py
Files already present are verified, not downloaded again.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

COMMIT = "f26b66a3e3dd69d45502ff30d934e24b6476218c"
BASE = f"https://raw.githubusercontent.com/fenghaolin/HanguData/{COMMIT}"
FILES = {
    "Raw_1.csv": "0e44a0386d7d8df2b856849a9c238e2465da3ad26fb3923b8c29714d61998e1b",  # visits and timestamps
    "Raw_2.csv": "e764328c44094efa5d6f1d0d41fcb335fefcb00994e4cef99c2de7631927c148",  # patient address
    "Merged_ServiceTime.csv": "2547c0e966424f9d78431463bdcff8e56691c9b0353b632dc10241f920d18644",  # authors' unfiltered file
    "Data.csv": "bf4e377c0fd9b4adf65a53b2b2a53d60391808dfdc6d752877c28b6b05956bc8",  # authors' filtered file
}
EXTRAS = ["LICENSE", "CITATION.cff"]  # kept beside the data: the licence requires attribution

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


for name in [*FILES, *EXTRAS]:
    target = RAW / name
    if not target.exists():
        urllib.request.urlretrieve(f"{BASE}/{name}", target)
        print(f"downloaded  {name}")

bad = [name for name, expected in FILES.items() if sha256(RAW / name) != expected]
if bad:
    sys.exit(f"HASH MISMATCH, do not use these files: {bad}")
print(f"verified {len(FILES)} data files at commit {COMMIT[:7]}")
