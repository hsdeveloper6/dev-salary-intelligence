"""Make sure model/model.joblib exists; download it if not (used by the Docker build).

    python scripts/fetch_model.py <dest> <url> <sha256>

Local builds and CI copy the model into model/ first, so nothing is downloaded. Render builds
straight from GitHub, where the model isn't stored, so the file is downloaded from the
Hugging Face Hub. The URL is pinned to one upload and the SHA-256 fingerprint must match,
so a changed or corrupted file stops the build instead of being served.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    dest, url, expected = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    if dest.exists():
        print(f"{dest} present ({dest.stat().st_size / 1e6:.1f} MB): using it")
        sys.exit(0)
    print(f"downloading {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    got = sha256(tmp)
    if got != expected:
        tmp.unlink()
        sys.exit(f"SHA-256 mismatch: expected {expected}, got {got}")
    tmp.rename(dest)
    print(f"saved {dest} ({dest.stat().st_size / 1e6:.1f} MB), checksum ok")
