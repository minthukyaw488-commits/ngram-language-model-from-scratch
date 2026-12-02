"""Fetch and verify the official UD English EWT v2.15 files."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


REVISION = "4dc8e10cf32352e11ab2c46e024b19853b91546e"
BASE_URL = f"https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/{REVISION}"
DATA_DIR = Path(__file__).resolve().parent / "data" / "ud-english-ewt-v2.15"
FILES = {
    "en_ewt-ud-train.conllu": "a049fc40822e21593ff89ccd0a4b081443f09fae71b61f813c624aa598f6c566",
    "en_ewt-ud-dev.conllu": "14a82ce2c4c4648c3e7c4efc76872c85c5f4c39643fcb7f9c91a45a58157a270",
    "en_ewt-ud-test.conllu": "0612e45914359e4b36d187ef2bfeaf66fc8933210925be985c5fbf6a9e311036",
    "LICENSE.txt": "b3d1b0f4c6ae151f7eb78738f46ebd5ee140f8a7f76501ba26af123140d35ae7",
}


def main():
    """Retain correct local files and reject hash mismatches."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = DATA_DIR / name
        if path.exists():
            content = path.read_bytes()
        else:
            with urlopen(f"{BASE_URL}/{name}", timeout=30) as response:
                content = response.read()
        if sha256(content).hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch: {name}. Keep any existing file for inspection.")
        if not path.exists():
            path.write_bytes(content)
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
