"""MineLib instance newman1 from the AMPL Colaboratory repository.

It is not part of this repository, because the terms of MineLib are not stated there. It is downloaded on first use,
checked against a hash and kept in data/cache.
"""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

CACHE = Path(__file__).resolve().parents[4] / "data" / "cache"
SOURCE = "https://raw.githubusercontent.com/ampl/colab.ampl.com/f54abc298671ec0ae5b97249dbb543c0b1a9b07a/authors/eduardosalaz/minelib/data/newman1"
FILES = {
    "newman1.cpit": "b1f08549bf32b3081bb667b1fc0483da95c905a777dd9f7a30cacb5ecf699675",
    "newman1.pcpsp": "0c62b5f5d68c6fcfca51c91010d871547f57aa48d00eab026d9da1305641f68c",
    "newman1.prec": "5a2aaa53b8c7843de643ab0f1280b524b047f86aa7c907eae657909116f05942",
    "newman1.upit": "ba49aee15b8869b05dd46adc9ec266a0161a186e5bcb4e2951b6c5833bd3fe86",
}


def fetch(name: str) -> Path:
    url, target = f"{SOURCE}/{name}", CACHE / Path(name).name
    if not target.exists():
        with urllib.request.urlopen(url, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != FILES[name]:
            raise RuntimeError(f"{url} has changed since the reference values were recorded")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as file:
            file.write(content)
        os.replace(file.name, target)  # atomic, because several tests may download at the same time
    return target
