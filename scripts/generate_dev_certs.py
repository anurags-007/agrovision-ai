"""Generate local self-signed SAN TLS certificates for Nginx HTTPS / mobile camera capture."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
CERT_DIR = ROOT_DIR / "certs"


def main() -> None:
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    crt = CERT_DIR / "dev.crt"
    key = CERT_DIR / "dev.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-nodes",
            "-days",
            "365",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key),
            "-out",
            str(crt),
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=DNS:localhost,IP:127.0.0.1",
        ],
        check=True,
    )
    print(f"Generated TLS certificate pair at {crt} and {key}")


if __name__ == "__main__":
    main()
