"""Fetch the two public archives with TLS verification and pinned checksums."""
import hashlib
import shutil
import subprocess
from urllib.request import urlopen

import retrieval
import transfer


def fetch(path, url, digest):
    def verify(data):
        if hashlib.md5(data).hexdigest() != digest:
            raise SystemExit(f"Unexpected {path.name} checksum. Check the original BEIR archive.")
    if path.exists():
        verify(path.read_bytes())
        print("Verified local", path.name)
        return
    try:
        with urlopen(url, timeout=150) as response:
            data = response.read()
    except OSError as e:
        print(f"Python download failed ({e}). Trying the operating system's curl client.")
        curl = shutil.which("curl")
        if not curl:
            raise SystemExit(f"Place {url} beside reproduce.py and retry.") from e
        data = subprocess.run([curl, "-q", "--proto", "=https", "--proto-redir", "=https",
                               "-fsSL", "--max-time", "180", "--retry", "2", url],
                              check=True, stdout=subprocess.PIPE).stdout
    verify(data)
    with path.open("xb") as f:
        f.write(data)
    print("Verified download", path.name)


if __name__ == "__main__":
    fetch(retrieval.ZIP, retrieval.URL, retrieval.DIGEST)
    fetch(transfer.ARCHIVE, transfer.URL, transfer.MD5)
