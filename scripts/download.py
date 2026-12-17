"""Retrieve an HTTPS resource using Python or the system TLS trust store."""
from pathlib import Path
import shutil
import ssl
import subprocess
from urllib.error import URLError
from urllib.request import urlopen


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size:
        return dest
    print(f"Downloading {url}", flush=True)
    try:
        with urlopen(url, timeout=120) as response:
            data = response.read()
    except URLError as error:
        if not isinstance(error.reason, ssl.SSLCertVerificationError) or not shutil.which("curl"):
            raise
        data = subprocess.check_output(["curl", "--fail", "--silent", "--show-error",
                                        "--location", "--proto", "=https", "--max-time", "120", url])
    if not data:
        raise ValueError(f"Empty download from {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest
