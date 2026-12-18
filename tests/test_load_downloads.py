"""Exercise integrity checks without contacting the data providers."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.download import download


class LoadDownloads(unittest.TestCase):
    def test_pinned_download_and_cache(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "input"
            source = Path(folder) / "source"
            source.write_bytes(b"original")
            digest = sha256(source.read_bytes()).hexdigest()
            download(source.as_uri(), path, expected=digest)
            self.assertEqual(path.read_bytes(), b"original")
            with patch("scripts.download.urlopen", side_effect=AssertionError):
                download(source.as_uri(), path, expected=digest)
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    download(source.as_uri(), path, expected=digest)

    def test_reject_changed_source_before_caching(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            source.write_bytes(b"changed")
            path = Path(folder) / "input"
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                download(source.as_uri(), path, expected=sha256(b"original").hexdigest())
            self.assertFalse(path.exists())
