"""Checksums, atomic checkpoint directories and local publication links."""
from contextlib import contextmanager
import fcntl
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import unquote, urlsplit


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@contextmanager
def populate(target):
    """Build each shared cache entry once and expose it only after successful completion."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent/(target.name+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_dir():
            yield None
        else:
            with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                stage = Path(temp)/'entry'
                stage.mkdir()
                yield stage
                os.replace(stage, target)


def verify_links(page):
    """Check linked local files and same-page anchors in a generated report."""
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.anchors = set()
            self.targets = set()

        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key == "id":
                    self.targets.add(value)
                if key not in ("href", "src") or not value:
                    continue
                url = urlsplit(value)
                if url.scheme or url.netloc:
                    continue
                if url.path and not (page.parent / unquote(url.path)).is_file():
                    raise FileNotFoundError(f"{page.name}: {value}")
                if not url.path and url.fragment:
                    self.anchors.add(unquote(url.fragment))

    links = Links()
    links.feed(page.read_text())
    if missing := links.anchors - links.targets:
        raise ValueError(f"Missing anchors in {page}: {sorted(missing)}")
