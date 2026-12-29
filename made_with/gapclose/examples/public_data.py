"""Download only the public files an example needs, straight from the open bucket.

Data: Vesuvius Challenge open data. Read its licence before you reuse it:
https://scrollprize.org/data
"""
from pathlib import Path
import json
import shutil
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

from gapclose.volume import MissingChunk, SurfacePrediction

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SURFACE = "{0}/representations/predictions/surfaces/{1}-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/"


def fetch(key, path):
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urlopen(BUCKET + quote(key), timeout=60) as r:
                part = path.with_name(f"{path.name}.{time.monotonic_ns()}.part")
                with part.open("wb") as f:
                    shutil.copyfileobj(r, f)
                expected = r.headers.get("Content-Length")
            if expected is None or part.stat().st_size == int(expected):
                part.replace(path)
                return path
            part.unlink()    # a dropped connection, try again
        except HTTPError as error:
            if error.code in (403, 404):
                raise FileNotFoundError(key) from error
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2 ** attempt)
    raise OSError(f"Could not download {key}")


def fetch_mesh(prefix, folder):
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        fetch(prefix.rstrip("/") + "/" + name, Path(folder) / name)
    return Path(folder)


class PublicPrediction(SurfacePrediction):
    """A local copy of the surface prediction that grows chunk by chunk."""

    def __init__(self, scroll, scan, cache, **options):
        self.prefix = SURFACE.format(scroll, scan)
        self.root = Path(cache) / scroll / scan / "surface.zarr" / "0"
        meta = json.loads(fetch(self.prefix + ".zarray", self.root / ".zarray").read_bytes())
        self.separator = meta.get("dimension_separator", ".")
        super().__init__(self.root, **options)

    def _load(self, index):
        key = self.separator.join(map(str, index))
        try:
            fetch(self.prefix + key, self.root / key)
        except FileNotFoundError as error:
            raise MissingChunk(f"Chunk {key} is not published") from error
        return super()._load(index)
