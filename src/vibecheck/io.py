"""Downloads with resume, and streaming gzipped JSON lines."""

import gzip
import http.client
import shutil
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import orjson
from tqdm import tqdm


def download(url: str, path: Path, retries: int = 10) -> Path:
    """Download `url` to `path` with a progress bar. Skips the download if the file exists.

    Resumes from the partial file when the connection stalls or drops (kaikki.org does this).
    """
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(retries + 1):
        done = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as resp:
                if resp.status != 206:  # server sent the whole file, so start over
                    done = 0
                total = done + int(resp.headers["Content-Length"])
                with (
                    tqdm.wrapattr(
                        resp, "read", total=total, initial=done, desc=path.name, unit="B", unit_scale=True
                    ) as src,
                    open(partial, "ab" if done else "wb") as dst,
                ):
                    shutil.copyfileobj(src, dst)
            if partial.stat().st_size >= total:
                break
            error = "connection closed early"  # read() doesn't raise for this, so check the size
        except urllib.error.HTTPError as err:
            if err.code == 416:  # nothing left to fetch: the partial file is complete
                break
            raise
        except (OSError, http.client.IncompleteRead) as err:  # timeouts and dropped connections
            error = err
        if attempt == retries:
            raise ConnectionError(f"{path.name}: gave up after {retries} retries ({error})")
        print(f"{path.name}: {error}. Resuming ({attempt + 1}/{retries})...")
    partial.rename(path)  # only a finished download gets the real name
    return path


def iter_json_lines(source: str | Path) -> Iterator[dict]:
    """Yield records from a gzipped JSON-lines file (path or URL), one line at a time."""
    # If the connection drops, the stream starts over. Download the file if that keeps happening.
    if str(source).startswith("http"):
        raw = urllib.request.urlopen(str(source), timeout=60)
        total = int(raw.headers["Content-Length"])
    else:
        raw = open(source, "rb")  # noqa: SIM115 -- closed by the `with` below
        total = Path(source).stat().st_size
    name = str(source).rsplit("/", 1)[-1]
    with (
        raw,
        tqdm.wrapattr(raw, "read", total=total, desc=name, unit="B", unit_scale=True) as tracked,
        gzip.open(tracked) as lines,
    ):
        for line in lines:
            yield orjson.loads(line)
