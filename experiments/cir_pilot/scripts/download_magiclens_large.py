"""Resume the official MagicLens CLIP Large checkpoint and verify its published MD5."""
import base64
import hashlib
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "magiclens"
NAME = "magic_lens_clip_large.pkl"
SIZE = 1861692696
MD5 = base64.b64decode("fZRfhKzuSyivPN90hL1m5A==").hex()
PART = 4 * 1024 * 1024
SOURCES = (
    "https://storage.googleapis.com/gresearch/magiclens/models/" + NAME + "?alt=media",
    "https://drive.usercontent.google.com/download?id=1k2CtP2XQ8GTQrlbS5aMtw1xdrspGzFrU&export=download&confirm=t",
)


def fetch(index):
    start = index * PART
    end = min(SIZE, start + PART) - 1
    expected = end - start + 1
    path = WEIGHTS / "parts" / f"{index:04d}"
    if path.exists() and path.stat().st_size == expected:
        return path
    tmp = path.with_suffix(".tmp")
    for attempt in range(7):
        url = SOURCES[(index + attempt) % len(SOURCES)]
        try:
            with requests.get(f"{url}&part={index}", headers={"Range": f"bytes={start}-{end}"},
                              timeout=(12, 45), stream=True) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("The server did not honor the requested range")
                with tmp.open("wb") as output:
                    for chunk in response.iter_content(256 * 1024):
                        output.write(chunk)
            if tmp.stat().st_size != expected:
                raise OSError("Incomplete range")
            tmp.replace(path)
            return path
        except (OSError, ValueError) as error:
            if attempt == 6:
                raise
            if attempt >= 2:
                print(f"Part {index}: retry {attempt+1} after {type(error).__name__}", flush=True)
            time.sleep(min(10, 1 + attempt))


def main():
    final = WEIGHTS / NAME
    if final.exists():
        with final.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() == MD5:
                print("Verified existing checkpoint", flush=True)
                return
        raise ValueError("Existing checkpoint differs from the published file")
    (WEIGHTS / "parts").mkdir(parents=True, exist_ok=True)
    count = (SIZE + PART - 1) // PART
    paths = {}
    with ThreadPoolExecutor(int(os.getenv("MAGICLENS_WORKERS", "14"))) as pool:
        futures = {pool.submit(fetch, i): i for i in range(count)}
        for completed, future in enumerate(as_completed(futures), 1):
            paths[futures[future]] = future.result()
            if completed % 40 == 0 or completed == count:
                print(f"Downloaded {completed}/{count} parts", flush=True)
    combined = final.with_suffix(".assembling")
    with combined.open("wb") as output:
        for i in range(count):
            with paths[i].open("rb") as part:
                shutil.copyfileobj(part, output)
    with combined.open("rb") as stream:
        if combined.stat().st_size != SIZE or hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError("Assembled checkpoint differs from the published file")
    combined.replace(final)
    for part in paths.values():
        part.unlink()
    (WEIGHTS / "parts").rmdir()
    print(f"Verified {SIZE} bytes, MD5 {MD5}", flush=True)


if __name__ == "__main__":
    main()
