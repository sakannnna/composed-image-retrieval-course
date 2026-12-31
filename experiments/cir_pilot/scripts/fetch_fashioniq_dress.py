"""Fetch the public FashionIQ dress validation query set and its product photos."""
import hashlib
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

import requests
from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/fashioniq_dress_val"
OFFICIAL = "https://raw.githubusercontent.com/XiaoxiaoGuo/fashion-iq/master/"
META = {
    "cap.dress.val.json": OFFICIAL + "captions/cap.dress.val.json",
    "split.dress.val.json": OFFICIAL + "image_splits/split.dress.val.json",
    "asin2url.dress.txt": "https://raw.githubusercontent.com/hongwang600/fashion-iq-metadata/master/image_url/asin2url.dress.txt",
}
LOCAL = threading.local()
ARCHIVE = "royokong/fashioniq_val_imgs"
REVISION = "4eb0446c2ab6917f65ff11ee8f063fba5f98a6ff"
PARQUET = "data/val-00000-of-00001.parquet"
PARQUET_SHA = "7889ad7f5a698683437e57184014ca425a250ee8a876b06fc551646f5aa66034"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(file):
    return json.loads((DEST / file).read_bytes())


def inspect(raw):
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        if min(im.size) < 40 or im.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError(f"Unexpected product image: {im.format}, {im.size}")
        return {"sha256": sha(raw), "size": list(im.size)}


def get_photo(asin, url):
    path = DEST / "images" / f"{asin}.jpg"
    if path.is_file():
        return inspect(path.read_bytes())
    if not url:
        return {"error": "No source URL in metadata"}
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    asset = urlsplit(url).path
    errors = []
    for host in ("m.media-amazon.com", "images-na.ssl-images-amazon.com", "ecx.images-amazon.com"):
        try:
            link = f"https://{host}{asset}"
            res = LOCAL.session.get(link, timeout=(6, 12))
            res.raise_for_status()
            record = inspect(res.content)
            temp = path.with_suffix(".part")
            temp.write_bytes(res.content)
            temp.replace(path)
            return record
        except (requests.RequestException, OSError, ValueError) as exc:
            errors.append(str(exc)[:180])
    return {"error": errors}


def recover_photos(ids, photos):
    """Recover expired CDN assets by official ASIN and check shared sample identities."""
    missing = {n for n in ids if "error" in photos[n]}
    if not missing:
        return
    checks = [n for n in ids if n not in missing][:8]
    wanted = missing | set(checks)
    from pyarrow import parquet
    local = DEST / "archive_val.parquet"
    if not local.exists():
        url = f"https://huggingface.co/datasets/{ARCHIVE}/resolve/{REVISION}/{PARQUET}?download=true"
        temp = local.with_suffix(".part")
        with requests.get(url, stream=True, timeout=(15,75)) as response, temp.open("wb") as output:
            response.raise_for_status()
            for chunk in response.iter_content(1024 * 1024):
                output.write(chunk)
        with temp.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == PARQUET_SHA
        temp.replace(local)
    with local.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == PARQUET_SHA
    entries = {}
    row_number = 0
    for batch in parquet.ParquetFile(local).iter_batches(batch_size=128, columns=["category","split","id","img"]):
        for row in batch.to_pylist():
            if row["category"] == "dress" and row["split"] == "val" and row["id"] in wanted and row["img"]:
                assert row["id"] not in entries
                entries[row["id"]] = {"bytes":row["img"]["bytes"], "row":row_number}
            row_number += 1
    if any(n not in entries for n in checks):
        raise RuntimeError("Could not cross-check archived product IDs")
    checksums = {}
    for n in checks:
        raw = entries[n]["bytes"]
        with Image.open(io.BytesIO(raw)) as mirror, Image.open(DEST / "images" / f"{n}.jpg") as cdn:
            left, right = [im.convert("RGB").resize((64,64), Image.Resampling.LANCZOS) for im in (mirror,cdn)]
            mae = sum(ImageStat.Stat(ImageChops.difference(left,right)).mean)/3
            if mae > 8 or abs(mirror.width/mirror.height - cdn.width/cdn.height) > .05:
                raise RuntimeError(f"Archived photo mismatch for ASIN {n}, MAE {mae:.2f}")
        checksums[n] = {"pixel_mae_64":mae, "archive_sha256":sha(raw), "cdn_sha256":photos[n]["sha256"]}
    def recover(n):
        try:
            raw = entries[n]["bytes"]
            info = inspect(raw)
            path = DEST / "images" / f"{n}.jpg"
            temp = path.with_suffix(".part")
            temp.write_bytes(raw)
            temp.replace(path)
            return n, {**info, "archive_row":entries[n]["row"]}
        except (requests.RequestException, OSError, ValueError) as exc:
            return n, {"error":str(exc)}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for n, result in pool.map(recover, sorted(missing & entries.keys())):
            photos[n] = result
    recovered = {n: photos[n] for n in sorted(missing) if "archive_row" in photos[n]}
    ledger = DEST / "archive_recovery.json"
    older = read_json(ledger.name)["photos"] if ledger.is_file() else {}
    ledger.write_text(json.dumps({"dataset":ARCHIVE, "revision":REVISION, "parquet_sha256":PARQUET_SHA, "checks":checksums,
        "photos":{**older, **recovered}}, indent=2) + "\n", encoding="utf-8")
    print("Recovered",len(recovered),"expired URLs from archived product IDs",flush=True)


def main():
    (DEST / "images").mkdir(parents=True, exist_ok=True)
    for name, url in META.items():
        path = DEST / name
        if not path.is_file():
            res = requests.get(url, timeout=45)
            res.raise_for_status()
            temp = path.with_suffix(".part")
            temp.write_bytes(res.content)
            temp.replace(path)
    ids = read_json("split.dress.val.json")
    assert len(ids) == len(set(ids))
    queries = read_json("cap.dress.val.json")
    urls = dict(line.split()[:2] for line in (DEST / "asin2url.dress.txt").read_text().splitlines() if line.strip())
    photos = {}
    print(f"{len(ids)} official gallery IDs, {len(queries)} official queries", flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(get_photo, asin, urls.get(asin)): asin for asin in ids}
        for i, future in enumerate(as_completed(futures), 1):
            photos[futures[future]] = future.result()
            if i % 400 == 0:
                print(f"{i}/{len(ids)} images checked", flush=True)
    recover_photos(ids, photos)
    ledger = DEST / "archive_recovery.json"
    if ledger.is_file():
        for n, p in read_json(ledger.name)["photos"].items():
            assert p["sha256"] == photos[n]["sha256"]
            photos[n]["archive_row"] = p["archive_row"]
    missing = {n: p["error"] for n, p in photos.items() if "error" in p}
    kept = [n for n in ids if n not in missing]
    usable = set(kept)
    keep_queries = [i for i,q in enumerate(queries) if q["candidate"] in usable and q["target"] in usable]
    docs = {n: {"url": u, "sha256": sha((DEST/n).read_bytes())} for n, u in META.items()}
    manifest = {"source_metadata": docs, "expected_images": len(ids), "expected_queries": len(queries),
                "ids": kept, "query_indices": keep_queries, "missing_images": missing,
                "photos": {n: photos[n] for n in kept}}
    temp = DEST / "manifest.tmp"
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temp.replace(DEST / "manifest.json")
    print(f"Ready: {len(kept)} images, {len(keep_queries)} eligible queries, {len(missing)} missing images", flush=True)


if __name__ == "__main__":
    main()
