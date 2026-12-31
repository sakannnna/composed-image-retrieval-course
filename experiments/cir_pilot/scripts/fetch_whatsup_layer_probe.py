"""Get the authors' Controlled Images A table and check image identities before use."""
import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/whatsup_controlled_a"
TABLE = "https://huggingface.co/datasets/amitakamath2/whatsup/resolve/6b031aa79f1b104a5af284bbca5cac4bbc04b7c1/data/train-00000-of-00001.parquet"
ANNOT = "https://huggingface.co/datasets/amitakamath2/whatsup_vlms/resolve/373b38706ec0f20a2506f61d6e7cae92aa89da31/test.json"
FILE = DATA / "controlled_a.parquet"
SHA = "e1559335175aeda746bff788313032a0cd56f317be6fc8803ca6f32ec1652604"
SIZE = 94541182


def fetch_table():
    if not FILE.is_file():
        block = 4*1024*1024
        def chunk(start):
            end = min(SIZE,start+block)-1
            for attempt in range(3):
                try:
                    response = requests.get(TABLE+f"?download=true&part={start}", headers={"Range":f"bytes={start}-{end}"}, timeout=(12,50))
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}" or len(response.content) != end-start+1:
                        raise ValueError("Unexpected archive range")
                    return response.content
                except (requests.RequestException, ValueError):
                    if attempt == 2:
                        raise
                    time.sleep(1+attempt)
        partial = FILE.with_suffix(".part")
        with partial.open("wb") as out, ThreadPoolExecutor(max_workers=7) as pool:
            for data in pool.map(chunk,range(0,SIZE,block)):
                out.write(data)
        assert hashlib.sha256(partial.read_bytes()).hexdigest() == SHA
        partial.replace(FILE)
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == SHA


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    annotation = DATA / "author_labels.json"
    if not annotation.exists():
        r = requests.get(ANNOT,timeout=30)
        r.raise_for_status()
        annotation.write_bytes(r.content)
    labels = json.loads(annotation.read_bytes())
    lookup = {r["caption_options"][r["gold_index"]]: Path(r["filename"]).name for r in labels}
    assert len(lookup) == len(labels) == 412
    fetch_table()
    folder = DATA / "images"
    folder.mkdir(exist_ok=True)
    photos = []
    for batch in pq.ParquetFile(FILE).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            caption = row["caption_options"][row["gold_index"]]
            name = lookup[caption]
            subject,relation,anchor = re.fullmatch(r"(.+?)_(left_of|right_of|on|under)_(.+?)\.jpeg",name).groups()
            raw = row["image"]["bytes"]
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
            with Image.open(io.BytesIO(raw)) as im:
                size=im.size
                orientation=int(im.getexif().get(274,1))
            path = folder / name
            path.write_bytes(raw)
            photos.append(dict(file=name,subject=subject,relation=relation,anchor=anchor,caption=caption,
                               size=size,orientation=orientation,sha256=hashlib.sha256(raw).hexdigest()))
    assert len(set(p["file"] for p in photos)) == len(photos) == len(labels)
    groups = {(p["subject"],p["anchor"]) for p in photos}
    assert len(groups)*4 == len(photos) and all(len({p["relation"] for p in photos if
        (p["subject"],p["anchor"])==g})==4 for g in groups)
    (DATA/"manifest.json").write_text(json.dumps({"source_table":TABLE,"sha256":SHA,"source_labels":ANNOT,
        "label_sha256":hashlib.sha256(annotation.read_bytes()).hexdigest(),"photos":sorted(photos,key=lambda x:x["file"])},indent=2),encoding="utf-8")
    print("Verified",len(photos),"photos,",len(groups),"complete object/furniture sets")


if __name__ == "__main__":
    main()
