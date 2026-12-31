"""Prepare, unpack and package visually reviewed ImageGen training pairs."""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/natural_synthetic_20261125"
DESIGN = json.loads((DATA / "design.json").read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare():
    catalog = json.loads((ROOT / "data/circo/annotations/val.json").read_bytes())
    used = {v for row in catalog for v in [row["reference_img_id"], row["target_img_id"], *row["gt_img_ids"]]}
    seeds = [row[0] for rows in DESIGN["boards"].values() for row in rows]
    assert len(set(seeds)) == len(seeds) and not set(seeds) & used
    (DATA / "references").mkdir(exist_ok=True)
    (DATA / "boards").mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT / "data/circo/unlabeled2017.zip") as archive:
        for key, rows in DESIGN["boards"].items():
            sheet = Image.new("RGB", (1152, 1152))
            for i, (image_id, *_) in enumerate(rows):
                raw = archive.read(f"unlabeled2017/{image_id:012d}.jpg")
                (DATA / "references" / f"{image_id}.jpg").write_bytes(raw)
                with Image.open(io.BytesIO(raw)) as image:
                    tile = ImageOps.fit(image.convert("RGB"), (576, 384), method=Image.Resampling.LANCZOS)
                for col in range(2):
                    sheet.paste(tile, (576 * col, 384 * i))
            sheet.save(DATA / "boards" / f"{key}_source.jpg", quality=95)


def unpack():
    review = json.loads((DATA / "visual_review.json").read_bytes())
    assert set(review) == {str(row[0]) for rows in DESIGN["boards"].values() for row in rows}
    dest = DATA / "edits"
    dest.mkdir(exist_ok=True)
    queries, provenance = [], {}
    for key, rows in DESIGN["boards"].items():
        board = DATA / "boards" / f"{key}_generated.png"
        provenance[key] = {"source": digest((DATA / "boards" / f"{key}_source.jpg").read_bytes()),
                           "output": digest(board.read_bytes())}
        with Image.open(board) as image:
            width, height = image.size
            for i, (image_id, _, a, b) in enumerate(rows):
                if not review[str(image_id)]["accept"]:
                    continue
                names = [f"{image_id}_{side}.png" for side in ("a", "b")]
                for col, (caption, name) in enumerate(zip((a, b), names)):
                    # Leave a two-pixel gutter inside each panel to avoid a neighbor's edge.
                    box = (round(col * width / 2) + 2, round(i * height / 3) + 2,
                           round((col+1) * width / 2) - 2, round((i+1) * height / 3) - 2)
                    image.crop(box).convert("RGB").save(dest / name)
                    queries.append({"family": image_id, "reference": f"references/{image_id}.jpg",
                                    "text": caption, "target": "edits/" + name,
                                    "foil": "edits/" + names[1-col], "crop_box": box,
                                    "sha256": digest((dest / name).read_bytes())})
    (DATA / "queries.json").write_text(json.dumps(queries, indent=2) + "\n", encoding="utf-8")
    (DATA / "board_hashes.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(len(queries), "reviewed queries")


def pack():
    queries = json.loads((DATA / "queries.json").read_bytes())
    ids = {q["family"] for q in queries}
    assert len(queries) == 2 * len(ids)
    meta = json.loads((ROOT / "data/circo/COCO2017_unlabeled/annotations/image_info_unlabeled2017.json").read_bytes())
    sources = [{**r, "sha256": digest((DATA / "references" / f"{r['id']}.jpg").read_bytes())}
               for r in meta["images"] if r["id"] in ids]
    assert len(sources) == len(ids)
    license_ids = {r["license"] for r in sources}
    (DATA / "source_metadata.json").write_text(json.dumps({"images": sources, "licenses":
        [r for r in meta["licenses"] if r["id"] in license_ids]}, indent=2)+"\n", encoding="utf-8")
    for q in queries:
        assert q["sha256"] == digest((DATA / q["target"]).read_bytes())
        assert any(o["reference"] == q["reference"] and o["target"] == q["foil"] and
                   o["foil"] == q["target"] and o["text"] != q["text"] for o in queries)
    files = [p for p in DATA.rglob("*") if p.is_file()]
    folder = ROOT / "results/合成训练对照_20261125"
    output = folder / "自然图编辑训练集.zip"
    temp = output.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w") as archive:
        for p in sorted(files):
            archive.write(p, p.relative_to(DATA).as_posix(),
                          compress_type=zipfile.ZIP_STORED if p.suffix in (".png",".jpg") else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == len(files)
    temp.replace(output)
    print(f"{len(ids)} scenes, {len(queries)} instructions, {len(files)} files, {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["prepare", "unpack", "pack"])
    {"prepare":prepare, "unpack":unpack, "pack":pack}[cli.parse_args().stage]()
