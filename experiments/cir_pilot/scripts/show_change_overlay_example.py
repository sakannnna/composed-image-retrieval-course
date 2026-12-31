"""Check the overlay transform and show two development candidates chosen without VLM results."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

from change_overlay import OVERLAY_SPEC, apply_overlay, prepare_overlay, render_overlay


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/变化定位_20261123"


def check_transform():
    rng = np.random.default_rng(42)
    # Non-square, odd native dimensions exercise both resizing and circular shift.
    candidate = Image.fromarray(rng.integers(25, 180, (527, 801, 3), dtype=np.uint8))
    reference = candidate.copy()
    reference.paste((240, 240, 240), (27, 25, 212, 225))
    original = candidate.tobytes()
    mask, _ = prepare_overlay(reference, candidate)
    alpha = mask.resize(candidate.size, Image.Resampling.BILINEAR)
    shifted = ImageChops.offset(alpha, candidate.width // 2, candidate.height // 2)
    assert alpha.histogram() == shifted.histogram() and alpha.tobytes() != shifted.tobytes()
    color = Image.new("RGB", candidate.size, tuple(OVERLAY_SPEC["color_rgb"]))
    for mode, control in (("aligned", alpha), ("shifted", shifted)):
        actual, _ = apply_overlay(reference, candidate, mode)
        assert actual.size == candidate.size and actual.mode == "RGB"
        assert actual.tobytes() == Image.composite(color, candidate, control).tobytes()
        identical, _ = apply_overlay(candidate, candidate, mode)
        assert identical.tobytes() == original
    assert candidate.tobytes() == original


def family(filename):
    return Path(filename).stem.partition("_edit_")[0]


def main():
    check_transform()
    rows = json.loads((ROOT / "results/development/lincir_rankings.json").read_bytes())
    row = next(r for r in sorted(rows, key=lambda r: r["query_id"])
               if re.search(r"\b(left|right)\b", r["relative_caption"], re.I)
               and r["target_image"] in {x["image"] for x in r["top100"][:10]})
    foreign = min(x["image"] for x in row["top100"][:10]
                  if family(x["image"]) != family(row["reference_image"]))
    image_dir = ROOT / "data/MACIR_dataset/images"
    def load(name):
        with Image.open(image_dir / name) as image:
            return image.convert("RGB")
    ref = load(row["reference_image"])
    output = Image.new("RGB", (1450, 830), "#f6f4ed")
    draw = ImageDraw.Draw(output)
    font = lambda size: ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
    draw.text((30, 12), "把左边的长颈鹿换成猴子", fill="#163832", font=font(36))
    draw.text((30, 66), row["relative_caption"], fill="#365951", font=font(22))
    for col, label in enumerate(("参考图", "原候选", "实际变化位置着色", "同一标记移至其他位置")):
        draw.text((30+col*352, 118), label, fill="#173e43", font=font(22))
    details = []
    for i, name in enumerate((row["target_image"], foreign)):
        cand = load(name)
        mask, diag = prepare_overlay(ref, cand)
        details.append({"image":name, **diag})
        top = 160 + i*305
        for col, im in enumerate((ref, cand, render_overlay(cand, mask, "aligned"), render_overlay(cand, mask, "shifted"))):
            im = im.copy()
            im.thumbnail((331, 231), Image.Resampling.LANCZOS)
            output.paste(im, (30+col*352+(331-im.width)//2, top+(231-im.height)//2))
        caption = ("同源编辑目标" if i == 0 else "同一次检索前十中的另一来源候选")
        draw.text((30, top + 238), f"{caption}　｜　蒙版不透明度达到上限一半的面积占比 {diag['mask_half_max_fraction_work']:.1%}",
                  fill="#254b48", font=font(20))
    draw.text((30, 777), "像素差异也会记录构图、背景、光照等变化；橙色只表示该处像素有变化。", fill="#4c5b59", font=font(22))
    OUT.mkdir(exist_ok=True)
    output.save(OUT / "开发样例_实际变化与错位标记.jpg", quality=90)
    result = {"query_id":row["query_id"], "reference":row["reference_image"], "instruction":row["relative_caption"],
              "selection":"Smallest development query ID containing lexical left/right and designated target in the ten; show that target and lexicographically smallest ten-candidate image from a different filename family. No VLM scores consulted.",
              "examples":details, "spec":OVERLAY_SPEC,
              "module_sha256":hashlib.sha256((Path(__file__).parent/'change_overlay.py').read_bytes()).hexdigest(),
              "checks":"Native output pixels match explicit alpha compositing; aligned/shifted full-resolution alpha histograms match; both candidate identity controls exact; source pixels unchanged."}
    (OUT / "overlay_transform_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
