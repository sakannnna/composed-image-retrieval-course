"""Prepare and score the matched, same-category replacement photographs."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/instance_replacement"
OUT = ROOT / "results/同类物体定向替换_20261124"
MANIFEST = DATA / "queries.json"


def load(path):
    return json.loads(Path(path).read_bytes())


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def prepare():
    target_dir = DATA / "images"
    target_dir.mkdir(exist_ok=True)
    queries, answers, provenance = [], {}, {}
    review = load(DATA / "visual_review.json")
    for scene in load(DATA / "scenes.json") + load(DATA / "offset_scenes.json"):
        sid = scene["id"]
        source = DATA / "boards" / f"{sid}.png"
        files = []
        with Image.open(source) as im:
            w, h = im.size
            for k in range(4):
                x0, y0 = k%2*w//2, k//2*h//2
                x1, y1 = (k%2+1)*w//2, (k//2+1)*h//2
                m = max(4,round(.012*min(x1-x0,y1-y0)))
                crop = im.crop((x0+m,y0+m,x1-m,y1-m)).convert("RGB")
                suffix = hashlib.sha256(f"{sid}-{k}-photo".encode()).hexdigest()[:8]
                name = f"{sid}_{suffix}.jpg"
                crop.save(target_dir / name, quality=94)
                files.append(name)
        provenance[sid] = {"sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"images_in_board_order":files}
        if not review[sid]["include"]:
            continue
        candidates = files[1:].copy()
        random.Random("instances-20261124-"+sid).shuffle(candidates)
        sides = ("left","right") if scene["axis"]=="horizontal" else ("top","bottom")
        for i,side in enumerate(sides):
            qid = f"{sid}-{i+1}"
            article = "an" if scene["new_word"][0] in "aeiou" else "a"
            text = f"Replace the {scene['old_word']} on the {side} with {article} {scene['new_word']}."
            queries.append({"qid":qid,"scene":sid,"instruction":text,"reference":files[0],"candidates":candidates})
            answers[qid] = {"target":files[2+i],"swapped_target":files[3-i],"addition":files[1]}
    assert len(queries)==len(answers) and len(queries)==2*sum(r["include"] for r in review.values())
    write(DATA / "board_provenance.json",provenance)
    write(MANIFEST,queries)
    write(DATA / "answers.json",answers)


def qwen():
    import torch
    from encode_external_change_pairs import score_direct_pairs
    from try_vlm_dev import check_ac_power
    check_ac_power()
    torch.set_num_threads(3)
    torch.manual_seed(20261118)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows=[]
    for row in load(MANIFEST):
        paths=[DATA/"images"/name for name in [row["reference"],*row["candidates"]]]
        rows.append({**row,"paths":paths})
    score_direct_pairs(rows,MANIFEST,OUT/"qwen_records",OUT/"qwen_new.json")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("prepare","qwen"))
    if cli.parse_args().action=="prepare":
        prepare()
    else:
        qwen()
