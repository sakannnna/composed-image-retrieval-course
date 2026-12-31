"""Cut the accepted ImageGen boards and freeze the 2 × 2 retrieval questions."""
import hashlib
import json
import random
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/paired_edits_fresh_20261126"
SEED = 20261126


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(name, value):
    path = DATA / name
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    if path.exists() and path.read_bytes() != payload:
        raise RuntimeError(f"The frozen {name} differs from the new input")
    path.write_bytes(payload)


def main():
    designs = read(DATA / "design.json")
    audit = read(DATA / "visual_audit.json")
    assert set(audit) == {r["id"] for r in designs}
    rng = random.Random(SEED)
    (DATA / "images").mkdir(exist_ok=True)
    queries, answers, scenes = [], {}, {}
    seen = set()
    old_names = {p.name for folder in ("broad_edits_20261125", "broad_edits_replication_20261125")
                 for p in (ROOT / "data" / folder / "images").glob("*.png")}
    for spec in designs:
        scene = spec["id"]
        check = audit[scene]
        if not check["accepted"]:
            continue
        layout = check["observed_states"]
        assert sorted(layout) == [0, 1, 2, 3]
        path = DATA / "boards" / (scene + ".png")
        names = [None] * 4
        with Image.open(path) as board:
            w, h = board.size
            assert min(w, h) >= 768
            margin = max(2, round(min(w, h) * .006))
            for quadrant, state in enumerate(layout):
                x, y = quadrant % 2, quadrant // 2
                crop = board.crop((w*x//2 + margin, h*y//2 + margin,
                                   w*(x+1)//2 - margin, h*(y+1)//2 - margin)).convert("RGB")
                name = hashlib.sha256(crop.tobytes()).hexdigest()[:20] + ".png"
                assert name not in seen and name not in old_names
                seen.add(name)
                crop.save(DATA / "images" / name)
                names[state] = name
        scenes[scene] = dict(name=spec["name"], axes=spec["axes"], layout=layout, state_files=names,
                             board_sha256=digest(path), crop_margin_px=margin)
        for ref in range(4):
            choices = [s for s in range(4) if s != ref]
            rng.shuffle(choices)
            for mask in (1, 2, 3):
                target = ref ^ mask
                axes = [a for a in (0, 1) if mask & (1 << a)]
                if len(axes) == 2 and ref % 2:
                    axes.reverse()
                clauses = [spec["instructions"][a][(target >> a) & 1] for a in axes]
                qid = f"n{len(queries)+1:03d}"
                queries.append(dict(qid=qid, reference=names[ref], candidates=[names[s] for s in choices],
                                    instruction=". ".join(clauses) + ". Keep everything else the same."))
                answers[qid] = dict(scene=scene, ref_state=ref, mask=mask, target=names[target],
                                    candidate_states=choices, axis_names=spec["axes"])
    assert queries and len(queries) == 12 * len(scenes) == len(answers)
    save("queries.json", queries)
    save("answers.json", answers)
    save("manifest.json", dict(seed=SEED, scenes=scenes, questions=len(queries),
                               sha256={name: digest(DATA / name) for name in
                                       ("design.json", "visual_audit.json", "queries.json", "answers.json", "实验口径.md")}))
    print(f"Frozen {len(scenes)} scenes, {len(seen)} images, {len(queries)} questions")


if __name__ == "__main__":
    main()
