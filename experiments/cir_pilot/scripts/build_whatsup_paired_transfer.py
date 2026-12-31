"""Freeze crossed object/relation retrieval questions from disjoint What'sUp photographs."""
import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "data"
SOURCE = ROOT / "whatsup_controlled_a"
DATA = ROOT / "whatsup_paired_transfer_20261126"
SEED = 2026112608
RELATIONS = (("left_of", "right_of"), ("on", "under"))
POSITION = {"left_of": "to the left of", "right_of": "to the right of", "on": "on", "under": "under"}
NAMES = {"glasses": "eyeglasses", "glass": "drinking glass", "remote": "remote control", "wineglass": "wine glass"}
INSTRUCTIONS = {
    1: (
        "Replace the {old} with the {obj}, keeping its position relative to the {anchor} the same.",
        "Show the {obj} in place of the {old}. Leave the location unchanged.",
        "Keep the object in the same spot and use the {obj} instead of the {old}.",
        "Swap the {old} for the {obj}.",
    ),
    2: (
        "Move the object {pos} the {anchor}.",
        "Keep the {original} and move it {pos} the {anchor}.",
        "I want the same object, this time {pos} the {anchor}.",
        "Change the object's location so that it is {pos} the {anchor}.",
    ),
    3: (
        "Replace the {old} with the {obj} and put it {pos} the {anchor}.",
        "Move the object {pos} the {anchor}. Use the {obj} instead of the {old}.",
        "Find the {obj} {pos} the {anchor}.",
        "In place of the {old}, show the {obj} sitting {pos} the {anchor}.",
    ),
}


def read(p):
    return json.loads(p.read_bytes())


def frozen(name, value):
    p = DATA / name
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    if p.exists() and p.read_bytes() != raw:
        raise ValueError(f"Frozen content differs: {name}")
    p.write_bytes(raw)


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paired(anchor, names):
    ordered = sorted(names, key=lambda s: hashlib.sha256(f"whatsup-paired-v1|{anchor}|{s}".encode()).hexdigest())
    while len(ordered) >= 2:
        first = ordered.pop(0)
        # Avoid generic/specific targets such as "bottle" versus "water bottle".
        words = set(first.split("-"))
        index = next(i for i, n in enumerate(ordered)
                     if not (words <= set(n.split("-")) or set(n.split("-")) <= words))
        yield first, ordered.pop(index)


def main():
    src = read(SOURCE / "manifest.json")
    gold = {Path(r["filename"]).name: r["caption_options"][r["gold_index"]]
            for r in read(SOURCE / "author_labels.json")}
    table = {}
    buckets = defaultdict(set)
    for row in src["photos"]:
        key = row["anchor"], row["subject"], row["relation"]
        assert key not in table and gold[row["file"]] == row["caption"]
        assert sha(SOURCE / "images" / row["file"]) == row["sha256"]
        table[key] = row
        buckets[row["anchor"]].add(row["subject"])
    assert len(table) == len(gold) == 412
    images = DATA / "images"
    images.mkdir(exist_ok=True, parents=True)
    rng = random.Random(SEED)
    queries, answers, scenes, seen = [], {}, {}, set()
    records = {}
    for anchor in sorted(buckets):
        for pair_index, objects in enumerate(paired(anchor, buckets[anchor])):
            group = f"{anchor}-{pair_index + 1:02d}"
            for family, relations in enumerate(RELATIONS):
                scene = group + ("-horizontal" if family == 0 else "-vertical")
                names = []
                for state in range(4):
                    row = table[anchor, objects[state & 1], relations[state >> 1]]
                    name = row["sha256"] + ".jpeg"
                    assert name not in seen
                    seen.add(name)
                    path = images / name
                    original = SOURCE / "images" / row["file"]
                    if not path.exists():
                        try:
                            os.link(original, path)
                        except OSError:
                            shutil.copyfile(original, path)
                    assert sha(path) == row["sha256"]
                    names.append(name)
                    records[name] = row
                scenes[scene] = dict(cluster=group, anchor=anchor, objects=objects, relations=relations,
                                     state_files=names)
                for ref in range(4):
                    choices = [v for v in range(4) if v != ref]
                    rng.shuffle(choices)
                    for mask in (1, 2, 3):
                        target = ref ^ mask
                        old = objects[ref & 1]
                        new = objects[target & 1]
                        variant = (pair_index + family + ref) % 4
                        old = NAMES.get(old, old.replace("-", " "))
                        new = NAMES.get(new, new.replace("-", " "))
                        text = INSTRUCTIONS[mask][variant].format(old=old, original=old, obj=new,
                                                                 pos=POSITION[relations[target >> 1]], anchor=anchor)
                        qid = f"w{len(queries)+1:04d}"
                        queries.append(dict(qid=qid, reference=names[ref], candidates=[names[v] for v in choices],
                                            instruction=text))
                        answers[qid] = dict(scene=scene, cluster=group, pair_id=group, ref_state=ref, mask=mask, target=names[target],
                                            candidate_states=choices, axis_names=["物体身份", "相对位置"],
                                            template_variant=variant)
    assert len(scenes) == 100 and len(seen) == 400 and len(queries) == 1200
    equal_positions = Counter(q["candidates"].index(answers[q["qid"]]["target"]) for q in queries)
    assert list(equal_positions.values()) == [400, 400, 400]
    frozen("queries.json", queries)
    frozen("answers.json", answers)
    frozen("manifest.json", dict(seed=SEED, sources={k: v for k, v in src.items() if k != "photos"},
                                 predicate_templates=INSTRUCTIONS, scene_count=len(scenes), object_pairs=len(scenes)//2,
                                 query_count=len(queries), images=records, scenes=scenes,
                                 query_sha256=sha(DATA / "queries.json"), answer_sha256=sha(DATA / "answers.json"),
                                 protocol_sha256=sha(DATA / "protocol.md")))
    print(f"Frozen {len(scenes)} four-state sets, {len(seen)} unique photos, {len(queries)} questions")


if __name__ == "__main__":
    main()
