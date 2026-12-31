"""Extract shared CLIP crops and the actually selected outside-only views."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import sqlite3
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor, CLIPModel

from extract_semantic_change_dev import MODEL
from region_choice import GRID, IMAGE_DIR, OUT, SPLITS, digest, freeze, load_blind, save_arrays, select_regions
from run_pilot import ROOT, check_ac_power
from score_directional_change import read, save


def frame_box(image, box):
    return tuple(float(v) * image.size[i % 2] for i, v in enumerate(box))


def render(key):
    name, *box = key
    with Image.open(IMAGE_DIR / name) as file:
        image = file.convert("RGB")
    if not box:
        return [image.resize((224, 224), Image.Resampling.BICUBIC, box=frame_box(image, b)) for b in GRID] + [
            image.resize((224, 224), Image.Resampling.BICUBIC)]
    bounds = frame_box(image, box)
    xyxy = tuple((math.floor if i < 2 else math.ceil)(v) for i, v in enumerate(bounds))
    image.paste((123, 117, 104), xyxy)
    return [image.resize((224, 224), Image.Resampling.BICUBIC)]


def cache_name(key):
    return json.dumps(key, separators=(",", ":"), ensure_ascii=False)


class Encoder:
    def __init__(self, cache):
        self.db = sqlite3.connect(cache)
        self.db.execute("CREATE TABLE IF NOT EXISTS views (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        self.model = CLIPModel.from_pretrained(MODEL, local_files_only=True, torch_dtype=torch.float16).eval().cuda()
        processor = CLIPImageProcessor.from_pretrained(MODEL, local_files_only=True)
        # At 224 square the official processor maps each uint8 value separately.
        # Tabulate its exact float16 answers and verify them on nonsymmetric RGB.
        grays = np.resize(np.arange(256, dtype=np.uint8), (224, 224))
        ramp = Image.fromarray(np.repeat(grays[:, :, None], 3, axis=2))
        lookup = processor(images=[ramp], return_tensors="pt").pixel_values[0].reshape(3, -1)[:, :256]
        self.lookup = lookup.T.contiguous().half().cuda()
        self.channels = torch.arange(3, device="cuda")
        pattern = np.resize(np.arange(256, dtype=np.uint8), (224, 224, 3))
        gold = processor(images=[Image.fromarray(pattern)], return_tensors="pt").pixel_values
        assert torch.equal(self.normalize(pattern[None]).cpu(), gold.half())
        self.gpu_views = 0

    def normalize(self, array):
        tensor = torch.from_numpy(array).to("cuda").long()
        return self.lookup[tensor, self.channels].permute(0, 3, 1, 2).contiguous()

    @torch.inference_mode()
    def get(self, keys, views, label):
        keys = list(dict.fromkeys(keys))
        values, todo = {}, []
        for key in keys:
            existing = self.db.execute("SELECT vector FROM views WHERE key=?", (cache_name(key),)).fetchone()
            if existing is None:
                todo.append(key)
            else:
                values[key] = np.frombuffer(existing[0], dtype=np.float32).reshape(views, 768)
        batch_size = 30 // views
        batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
        print(label, "unique", len(keys), "cached", len(values), "to encode", len(todo) * views, flush=True)
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = deque()
            def schedule(batch):
                return [pool.submit(render, key) for key in batch]
            for batch in batches[:3]:
                pending.append(schedule(batch))
            for j, batch in enumerate(batches):
                tiles = [np.asarray(image) for work in pending.popleft() for image in work.result()]
                if j + 3 < len(batches):
                    pending.append(schedule(batches[j + 3]))
                check_ac_power()
                pixels = self.normalize(np.stack(tiles)).half()
                embeddings = F.normalize(self.model.get_image_features(pixel_values=pixels).float(), dim=-1)
                block = embeddings.cpu().numpy().reshape(len(batch), views, 768)
                assert np.isfinite(block).all() and np.allclose(np.linalg.norm(block, axis=-1), 1., atol=1e-5)
                for key, row in zip(batch, block):
                    values[key] = row
                    self.db.execute("INSERT INTO views VALUES (?,?)", (cache_name(key), row.tobytes()))
                if (j + 1) % 10 == 0 or j + 1 == len(batches):
                    self.db.commit()
                self.gpu_views += len(tiles)
                if (j + 1) % 50 == 0 or j + 1 == len(batches):
                    print(label, "new views", min((j + 1) * batch_size, len(todo)) * views,
                          "/", len(todo) * views, "elapsed", round(time.perf_counter() - started), "s", flush=True)
        return values


def extract(split, encoder, protocol):
    destination = OUT / f"regions_{split}.npz"
    metadata = OUT / f"features_{split}.json"
    if metadata.is_file() and destination.is_file():
        completed = read(metadata)
        assert completed["protocol_sha256"] == protocol and completed["features_sha256"] == digest(destination)
        print("Reused", split, flush=True)
        return
    index, roles, prompts = load_blind(split)
    active = np.array([bool(r["old"] or r["new"]) for r in roles])
    began = time.perf_counter()
    initial_views = encoder.gpu_views
    photo_keys = [(name,) for i in np.flatnonzero(active)
                  for name in (index["references"][i], *index["candidates"][i])]
    features = encoder.get(photo_keys, 10, f"{split} grid")
    data = select_regions(split, index, roles, prompts, {key[0]: value for key, value in features.items()})
    del features
    keys = []
    for i in np.flatnonzero(active):
        for j, box in enumerate(data["boxes"][i]):
            keys.extend((name, *box.tolist()) for name in (index["references"][i], index["candidates"][i][j]))
    contexts = encoder.get(keys, 1, f"{split} context")
    masked = np.ones(data["choice_noun"].shape, dtype=np.float64)
    for i in np.flatnonzero(active):
        for j, box in enumerate(data["boxes"][i]):
            ref = (index["references"][i], *box.tolist())
            cand = (index["candidates"][i][j], *box.tolist())
            masked[i, j] = np.dot(contexts[ref][0], contexts[cand][0])
    assert np.isfinite(masked).all() and np.abs(masked).max() < 1.00001
    save_arrays(destination, **data, outside_cos=masked, covered=active, qids=np.asarray(index["query_ids"]))
    save(metadata, {"split": split, "protocol_sha256": protocol, "features_sha256": digest(destination),
                    "queries": len(active), "covered": int(active.sum()), "unique_photos_scanned": len(set(photo_keys)),
                    "unique_outside_views": len(contexts), "new_clip_views": encoder.gpu_views - initial_views,
                    "elapsed_seconds": time.perf_counter() - began,
                    "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20})
    print("COMPLETE", split, destination, flush=True)


if __name__ == "__main__":
    check_ac_power()
    assert torch.cuda.is_available()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    protocol = freeze()
    cache = ROOT / "cache" / f"region_views_{protocol[:16]}.sqlite"
    encoder = Encoder(cache)
    try:
        for part in SPLITS:
            extract(part, encoder, protocol)
    finally:
        encoder.db.close()
