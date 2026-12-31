"""Matched comparison of image-only and instruction-guided reference pooling."""
import hashlib
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from broad_edit_probe import ROOT, read, write

OUT = ROOT / "results/query_timing_ab"
CLIP = ROOT / "weights/clip-vit-large-patch14"
SPLITS = {
    "train": ROOT / "data/broad_edits_20261125",
    "test": ROOT / "data/broad_edits_replication_20261125",
}
SEEDS = (0, 1, 2)
EPOCHS = 20
BATCH_SIZE = 24
LEARNING_RATE = 0.001


class FrozenFeatures:
    def __init__(self, device="cuda"):
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.clip = CLIPModel.from_pretrained(CLIP, local_files_only=True, torch_dtype=self.dtype).eval().to(self.device)
        self.processor = CLIPImageProcessor.from_pretrained(CLIP, local_files_only=True)
        self.tokenizer = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)

    @torch.inference_mode()
    def images(self, paths, batch_size=12):
        pooled, local = [], []
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            pixels = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device, dtype=self.dtype)
            for image in images:
                image.close()
            visual = self.clip.vision_model(pixels)
            global_features = self.clip.visual_projection(visual.pooler_output).float()
            tokens = self.clip.vision_model.post_layernorm(visual.last_hidden_state[:, 1:])
            patches = self.clip.visual_projection(tokens).float().reshape(-1, 4, 4, 4, 4, 768)
            patches = patches.mean(dim=(2, 4)).reshape(-1, 16, 768)
            pooled.append(F.normalize(global_features).cpu())
            local.append(F.normalize(patches, dim=-1).cpu())
        return torch.cat(pooled), torch.cat(local)

    @torch.inference_mode()
    def texts(self, strings, batch_size=32):
        encoded = []
        for start in range(0, len(strings), batch_size):
            inputs = self.tokenizer(strings[start:start + batch_size], padding=True, truncation=True,
                                    max_length=77, return_tensors="pt").to(self.device)
            encoded.append(F.normalize(self.clip.get_text_features(**inputs).float()).cpu())
        return torch.cat(encoded)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_weight = nn.Parameter(torch.tensor(0.0))
        self.local_weight = nn.Parameter(torch.tensor(0.0))
        self.down = nn.Linear(768, 16, bias=False)
        self.up = nn.Linear(16, 768, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, global_image, patches, text, arm, pool_text=None):
        if arm not in ("A", "B"):
            raise ValueError(arm)
        key = global_image if arm == "A" else F.normalize(global_image + (text if pool_text is None else pool_text))
        logits = 10 * (patches * key[:, None]).sum(dim=-1)
        local = F.normalize((logits.softmax(dim=-1)[:, :, None] * patches).sum(dim=1))
        image = global_image + self.local_weight.exp() * local
        mixed = image + self.text_weight.exp() * text
        return F.normalize(mixed + self.up(self.down(mixed)))


def split_features(split, encoder):
    folder = SPLITS[split]
    queries, answers = read(folder / "queries.json"), read(folder / "answers.json")
    imgs = sorted({q["reference"] for q in queries})
    assert len(imgs) == 48 and len(queries) == 144
    names = {name: i for i, name in enumerate(imgs)}
    global_image, patches = encoder.images([folder / "images" / n for n in imgs])
    texts = encoder.texts([q["instruction"] for q in queries])
    rows = []
    for q in queries:
        ans = answers[q["qid"]]
        assert len(set(q["candidates"])) == 3 and q["reference"] not in q["candidates"]
        rows.append(dict(q, scene=ans["scene"], axes=ans["types"], target=ans["target"], split=split,
                         kind="single" if len(ans["types"]) == 1 else "double", scores={}))
    refs = [names[q["reference"]] for q in rows]
    groups = defaultdict(list)
    for i, q in enumerate(rows):
        groups[q["reference"]].append(i)
    perm = torch.arange(len(rows))
    for indices in groups.values():
        assert len(indices) == 3 and sorted(len(rows[i]["axes"]) for i in indices) == [1, 1, 2]
        ordered = sorted(indices, key=lambda i: len(rows[i]["axes"]))
        # Cyclic rotation within a fixed reference; final text stays unchanged.
        for i, j in zip(ordered, ordered[1:] + ordered[:1], strict=True):
            perm[i] = j
            rows[i]["shuffled_pool_qid"] = rows[j]["qid"]
    choices = [[names[n] for n in q["candidates"]] for q in rows]
    labels = torch.tensor([q["candidates"].index(q["target"]) for q in rows])
    tensors = [global_image[refs], patches[refs], texts, global_image[choices], labels, texts[perm]]
    return rows, [v.cuda() for v in tensors]


def fit(seed, arm, data):
    torch.manual_seed(seed)
    head = Head().cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE)
    shuffle = torch.Generator().manual_seed(seed)
    image, patches, text, choices, labels, _ = data
    for epoch in range(EPOCHS):
        for ix in torch.randperm(len(image), generator=shuffle).split(BATCH_SIZE):
            query = head(image[ix], patches[ix], text[ix], arm)
            loss = F.cross_entropy(30 * (choices[ix] * query[:, None]).sum(dim=-1), labels[ix])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.eval()


def run():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = {split: {n: hashlib.sha256((folder / n).read_bytes()).hexdigest()
                        for n in ("queries.json", "answers.json", "design.json")} for split, folder in SPLITS.items()}
    write(OUT / "protocol.json", dict(manifest=manifest, seeds=SEEDS, epochs=EPOCHS, batch=BATCH_SIZE, lr=LEARNING_RATE,
          training="AdamW defaults with 0.001 LR, 3-way cross entropy with logit scale 30; fit train split only",
          score="normalized query dotted with frozen CLIP CLS image bank, identical for both arms",
          pooling="16 final projected patch averages, attention temperature 0.1; A global-image key, B normalized global image + instruction key",
          primary="first preselected seed 0, including paired single-condition instruction switches on test split",
          control="B_shuffled: use the next instruction from the same reference (cycle singles then double) only in pooling"))
    encoder = FrozenFeatures()
    splits = {s: split_features(s, encoder) for s in SPLITS}
    del encoder
    train, test = (splits[s][0] for s in SPLITS)
    assert {q["reference"] for q in train}.isdisjoint(q["reference"] for q in test)
    assert {q["scene"] for q in train}.isdisjoint(q["scene"] for q in test)
    checkpoints = {}
    for seed in SEEDS:
        states = {}
        for arm in ("A", "B"):
            head = fit(seed, arm, splits["train"][1])
            states[arm] = {k: v.detach().cpu() for k, v in head.state_dict().items()}
            for rows, (image, patches, text, candidates, _, shuffled) in splits.values():
                with torch.no_grad():
                    conditions = [(arm, text)]
                    if arm == "B":
                        conditions.append(("B_shuffled", shuffled))
                    for name, pool_text in conditions:
                        query = head(image, patches, text, arm, pool_text=pool_text)
                        scores = (candidates * query[:, None]).sum(dim=-1)
                        assert torch.isfinite(scores).all()
                        for row, values in zip(rows, scores.tolist(), strict=True):
                            row["scores"].setdefault(str(seed), {})[name] = values
        checkpoints[str(seed)] = states
    torch.save(checkpoints, OUT / "heads.pt")
    write(OUT / "scores.json", dict(seeds=SEEDS, rows=train + test))
    print("Completed", len(test), "test rows and", len(checkpoints), "matched training seeds.")


if __name__ == "__main__":
    run()
