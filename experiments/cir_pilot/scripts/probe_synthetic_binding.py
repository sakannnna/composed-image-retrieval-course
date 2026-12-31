"""Score the new crossed mug/fruit example with fixed queries and candidates."""
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from train_synthetic_transfer import OUT, SEEDS, Retriever, encode_photos, read, save, sha

PROBE = OUT / "交叉小样"


def render_panels(layout):
    review = read(PROBE/"review.json")
    assert review["accepted"] and review["board_sha256"] == sha(PROBE/"board.png")
    paths, names = [], []
    with Image.open(PROBE/"board.png") as im:
        for i,row in enumerate(layout):
            for j,label in enumerate(row):
                box = [review["x_edges"][j]+2,review["y_edges"][i]+2,
                       review["x_edges"][j+1]-2,review["y_edges"][i+1]-2]
                # Preserve the entire table view under the square CLIP center crop.
                crop = ImageOps.pad(im.crop(box).convert("RGB"), (512,512),
                                    method=Image.Resampling.LANCZOS, color=(236,230,218))
                path = PROBE/(label+".png")
                crop.save(path)
                paths.append(path)
                names.append(label)
    return names,paths


def queries(plan):
    rows = []
    for i, p in enumerate(plan["image_pairs"]):
        for r, k in zip(p["references"], p["correct"]):
            rows.append(dict(group=f"image_{i}", reference=r, text=p["text"], choices=p["choices"], correct=k))
    for i, p in enumerate(plan["text_pairs"]):
        for t,k in zip(p["texts"], p["correct"]):
            rows.append(dict(group=f"text_{i}", reference=p["reference"], text=t, choices=p["choices"], correct=k))
    return rows


@torch.inference_mode()
def main():
    plan = read(PROBE/"design.json")
    names, paths = render_panels(plan["layout"])
    model = Retriever()
    vectors = encode_photos(paths)
    rows = queries(plan)
    refs = vectors[[names.index(r["reference"]) for r in rows]]
    gallery = F.normalize(vectors, dim=-1).cuda()
    choices = gallery[[[names.index(n) for n in r["choices"]] for r in rows], :]
    texts = [r["text"] for r in rows]
    tokens = model.tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
    text_only = F.normalize(model.text(**tokens).text_embeds.float(), dim=-1)
    x,eos = model.prefix(refs,texts)
    outputs = {"text_only":text_only, "original":model.predict(x,eos)}
    logs = read(OUT/"training.json")
    for s in SEEDS:
        for arm in ("A","B"):
            path = OUT/str(s)/(arm+".pt")
            assert sha(path) == logs["runs"][str(s)][arm]["checkpoint_sha256"]
            weights = torch.load(path, map_location="cpu", weights_only=True)["weights"]
            model.restore(weights)
            outputs[f"{s}_{arm}"] = model.predict(x,eos)
    report = {}
    for method, q in outputs.items():
        scores = (q[:,None] * choices).sum(dim=-1).tolist()
        margins = [s[r["correct"]] - s[1-r["correct"]] for s,r in zip(scores,rows)]
        correct = [m>0 for m in margins]
        strict = {r["group"]: all(ok for other,ok in zip(rows,correct) if other["group"]==r["group"])
                  for r in rows}
        report[method] = {"hits":sum(correct), "both_image_pairs":sum(v for k,v in strict.items() if k.startswith("image")),
                          "both_text_pairs":sum(v for k,v in strict.items() if k.startswith("text")), "margins":margins}
    assert report["text_only"]["both_image_pairs"]==0
    save(PROBE/"diagnostic.json",{"plan_sha256":sha(PROBE/"design.json"),"queries":rows,"runs":report})
    for k,v in report.items():
        print(k, v["hits"], v["both_image_pairs"], v["both_text_pairs"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    main()
