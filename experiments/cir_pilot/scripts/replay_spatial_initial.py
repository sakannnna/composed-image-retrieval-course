"""Replay the project's upstream demo encoders and check real candidate rankings end to end."""
import importlib.util

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

from run_pilot import extract_functions
from trace_spatial_layers import CACHE, CLIP, DATA, OUT, ROOT, margins, pair_metrics, read, save, units


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = CLIPModel.from_pretrained(CLIP, local_files_only=True, torch_dtype=torch.float16).eval().cuda()
    processor = CLIPImageProcessor.from_pretrained(CLIP, local_files_only=True)
    tokenizer = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)
    upstream = ROOT/"vendor/lincir"
    spec = importlib.util.spec_from_file_location("upstream_replay_phi", upstream/"models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    phi = module.Phi(768,3072,768,dropout=0.).eval()
    phi.load_state_dict(torch.load(ROOT/"weights/lincir/lincir_large.pt",map_location="cpu",weights_only=True)["Phi"])
    phi = phi.cuda().half()
    upstream_encode = extract_functions(upstream/"encode_with_pseudo_tokens.py",
                       ["_make_causal_mask","encode_with_pseudo_tokens_HF"])["encode_with_pseudo_tokens_HF"]

    def images(paths, pad=False):
        batch = []
        for path in paths:
            with Image.open(path) as image:
                x = image.convert("RGB")
            if pad:
                x = ImageOps.pad(x, (max(x.size),)*2, color=(123,117,104))
            batch.append(x)
        px = processor(images=batch,return_tensors="pt").pixel_values.cuda().half()
        return model.get_image_features(pixel_values=px)

    def query(raw, text):
        tokens = tokenizer(["a photo of $ that "+s for s in text],padding="max_length",max_length=77,
                           truncation=True,return_tensors="pt").input_ids.cuda()
        return F.normalize(upstream_encode(model,tokens,phi(raw)).float(),dim=-1)

    tasks = read(OUT/"tasks.json")
    primary = read(OUT/"per_pair.json")
    all_images = {}
    checked = {}
    with np.load(CACHE,allow_pickle=False) as cache:
        for axis,rows in tasks.items():
            stored = cache[axis+"/image_vector"]
            for i in range(0,len(rows),8):
                names = [n for r in rows[i:i+8] for n in r["gallery"]]
                raw = images([DATA/"images"/n for n in names])
                assert np.array_equal(raw.float().cpu().numpy().reshape(-1,2,768),stored[i:i+8])
                all_images.update(zip(names,raw,strict=True))
        for axis,rows in tasks.items():
            checked[axis] = {}
            for kind in ("explicit","preserve"):
                actual = []
                for i in range(0,len(rows),8):
                    part = rows[i:i+8]
                    raw = torch.stack([all_images[n] for r in part for n in r[kind+"_refs"]])
                    q = query(raw,[t for r in part for t in r[kind+"_texts"]]).cpu().numpy().reshape(-1,2,768)
                    g = units(torch.stack([all_images[n] for r in part for n in r["gallery"]]).float().cpu().numpy().reshape(-1,2,768))
                    actual.extend(margins(q,g))
                d = np.array(actual)
                prior = np.array(primary[axis][kind]["native"])
                checked[axis][kind] = {"max_absolute_gap_error":float(np.max(abs(d-prior))),
                        "identical_decisions":int((np.sign(d)==np.sign(prior)).sum()), "metrics":pair_metrics(d)}
                assert checked[axis][kind]["identical_decisions"] == 206
    phone = {}
    for scene in ("01","02"):
        folder = ROOT.parents[1]/"实拍验证"/scene
        rows = read(folder/"queries.json")
        answers = read(folder/"answers.json")
        for pad in (False,True):
            names = sorted({n for r in rows for n in [r["reference"],*r["candidates"]]})
            raw = dict(zip(names,images([folder/"images"/n for n in names],pad=pad),strict=True))
            for r in rows:
                qid = r["qid"]
                q = query(raw[r["reference"]][None], [r["instruction"]])
                g = F.normalize(torch.stack([raw[n] for n in r["candidates"]]).float(),dim=-1)
                scores = (q@g.T)[0].tolist()
                p = phone.setdefault(qid,{"candidates":r["candidates"],"true_index":r["candidates"].index(answers["correct"][qid]),
                                          "addition_index":r["candidates"].index(answers["addition"])})
                p["square_pad" if pad else "demo_crop"] = {"scores":scores,"winner":int(np.argmax(scores))}
    save(OUT/"native_replay.json",{"upstream":checked,"physical":phone})
    print(checked)
    print({k:(p["true_index"],p["demo_crop"]["winner"],p["square_pad"]["winner"]) for k,p in phone.items()})


if __name__ == "__main__":
    main()
