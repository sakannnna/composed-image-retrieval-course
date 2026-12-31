"""Build a read-only, label-free feature bank from the original two-choice requests."""
import ast
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / 'cir_pilot'
SRC = OLD / 'scripts'
DATA = OLD / 'data/paired_preservation_20261126'
PREV = OLD / 'results/成对训练与新场景验收_20261126'
CLIP = OLD / 'weights/clip-vit-large-patch14'
VLM = OLD / 'weights/Qwen3-VL-2B-Instruct'
ASK = ('Look at this photo. What is the actual value or appearance of this visual detail: {}? '
       'Answer with only the specific value, in one word or a short phrase. No explanation.')
CHECK = 'Does this photo show {}? Answer Yes or No only.'
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False), encoding='utf8')


def definition(name, symbol, env):
    # Do not execute the historical modules' global actions or output initialization.
    path = SRC / (name + '.py')
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    tree.body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == symbol]
    assert len(tree.body) == 1
    exec(compile(tree, str(path), 'exec'), env)
    return env[symbol]


split_text = definition('train_paired_preservation', 'split_text', {})


def parse(text):
    if not re.fullmatch(r"(?:Show .+\. (?:Keep the .+ as in the reference|Also show .+)|"
                        r"I'd like .+, (?:with the .+ kept the same|together with .+))\.", text):
        raise ValueError(text)
    a, b, keep = split_text(text)
    return [(a, False), (b, keep)]


def inputs():
    rows = read(DATA / 'questions.json')
    assert len({r['qid'] for r in rows}) == len(rows) == 480
    assert all(set(r) == {'qid', 'split', 'reference', 'candidates', 'instruction'} for r in rows)
    jobs = sorted({(n, field) for r in rows for n in [r['reference'], *r['candidates']]
                   for field, _ in parse(r['instruction'])})
    names = sorted({n for n, _ in jobs})
    assert len(names) == 80
    pixels = {}
    for n in names:
        with Image.open(DATA / 'images' / n) as im:
            pixels[n] = hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
            assert n == pixels[n][:24] + '.png'
    info = dict(questions_sha=digest(DATA / 'questions.json'), pixels=pixels,
                source_sha={name: digest(SRC / (name + '.py')) for name in
                            ['train_paired_preservation', 'train_candidate_ranker', 'train_synthetic_transfer']},
                ask=ASK, check=CHECK, layer=21, clip=CLIP.name, qwen=VLM.name, jobs=len(jobs),
                extract_sha=digest(Path(__file__)))
    return rows, jobs, names, info


def clip_bank(jobs, names):
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    import torch
    import torch.nn.functional as F
    env = dict(torch=torch, F=F, ROOT=OLD, CLIP=CLIP, CLIPImageProcessor=CLIPImageProcessor,
               CLIPVisionModelWithProjection=CLIPVisionModelWithProjection, Image=Image)
    photos = definition('train_synthetic_transfer', 'encode_photos', env)
    captions = definition('train_candidate_ranker', 'encode_captions', env)
    phrases = sorted({f for _, f in jobs})
    v = F.normalize(photos([DATA / 'images' / n for n in names]), dim=-1)
    t = captions(['a photo of ' + f for f in phrases])
    return dict(visual=v.numpy(), text=t.numpy(), names=names, phrases=phrases)


def qwen_bank(jobs, names):
    import torch
    import torch.nn.functional as F
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    p = AutoProcessor.from_pretrained(VLM, local_files_only=True)
    p.image_processor.size = {'longest_edge': 320 * 320, 'shortest_edge': 4096}
    p.tokenizer.padding_side = 'left'
    m = Qwen3VLForConditionalGeneration.from_pretrained(
        VLM, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).eval().cuda()
    images = {}
    for n in names:
        with Image.open(DATA / 'images' / n) as im:
            images[n] = im.convert('RGB')
    templates = [(field, prompt.format(field)) for field in sorted({s for _, s in jobs})
                 for prompt in [ASK, CHECK]]
    rendered = {q: p.apply_chat_template(
        [dict(role='user', content=[dict(type='image'), dict(type='text', text=q)])],
        tokenize=False, add_generation_prompt=True) for _, q in templates}
    (yes,), (no,) = [p.tokenizer.encode(s, add_special_tokens=False) for s in ('Yes', 'No')]
    seen = []

    def capture(module, args, output):
        seen.append(F.normalize(output[:, -1].float(), dim=-1).cpu())

    hook = m.model.language_model.layers[20].register_forward_hook(capture)
    vectors, logits = [], []
    with torch.inference_mode():
        for i in range(0, len(jobs), 8):
            batch = jobs[i:i+8]
            for prompt in (ASK, CHECK):
                x = p(text=[rendered[prompt.format(f)] for _, f in batch],
                      images=[images[n] for n, _ in batch], padding=True, return_tensors='pt').to('cuda')
                out = m(**x, logits_to_keep=1, use_cache=False)
                assert len(seen) == 1
                if prompt == ASK:
                    vectors.append(seen[0])
                else:
                    y = out.logits[:, -1].float()
                    logits.append((y[:, yes] - y[:, no]).cpu())
                seen.clear()
            if i % 80 == 0:
                print(i, len(jobs), flush=True)
    hook.remove()
    return dict(h=torch.cat(vectors).numpy(), yes_minus_no=torch.cat(logits).numpy(), jobs=jobs)


if __name__ == '__main__':
    import torch
    torch.set_num_threads(2)
    _, jobs, names, info = inputs()
    mode = sys.argv[1]
    runner = {'clip': clip_bank, 'qwen': qwen_bank}[mode]
    path = HERE / (mode + '.npz')
    if path.exists():
        with np.load(path) as prior:
            assert json.loads(str(prior['config'])) == info
        print('validated cache', path)
    else:
        start = time.perf_counter()
        values = runner(jobs, names)
        for v in values.values():
            if isinstance(v, np.ndarray):
                assert np.isfinite(v).all()
        secs = time.perf_counter() - start
        print(mode, 'seconds', secs, 'peak MB', torch.cuda.max_memory_allocated() / 2**20)
        np.savez(path, config=json.dumps(info), seconds=secs, peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                 **values)
