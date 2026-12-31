"""Frozen MA-CIR development pilot. No training and no held-out evaluation.

Uses the official LinCIR Phi and pseudo-token encoder, and official SEARLE-XL
weights with the same Phi architecture. Shared CLIP preprocessing follows the
MA-CIR default; this is not a claim to reproduce SEARLE's targetpad protocol.
"""
import argparse
import ast
import collections
import ctypes
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

ROOT = Path(__file__).resolve().parents[1]


def check_ac_power():
    if os.name != 'nt':
        return
    class Status(ctypes.Structure):
        _fields_ = [('ac', ctypes.c_ubyte), ('flag', ctypes.c_ubyte), ('percent', ctypes.c_ubyte),
                    ('reserved', ctypes.c_ubyte), ('seconds', ctypes.c_ulong), ('full_seconds', ctypes.c_ulong)]
    status = Status()
    if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) and status.ac == 0:
        raise RuntimeError('AC power disconnected; stopping GPU work, saved feature chunks are resumable')


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def extract_functions(path, names, namespace=None):
    """Load only reviewed upstream functions; omit unrelated optional imports.

    Function bodies are not rewritten. Deferred annotations avoid pulling in
    training-only packages needed only by unused type annotations.
    """
    tree = ast.parse(path.read_text(encoding='utf-8'))
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)] + nodes, type_ignores=[])
    space = {'torch': torch, 'np': np, 'F': F}
    space.update(namespace or {})
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), space)
    return space


class Gallery(Dataset):
    def __init__(self, root, names, processor):
        self.root, self.names, self.processor = root, names, processor

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        with Image.open(self.root / 'images' / self.names[idx]) as im:
            image = im.convert('RGB')
            pixels = self.processor(images=image, return_tensors='pt')['pixel_values'][0]
        return pixels


def feature_cache_key(names, metadata, config):
    return hashlib.sha256(json.dumps({'names': names, 'metadata': metadata, 'config': config}, sort_keys=True).encode()).hexdigest()[:16]


@torch.inference_mode()
def image_features(model, processor, dataset_root, names, cache_key, batch, workers):
    folder = ROOT / 'cache' / cache_key
    folder.mkdir(parents=True, exist_ok=True)
    completed = folder / 'features.pt'
    if completed.exists():
        obj = torch.load(completed, map_location='cpu', weights_only=True)
        assert obj['names'] == names
        print('REUSE IMAGE FEATURES', len(names), flush=True)
        return obj['features'], obj['timing']
    loader = DataLoader(Gallery(dataset_root, names, processor), batch_size=batch, shuffle=False,
                        num_workers=workers, pin_memory=True)
    chunks, processed, last = [], 0, time.perf_counter()
    start = last
    for step, images in enumerate(loader):
        check_ac_power()
        part = folder / f'part_{step:05d}_b{batch}.pt'
        if part.exists():
            features = torch.load(part, map_location='cpu', weights_only=True)
            assert features.shape[0] == images.shape[0]
        else:
            features = model.get_image_features(pixel_values=images.to('cuda', dtype=torch.float16)).float().cpu()
            assert torch.isfinite(features).all()
            torch.save(features, part)
        chunks.append(features)
        processed += len(features)
        if time.perf_counter() - last > 20 or processed == len(names):
            print('ENCODE', processed, '/', len(names), 'elapsed', round(time.perf_counter()-start, 2), 's', flush=True)
            last = time.perf_counter()
    features = torch.cat(chunks)
    timing = {'gallery_wall_seconds': time.perf_counter()-start, 'batch_size': batch, 'workers': workers,
              'images': len(names), 'peak_allocated_MiB': torch.cuda.max_memory_allocated()/2**20,
              'peak_reserved_MiB': torch.cuda.max_memory_reserved()/2**20}
    torch.save({'names': names, 'features': features, 'timing': timing}, completed)
    return features, timing


def metrics_from_rows(rows):
    def metric(items):
        return {'n': len(items), **{f'R@{k}': 100*sum(r['target_rank'] <= k for r in items)/len(items) for k in (1, 5, 10, 50, 100)},
                'median_target_rank': float(np.median([r['target_rank'] for r in items]))}
    result = {'overall': metric(rows)}
    for field in ('condition_type', 'composition_type'):
        result[field] = {v: metric([r for r in rows if r[field] == v]) for v in sorted({r[field] for r in rows})}
    return result


def rank_predictions(scores, names, queries):
    """Full gallery, excluding only the exact reference, official single target."""
    lookup = {n: i for i, n in enumerate(names)}
    score_array = scores.float().cpu().numpy()
    assert np.isfinite(score_array).all()
    output = []
    for row, q in zip(score_array, queries):
        row = row.copy()
        row[lookup[q['reference_image']]] = -np.inf
        order = np.argsort(-row, kind='stable')
        order = order[order != lookup[q['reference_image']]]
        target = lookup[q['target_image']]
        rank = int(np.flatnonzero(order == target)[0]) + 1
        assert q['reference_image'] not in [names[i] for i in order[:100]]
        output.append({**q, 'target_rank': rank,
                       'top100': [{'image': names[i], 'score': float(row[i])} for i in order[:100]]})
    return output


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--smoke', action='store_true')
    selection.add_argument('--development', action='store_true', help='evaluate all 292 frozen development queries; never held-out')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261026)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), 'GPU required for this pilot'
    torch.cuda.reset_peak_memory_stats()
    audit = json.loads((ROOT/'results/data_audit.json').read_text(encoding='utf-8'))
    split = json.loads((ROOT/'results/frozen_split.json').read_text(encoding='utf-8'))
    dataset_root = Path(audit['dataset_root'])
    annotations_path = dataset_root / 'meta_data/macir_meta_full.json'
    gallery_path = dataset_root / 'meta_data/image_ids.json'
    assert hashlib.sha256(annotations_path.read_bytes()).hexdigest() == split['metadata_sha256']
    assert hashlib.sha256(gallery_path.read_bytes()).hexdigest() == split['gallery_sha256']
    annotations = json.loads(annotations_path.read_text(encoding='utf-8'))
    names = json.loads(gallery_path.read_text(encoding='utf-8'))
    split_key = 'development_ids' if args.development else 'smoke_ids' if args.smoke else 'pilot_ids'
    query_ids = split[split_key]
    assert set(query_ids) <= set(split['development_ids'])
    assert not set(query_ids) & set(split['heldout_ids'])
    queries = [{'query_id': i, **annotations[i]} for i in query_ids]
    result_dir = ROOT / 'results' / ('development' if args.development else 'smoke' if args.smoke else 'pilot')
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT / 'weights/clip-vit-large-patch14'
    model = CLIPModel.from_pretrained(model_dir, torch_dtype=torch.float16, local_files_only=True).eval().to('cuda')
    assert model.config.text_config.hidden_act == 'quick_gelu'
    assert model.config.vision_config.hidden_act == 'quick_gelu'
    processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
    tokenizer = CLIPTokenizer.from_pretrained(model_dir, local_files_only=True)
    assert tokenizer('$', add_special_tokens=False)['input_ids'] == [259]
    config = {'model': 'openai/clip-vit-large-patch14', 'dtype': 'float16', 'processor': processor.to_dict(),
              'weight_sha256': json.loads((model_dir/'download_manifest.json').read_text())['files']['model.safetensors']['sha256'],
              'image_preprocessing': 'shared standard CLIP center crop, MA-CIR default', 'feature_format_version': 1}
    cache_key = feature_cache_key(names, split['gallery_sha256'], config)
    features, encoding_timing = image_features(model, processor, dataset_root, names, cache_key, args.batch_size, args.workers)
    lookup = {n: i for i, n in enumerate(names)}
    refs = features[[lookup[q['reference_image']] for q in queries]].to('cuda')
    gallery = F.normalize(features.float(), dim=-1).to('cuda')
    image_queries = F.normalize(refs.float(), dim=-1)
    captions = [q['relative_caption'] for q in queries]
    prompts = ['a photo of $ that ' + caption for caption in captions]

    def tokenize(texts):
        return tokenizer(texts, padding='max_length', max_length=77, truncation=True, return_tensors='pt')['input_ids'].to('cuda')

    def encode_text(texts):
        return F.normalize(torch.cat([model.get_text_features(input_ids=tokenize(texts[i:i+16])).float()
                                      for i in range(0, len(texts), 16)]), dim=-1)

    token_lengths = [len(tokenizer(t, add_special_tokens=True)['input_ids']) for t in prompts]
    print('TOKEN LENGTH MAX', max(token_lengths), 'TRUNCATED', sum(n > 77 for n in token_lengths), flush=True)
    text_queries = encode_text(captions)
    encoders = extract_functions(ROOT/'vendor/lincir/encode_with_pseudo_tokens.py', ['_make_causal_mask', 'encode_with_pseudo_tokens_HF'])
    spec = importlib.util.spec_from_file_location('upstream_lincir_models', ROOT/'vendor/lincir/models.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    method_features = {'image_only': image_queries, 'text_only': text_queries,
                       'equal_image_text': F.normalize(image_queries + text_queries, dim=-1)}
    query_seconds = {}
    for label, weight in [('lincir', ROOT/'weights/lincir/lincir_large.pt'), ('searle_xl', ROOT/'weights/searle/SEARLE_ViT-L14.pt')]:
        if not weight.exists():
            print('MISSING METHOD', label, flush=True)
            continue
        phi = module.Phi(768, 3072, 768, dropout=0.0).eval()
        checkpoint = torch.load(weight, map_location='cpu', weights_only=True)
        phi.load_state_dict(checkpoint['Phi'], strict=True)
        phi.to('cuda', dtype=torch.float16)
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = []
        for i in range(0, len(queries), 16):
            pseudo = phi(refs[i:i+16].to(torch.float16))
            output = encoders['encode_with_pseudo_tokens_HF'](model, tokenize(prompts[i:i+16]), pseudo)
            outputs.append(output.float())
        torch.cuda.synchronize()
        query_seconds[label] = time.perf_counter()-start
        method_features[label] = F.normalize(torch.cat(outputs), dim=-1)
        # Repeat the first batch; save numerical agreement, not just no-error status.
        repeated = encoders['encode_with_pseudo_tokens_HF'](model, tokenize(prompts[:16]), phi(refs[:16].to(torch.float16))).float()
        delta = float((F.normalize(repeated, dim=-1) - method_features[label][:16]).abs().max())
        assert delta < 1e-4, ('repeat mismatch', label, delta)
        print('METHOD', label, 'query_seconds', query_seconds[label], 'repeat_max_abs', delta, flush=True)
        del phi, checkpoint

    all_rows, all_metrics, score_matrices = {}, {}, {}
    for label, q_features in method_features.items():
        torch.cuda.synchronize()
        start = time.perf_counter()
        scores = q_features.float() @ gallery.T
        rows = rank_predictions(scores, names, queries)
        ranking_seconds = time.perf_counter()-start
        all_rows[label] = rows
        all_metrics[label] = {**metrics_from_rows(rows), 'ranking_wall_seconds': ranking_seconds}
        score_matrices[label] = scores.cpu()
        dump(result_dir/f'{label}_rankings.json', rows)
        print(label, all_metrics[label]['overall'], flush=True)
    torch.save({'query_ids': query_ids, 'names': names, 'scores': score_matrices}, result_dir/'scores.pt')
    torch.save({'query_ids': query_ids, 'features': {k:v.cpu() for k,v in method_features.items()}}, result_dir/'query_features.pt')
    diagnostics = {}
    if 'lincir' in all_rows and 'searle_xl' in all_rows:
        a, b = all_rows['lincir'], all_rows['searle_xl']
        diagnostics['top1_outcomes'] = dict(collections.Counter(
            'both' if x['target_rank']==1 and y['target_rank']==1 else
            'lincir_only' if x['target_rank']==1 else 'searle_only' if y['target_rank']==1 else 'neither'
            for x,y in zip(a,b)))
        diagnostics['union_top100_target_coverage_percent'] = 100*sum(min(x['target_rank'],y['target_rank'])<=100 for x,y in zip(a,b))/len(a)
        diagnostics['union_top100_is_oracle_coverage_not_achievable_score'] = True
    for label, rows in all_rows.items():
        diagnostics[label] = dict(collections.Counter('top1_correct' if r['target_rank']==1 else 'rank_2_to_100' if r['target_rank']<=100 else 'outside_top100' for r in rows))
    run = {'protocol': split['protocol'], 'scope': 'full frozen development split; no parameter search; no held-out evaluation' if args.development else 'development pilot only; no parameter search; no held-out evaluation',
           'query_ids': query_ids, 'n_queries': len(query_ids), 'gallery_size': len(names),
           'gallery_candidates_per_query': len(names)-1, 'cache_key': cache_key,
           'config': config, 'python': sys.version, 'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
           'gpu': torch.cuda.get_device_name(), 'platform': platform.platform(),
           'encoding_timing': encoding_timing, 'query_encoding_seconds': query_seconds,
           'query_encoding_excludes_reference_image_encoding': True,
           'token_truncation_count': sum(n > 77 for n in token_lengths),
           'peak_allocated_MiB': torch.cuda.max_memory_allocated()/2**20,
           'peak_reserved_MiB': torch.cuda.max_memory_reserved()/2**20}
    dump(result_dir/'metrics.json', all_metrics)
    dump(result_dir/'diagnostics.json', diagnostics)
    dump(result_dir/'run.json', run)
    print('COMPLETE', str(result_dir), flush=True)


if __name__ == '__main__':
    # Keep the system awake only for this process; do not change power settings.
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        check_ac_power()
        main()
    finally:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
