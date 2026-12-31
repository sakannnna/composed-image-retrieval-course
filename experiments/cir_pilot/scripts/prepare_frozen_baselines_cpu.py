"""Build the authorized frozen MA-CIR held-out baseline, reusing image features.

No image encoding, training, or threshold selection. CPU is the default;
--device cuda is reserved for the explicitly authorized GPU baseline run.
The text/Phi computation uses the existing pretrained weights in float16.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
from run_pilot import ROOT, dump, extract_functions, rank_predictions, metrics_from_rows, check_ac_power
import torch
import torch.nn.functional as F
from transformers import CLIPTextModelWithProjection, CLIPTokenizer


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results/固定验证_20261118/baselines/macir_heldout')
    parser.add_argument('--methods', nargs='+', choices=['lincir','searle_xl'], default=['lincir'])
    parser.add_argument('--parity-only', action='store_true')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.device == 'cuda':
        check_ac_power()
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()
    split = read(ROOT/'results/frozen_split.json')
    audit = read(ROOT/'results/data_audit.json')
    dataset = Path(audit['dataset_root'])
    ann_path = dataset/'meta_data/macir_meta_full.json'
    image_path = dataset/'meta_data/image_ids.json'
    assert hashlib.sha256(ann_path.read_bytes()).hexdigest() == split['metadata_sha256']
    assert hashlib.sha256(image_path.read_bytes()).hexdigest() == split['gallery_sha256']
    annotations, names = read(ann_path), read(image_path)
    ids = split['heldout_ids']
    assert len(ids) == len(set(ids)) == 1621
    assert not set(ids) & set(split['development_ids'])
    dev_run = read(ROOT/'results/development/run.json')
    image_cache = ROOT/'cache'/dev_run['cache_key']/'features.pt'
    cached = torch.load(image_cache, map_location='cpu', weights_only=True)
    assert cached['names'] == names and len(names) == 2298
    features = cached['features'].float()
    lookup = {name:i for i,name in enumerate(names)}
    gallery = F.normalize(features, dim=-1).to(args.device)
    model_dir = ROOT/'weights/clip-vit-large-patch14'
    model = CLIPTextModelWithProjection.from_pretrained(model_dir, torch_dtype=torch.float16, local_files_only=True).eval().to(args.device)
    assert next(model.parameters()).device.type == args.device
    assert model.config.hidden_act == 'quick_gelu'
    tokenizer = CLIPTokenizer.from_pretrained(model_dir, local_files_only=True)
    assert tokenizer('$', add_special_tokens=False)['input_ids'] == [259]
    encoders = extract_functions(ROOT/'vendor/lincir/encode_with_pseudo_tokens.py', ['_make_causal_mask','encode_with_pseudo_tokens_HF'])
    spec = importlib.util.spec_from_file_location('frozen_upstream_phi', ROOT/'vendor/lincir/models.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    previous = torch.load(ROOT/'results/development/query_features.pt', map_location='cpu', weights_only=True)
    parity_ids = previous['query_ids'][:16]
    queries = [{'query_id':qid, **annotations[qid]} for qid in ids]
    all_features, all_metrics, parity, timing = {}, {}, {}, {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        weight = ROOT/('weights/lincir/lincir_large.pt' if method == 'lincir' else 'weights/searle/SEARLE_ViT-L14.pt')
        phi = module.Phi(768,3072,768,dropout=0.0).eval()
        phi.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True)['Phi'], strict=True)
        phi = phi.to(device=args.device, dtype=torch.float16)

        def encode(query_ids):
            captions = ['a photo of $ that '+annotations[q]['relative_caption'] for q in query_ids]
            tokens = tokenizer(captions, padding='max_length', max_length=77, truncation=True, return_tensors='pt')['input_ids'].to(args.device)
            refs = features[[lookup[annotations[q]['reference_image']] for q in query_ids]].to(device=args.device, dtype=torch.float16)
            return F.normalize(encoders['encode_with_pseudo_tokens_HF'](model, tokens, phi(refs)).float(), dim=-1)

        tick = time.perf_counter()
        check = encode(parity_ids)
        prior = previous['features'][method][:len(parity_ids)].float().to(args.device)
        delta = float((check-prior).abs().max())
        cosine = (check*prior).sum(-1)
        check_orders = (check @ gallery.T).argsort(dim=-1, descending=True)
        prior_orders = (prior @ gallery.T).argsort(dim=-1, descending=True)
        parity[method] = {'development_ids':parity_ids,'n':len(parity_ids),
                          'max_feature_abs_difference':delta,'min_query_cosine':float(cosine.min()),
                          'raw_gallery_top1_matches':int((check_orders[:,0]==prior_orders[:,0]).sum()),
                          'device':args.device,'encoding_seconds':time.perf_counter()-tick,
                          'scope':'Numerical device parity check on pre-existing development queries; no held-out parameter selection.'}
        dump(args.output_dir/f'{args.device}_parity.json', parity)
        print('PARITY', method, json.dumps(parity[method]), flush=True)
        assert float(cosine.min()) > 0.999, 'Text encoding differs materially from cached development features; stop for review'
        if args.parity_only:
            continue
        tick = time.perf_counter()
        chunks=[]
        for start in range(0,len(ids),args.batch_size):
            if args.device == 'cuda':
                check_ac_power()
            chunks.append(encode(ids[start:start+args.batch_size]))
            if start % 160 == 0 or start+args.batch_size >= len(ids):
                print('ENCODE',args.device,method,min(start+args.batch_size,len(ids)),'/',len(ids),'elapsed',round(time.perf_counter()-tick,2),flush=True)
        qfeatures = torch.cat(chunks)
        if args.device == 'cuda':
            torch.cuda.synchronize()
        timing[method] = time.perf_counter()-tick
        scores = qfeatures @ gallery.T
        rows = rank_predictions(scores, names, queries)
        assert all(r['reference_image'] not in [p['image'] for p in r['top100']] for r in rows)
        dump(args.output_dir/f'{method}_rankings.json', rows)
        all_metrics[method] = metrics_from_rows(rows)
        all_features[method] = qfeatures.cpu()
        print('RANKED',method,len(rows),'queries',flush=True)
        del phi
    if not args.parity_only:
        torch.save({'query_ids':ids,'features':all_features}, args.output_dir/'query_features.pt')
        dump(args.output_dir/'metrics.json', all_metrics)
        dump(args.output_dir/'run.json', {'query_ids':ids,'n_queries':len(ids),'gallery_size':len(names),
             'gallery_candidates_per_query':len(names)-1,'device':args.device,'threads':4,'dtype':'float16 text/Phi; float32 scoring',
             'scope':'Authorized fixed MA-CIR held-out validation; no tuning on held-out data',
             'reference_filtering':'exact reference excluded, matching original MA-CIR protocol',
             'image_cache':str(image_cache.resolve()),'image_cache_reused':True,'new_image_encoding':False,
             'methods':args.methods,'query_encoding_seconds':timing,'device_parity':parity,
             'metadata_sha256':split['metadata_sha256'],'gallery_sha256':split['gallery_sha256'],
             'ranking_rule':'full 2298-image gallery; remove exact reference; stable descending score; labels used after ordering',
             'wall_seconds':time.perf_counter()-started})
    print('COMPLETE',str(args.output_dir),flush=True)


if __name__ == '__main__':
    main()
