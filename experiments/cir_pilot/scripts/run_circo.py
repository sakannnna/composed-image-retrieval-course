"""Full-gallery CIRCO public validation, frozen pretrained methods, no tuning.

Uses shared standard CLIP center crop (not SEARLE targetpad). Reference images
remain in the gallery, matching official CIRCO/LinCIR evaluation.
"""
import argparse
import ctypes
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
import zipfile

from run_pilot import (ROOT, check_ac_power, dump, extract_functions, torch, np,
                       F, Image, Dataset, DataLoader, CLIPModel,
                       CLIPImageProcessor, CLIPTokenizer)

DATA = ROOT/'data/circo'
OUT = ROOT/'results/circo'


class ZipGallery(Dataset):
    def __init__(self, images, processor, offset):
        self.images, self.processor, self.offset = images, processor, offset
        self.archive = None

    def __len__(self):
        return len(self.images)-self.offset

    def __getitem__(self, idx):
        if self.archive is None:
            self.archive = zipfile.ZipFile(DATA/'unlabeled2017.zip')
        content = self.archive.read('unlabeled2017/'+self.images[idx+self.offset]['file_name'])
        with Image.open(io.BytesIO(content)) as im:
            return self.processor(images=im.convert('RGB'), return_tensors='pt')['pixel_values'][0]


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    dump(tmp, obj)
    tmp.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    check_ac_power()
    torch.set_num_threads(4)
    torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()
    audit = json.loads((OUT/'data_audit.json').read_text())
    meta = DATA/'COCO2017_unlabeled/annotations/image_info_unlabeled2017.json'
    ann = DATA/'annotations/val.json'
    assert hashlib.sha256(meta.read_bytes()).hexdigest() == audit['metadata_sha256']
    assert hashlib.sha256(ann.read_bytes()).hexdigest() == audit['annotations_sha256']
    images = json.loads(meta.read_text())['images']
    queries = json.loads(ann.read_text())
    ids = np.array([im['id'] for im in images])
    lookup = {int(n): i for i, n in enumerate(ids)}
    model_dir = ROOT/'weights/clip-vit-large-patch14'
    model = CLIPModel.from_pretrained(model_dir, torch_dtype=torch.float16, local_files_only=True).eval().cuda()
    processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
    tokenizer = CLIPTokenizer.from_pretrained(model_dir, local_files_only=True)
    assert tokenizer('$', add_special_tokens=False)['input_ids'] == [259]
    config = {'image_preprocessing': 'shared standard CLIP center crop; not SEARLE targetpad',
              'model': 'openai/clip-vit-large-patch14', 'dtype': 'float16',
              'processor': processor.to_dict(), 'metadata_sha256': audit['metadata_sha256'],
              'archive_md5': audit['files']['unlabeled2017.zip']['md5'],
              'weights_sha256': json.loads((model_dir/'download_manifest.json').read_text())['files']['model.safetensors']['sha256']}
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    cache = ROOT/'cache'/('circo_'+key)
    cache.mkdir(parents=True, exist_ok=True)
    progress_file = cache/'progress.json'
    feature_file = cache/'features.npy'
    if progress_file.exists():
        progress = json.loads(progress_file.read_text())
        features = np.lib.format.open_memmap(feature_file, mode='r+')
        assert features.shape == (len(ids), 768)
    else:
        features = np.lib.format.open_memmap(feature_file, mode='w+', dtype='float32', shape=(len(ids), 768))
        progress = {'completed': 0, 'gallery_wall_seconds': 0.0}
    offset = progress['completed']
    print('CACHE', cache, 'RESUME', offset, '/', len(ids), flush=True)
    loader = (DataLoader(ZipGallery(images, processor, offset), batch_size=args.batch_size,
                         shuffle=False, num_workers=args.workers, pin_memory=True)
              if offset < len(ids) else ())
    start = last = time.perf_counter()
    previous_seconds = progress['gallery_wall_seconds']
    for pixels in loader:
        check_ac_power()
        encoded = model.get_image_features(pixel_values=pixels.cuda().half()).float().cpu().numpy()
        assert np.isfinite(encoded).all()
        features[offset:offset+len(encoded)] = encoded
        offset += len(encoded)
        if time.perf_counter()-last >= 20 or offset == len(ids):
            features.flush()
            progress = {'completed': offset, 'total': len(ids),
                        'gallery_wall_seconds': previous_seconds+time.perf_counter()-start,
                        'batch_size': args.batch_size, 'workers': args.workers,
                        'peak_allocated_MiB': torch.cuda.max_memory_allocated()/2**20,
                        'peak_reserved_MiB': torch.cuda.max_memory_reserved()/2**20}
            atomic_json(progress_file, progress)
            print('ENCODE', json.dumps(progress), flush=True)
            last = time.perf_counter()
    assert offset == len(ids)
    refs = torch.from_numpy(np.array(features[[lookup[q['reference_img_id']] for q in queries]])).cuda()
    gallery = F.normalize(torch.from_numpy(np.array(features)), dim=-1).cuda()

    def tokenize(texts):
        return tokenizer(texts, padding='max_length', max_length=77, truncation=True, return_tensors='pt')['input_ids'].cuda()

    captions = [q['relative_caption'] for q in queries]
    prompts = ['a photo of $ that '+c for c in captions]
    lengths = [len(tokenizer(p)['input_ids']) for p in prompts]
    text = F.normalize(torch.cat([model.get_text_features(input_ids=tokenize(captions[i:i+16])).float()
                                 for i in range(0,len(queries),16)]),dim=-1)
    image = F.normalize(refs,dim=-1)
    methods = {'image_only': image, 'text_only': text, 'equal_image_text': F.normalize(image+text,dim=-1)}
    encoders = extract_functions(ROOT/'vendor/lincir/encode_with_pseudo_tokens.py', ['_make_causal_mask','encode_with_pseudo_tokens_HF'])
    spec = importlib.util.spec_from_file_location('upstream_phi',ROOT/'vendor/lincir/models.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for label,path in [('lincir','lincir/lincir_large.pt'),('searle_xl','searle/SEARLE_ViT-L14.pt')]:
        phi = module.Phi(768,3072,768,dropout=0.0).eval()
        phi.load_state_dict(torch.load(ROOT/'weights'/path,map_location='cpu',weights_only=True)['Phi'],strict=True)
        phi.cuda().half()
        outputs = [encoders['encode_with_pseudo_tokens_HF'](model,tokenize(prompts[i:i+16]),phi(refs[i:i+16].half())).float()
                   for i in range(0,len(queries),16)]
        methods[label] = F.normalize(torch.cat(outputs),dim=-1)
        del phi
    torch.save({k:v.cpu() for k,v in methods.items()}, OUT/'query_features.pt')
    sys.path.insert(0,str(ROOT/'vendor/circo/src'))
    from evaluation import compute_metrics
    metrics = {}
    for label,qfeatures in methods.items():
        rows, predictions = [], {}
        for idx,q in enumerate(queries):
            scores = (qfeatures[idx:idx+1] @ gallery.T)[0].cpu().numpy()
            order = np.argsort(-scores,kind='stable')
            ranked_ids = ids[order]
            top = ranked_ids[:100].tolist()
            predictions[str(q['id'])] = top[:50]
            inverse = np.empty(len(ids),dtype=np.int64)
            inverse[order] = np.arange(1,len(ids)+1)
            gt_ranks = [int(inverse[lookup[g]]) for g in q['gt_img_ids']]
            hits = np.isin(ranked_ids[:50],q['gt_img_ids'])
            precision = np.cumsum(hits)*hits/np.arange(1,51)
            rows.append({**q,'positive_ranks':gt_ranks,'top100':top,
                         'top100_scores':scores[order[:100]].tolist(),
                         'ap':{str(k):float(precision[:k].sum()/min(len(gt_ranks),k)) for k in (5,10,25,50)}})
        official_map, official_recall, semantic = compute_metrics(DATA,predictions,[5,10,25,50])
        for k in (5,10,25,50):
            assert abs(np.mean([r['ap'][str(k)] for r in rows])-official_map[k]) < 1e-10
        metrics[label] = {**{f'mAP@{k}':v*100 for k,v in official_map.items()},
                          **{f'single_target_R@{k}':v*100 for k,v in official_recall.items()},
                          'any_annotated_positive_top1_percent':100*np.mean([r['top100'][0] in r['gt_img_ids'] for r in rows]),
                          'semantic_mAP@10':{k:v*100 for k,v in semantic.items()}}
        dump(OUT/f'{label}_rankings.json',rows)
        dump(OUT/f'{label}_predictions.json',predictions)
        print(label,json.dumps(metrics[label]),flush=True)
    dump(OUT/'metrics.json',metrics)
    dump(OUT/'run.json',{'config':config,'cache_key':key,'queries':len(queries),'gallery':len(ids),
                        'scope':'CIRCO full public validation only; no tuning, no hidden test',
                        'reference_filtering':'none, matching upstream CIRCO and LinCIR',
                        'verification':'all four mAP values checked against unmodified official CIRCO scorer',
                        'gallery_encoding':progress,'truncated_prompts':sum(n>77 for n in lengths),
                        'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,
                        'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20})
    print('COMPLETE CIRCO',flush=True)


if __name__ == '__main__':
    if os.name == 'nt': ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try: main()
    finally:
        if os.name == 'nt': ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
