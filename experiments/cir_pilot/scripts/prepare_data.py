"""Validate MA-CIR and freeze a source-family split before seeing model scores."""
import collections
import concurrent.futures
import hashlib
import json
import random
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SEED = 20261026


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def family(name):
    return name.split('_edit_')[0] if '_edit_' in name else Path(name).stem


def main():
    archive = DATA / 'MACIR_dataset.zip'
    assert zipfile.is_zipfile(archive), 'MA-CIR archive is missing or incomplete'
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        print('ARCHIVE', len(infos), 'files', sum(i.file_size for i in infos), 'uncompressed bytes', flush=True)
        for info in infos:
            out = (DATA / info.filename).resolve()
            if not out.is_relative_to(DATA.resolve()):
                raise ValueError('Archive path outside data folder')
            if info.is_dir():
                continue
            # Extraction checks member CRC; reruns reuse correctly sized members.
            if not out.exists() or out.stat().st_size != info.file_size:
                z.extract(info, DATA)
    candidates = list(DATA.rglob('macir_meta_full.json'))
    assert len(candidates) == 1, candidates
    metadata_path = candidates[0]
    dataset = metadata_path.parent.parent
    triplets = json.loads(metadata_path.read_text(encoding='utf-8'))
    gallery_path = dataset / 'meta_data/image_ids.json'
    names = json.loads(gallery_path.read_text(encoding='utf-8'))
    print('DATASET', str(dataset), 'queries', len(triplets), 'gallery', len(names), flush=True)
    assert len(names) == len(set(names)), 'Duplicate gallery filenames'
    gallery = set(names)
    required = {'reference_image', 'target_image', 'relative_caption', 'composition_type', 'condition_type'}
    for i, row in enumerate(triplets):
        assert required <= row.keys(), (i, row.keys())
        assert row['reference_image'] in gallery, (i, 'missing reference')
        assert row['target_image'] in gallery, (i, 'missing target')
        assert row['reference_image'] != row['target_image'], (i, 'target equals reference')
        assert row['relative_caption'].strip(), (i, 'empty caption')
    missing = [n for n in names if not (dataset / 'images' / n).is_file()]
    assert not missing, missing[:10]

    def check_image(name):
        try:
            with Image.open(dataset / 'images' / name) as im:
                size = im.size
                im.verify()
            return {'name': name, 'size': size, 'ok': True}
        except Exception as e:
            return {'name': name, 'ok': False, 'error': repr(e)}

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        checked = list(pool.map(check_image, names))
    bad = [r for r in checked if not r['ok']]
    assert not bad, bad[:10]
    print('IMAGE HEADERS/STRUCTURES VERIFIED', len(checked), flush=True)

    # Connected source families: shared references/targets cannot straddle splits.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    for row in triplets:
        union(family(row['reference_image']), family(row['target_image']))
    groups = collections.defaultdict(list)
    for i, row in enumerate(triplets):
        groups[find(family(row['reference_image']))].append(i)
    dev, holdout = [], []
    for group, ids in sorted(groups.items()):
        value = int(hashlib.sha256(f'{SEED}:{group}'.encode()).hexdigest()[:16], 16)
        (dev if value % 5 == 0 else holdout).extend(ids)
    assert dev and holdout
    assert not ({find(family(triplets[i]['reference_image'])) for i in dev} & {find(family(triplets[i]['reference_image'])) for i in holdout})
    rng = random.Random(SEED)
    strata = collections.defaultdict(list)
    for i in sorted(dev):
        r = triplets[i]
        strata[(r['condition_type'], r['composition_type'])].append(i)
    for ids in strata.values():
        rng.shuffle(ids)
    sample = []
    # Deterministic balanced pilot; no outcomes enter this selection.
    while len(sample) < min(100, len(dev)):
        for key in sorted(strata):
            if strata[key] and len(sample) < min(100, len(dev)):
                sample.append(strata[key].pop())
    split = {
        'seed': SEED,
        'protocol': 'course-internal, source-family grouped ~20% development / ~80% held-out queries; full gallery unchanged',
        'metadata_sha256': hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        'gallery_sha256': hashlib.sha256(gallery_path.read_bytes()).hexdigest(),
        'group_definition': 'connected reference/target filename prefixes before _edit_, otherwise filename stem',
        'development_ids': sorted(dev), 'heldout_ids': sorted(holdout),
        'pilot_ids': sample, 'smoke_ids': sample[:20],
        'heldout_not_evaluated_in_pilot': True,
    }
    split_path = ROOT / 'results/frozen_split.json'
    if split_path.exists():
        assert json.loads(split_path.read_text(encoding='utf-8')) == split, 'Do not overwrite an existing different split'
    dump(split_path, split)
    report = {
        'dataset_root': str(dataset.resolve()), 'archive_bytes': archive.stat().st_size,
        'uncompressed_bytes': sum(i.file_size for i in infos),
        'queries': len(triplets), 'gallery_images': len(names), 'verified_images': len(checked),
        'image_validation': 'Pillow verify for all files; complete pixel decoding happens during feature extraction',
        'condition_counts': dict(collections.Counter(r['condition_type'] for r in triplets)),
        'composition_counts': dict(collections.Counter(r['composition_type'] for r in triplets)),
        'source_family_groups': len(groups), 'development_queries': len(dev), 'heldout_queries': len(holdout),
        'pilot_queries': len(sample),
        'pilot_condition_counts': dict(collections.Counter(triplets[i]['condition_type'] for i in sample)),
        'pilot_composition_counts': dict(collections.Counter(triplets[i]['composition_type'] for i in sample)),
        'image_size_counts': {str(k): v for k, v in collections.Counter(tuple(r['size']) for r in checked).most_common(10)},
        'metadata_sha256': split['metadata_sha256'], 'gallery_sha256': split['gallery_sha256'],
    }
    dump(ROOT / 'results/data_audit.json', report)
    print(json.dumps(report, ensure_ascii=True, indent=2), flush=True)
    print('FIRST THREE ANNOTATIONS', json.dumps(triplets[:3], ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
