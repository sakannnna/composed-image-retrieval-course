"""Verify full CIRCO assets without expanding 123k JPEGs onto disk."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/circo'


def prepare():
    checks = {}
    for name, expected in [('unlabeled2017.zip', '7ebc562819fdb32847aab79530457326'),
                           ('image_info_unlabeled2017.zip', 'ede38355d5c3e5251bb7f8b68e2c068f')]:
        path = DATA / name
        md5 = hashlib.md5()
        sha = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8 << 20), b''):
                md5.update(block)
                sha.update(block)
        assert md5.hexdigest() == expected, (name, md5.hexdigest())
        checks[name] = {'bytes': path.stat().st_size, 'md5': md5.hexdigest(), 'sha256': sha.hexdigest()}
        print('CHECKSUM PASS', name, flush=True)
    meta_path = DATA/'COCO2017_unlabeled/annotations/image_info_unlabeled2017.json'
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DATA/'image_info_unlabeled2017.zip') as z:
        member, = [n for n in z.namelist() if n.endswith('/image_info_unlabeled2017.json')]
        meta_path.write_bytes(z.read(member))
    (DATA/'annotations').mkdir(exist_ok=True)
    shutil.copyfile(ROOT/'vendor/circo/annotations/val.json', DATA/'annotations/val.json')
    queries = json.loads((DATA/'annotations/val.json').read_text())
    images = json.loads(meta_path.read_text())['images']
    ids = {im['id'] for im in images}
    assert len(images) == len(ids) == 123403
    with zipfile.ZipFile(DATA/'unlabeled2017.zip') as z:
        members = [n for n in z.namelist() if n.endswith('.jpg')]
        assert len(members) == len(set(members)) == len(images)
        assert set(members) == {'unlabeled2017/'+im['file_name'] for im in images}
    assert len(queries) == 220
    assert [q['id'] for q in queries] == list(range(220))
    for q in queries:
        assert q['reference_img_id'] in ids
        assert q['target_img_id'] == q['gt_img_ids'][0]
        assert len(set(q['gt_img_ids'])) == len(q['gt_img_ids']) > 0
        assert set(q['gt_img_ids']) <= ids
    report = {'source': 'https://scidata.sjtu.edu.cn/records/7rp0x-d6e31',
              'supplementary_download_source': 'https://s3.amazonaws.com/images.cocodataset.org/zips/unlabeled2017.zip',
              'download_strategy': 'mirror plus resumable official S3 ranges; assembled file must match published MD5',
              'files': checks,
              'metadata_sha256': hashlib.sha256(meta_path.read_bytes()).hexdigest(),
              'annotations_sha256': hashlib.sha256((DATA/'annotations/val.json').read_bytes()).hexdigest(),
              'images': len(images), 'queries': len(queries),
              'mean_annotated_positives': sum(len(q['gt_img_ids']) for q in queries)/len(queries),
              'storage': 'JPEGs read directly from verified ZIP; CRC and decoding checked during feature extraction'}
    out = ROOT/'results/circo/data_audit.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    prepare()
