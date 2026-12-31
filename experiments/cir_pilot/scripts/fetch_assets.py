"""Fetch pinned public model assets, mirror first, with authoritative hashes.

No repository code is executed here. Partial downloads can be resumed.
"""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(url):
    with urllib.request.urlopen(url, timeout=40) as response:
        return json.load(response)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(urls, path, expected=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (not expected or sha256(path) == expected):
        print('REUSE', path.name, flush=True)
        return
    partial = path.with_name(path.name + '.part')
    errors = []
    for url in urls:
        for attempt in range(2):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                headers = {'User-Agent': 'CIR-course-pilot/1.0'}
                if offset:
                    headers['Range'] = f'bytes={offset}-'
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                    if 'text/html' in r.headers.get('Content-Type', ''):
                        raise RuntimeError('Received HTML instead of model asset')
                    if offset and r.status != 206:
                        offset = 0
                    elif offset and not r.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise RuntimeError('Unexpected resume Content-Range')
                    length = int(r.headers.get('Content-Length', 0))
                    total = offset + length
                    done, last, start = offset, time.monotonic(), time.monotonic()
                    print('FETCH', path.name, 'source', url.split('/')[2], 'offset', offset, 'total', total, flush=True)
                    with partial.open('ab' if offset else 'wb') as out:
                        while chunk := r.read(2 << 20):
                            out.write(chunk)
                            done += len(chunk)
                            if time.monotonic() - last > 20:
                                print(path.name, round(done / 1e6, 1), '/', round(total / 1e6, 1), 'MB', round((done-offset)/1e6/(time.monotonic()-start), 2), 'MB/s', flush=True)
                                last = time.monotonic()
                    if length and done != total:
                        raise RuntimeError(f'Incomplete response: {done}/{total}')
                digest = sha256(partial)
                if expected and digest != expected:
                    raise RuntimeError('SHA256 mismatch; keeping partial for inspection')
                partial.replace(path)
                print('VERIFIED', path.name, digest, flush=True)
                return
            except Exception as e:
                errors.append(f'{url.split("/")[2]}: {type(e).__name__}: {e}')
                print('RETRY', errors[-1], flush=True)
    raise RuntimeError('; '.join(errors))


def hf_assets(repo, dest, names):
    # Metadata from the original repository; binary from mirror or original.
    meta = read_json(f'https://huggingface.co/api/models/{repo}?blobs=true')
    revision = meta['sha']
    files = {f['rfilename']: f for f in meta['siblings']}
    manifest = {'repo': repo, 'revision': revision, 'files': {}}
    if 'WEIGHTS' in names:
        names = [n for n in names if n != 'WEIGHTS'] + [('model.safetensors' if 'model.safetensors' in files else 'pytorch_model.bin')]
    for name in names:
        if name not in files:
            print('OPTIONAL ABSENT', name, flush=True)
            continue
        f = files[name]
        digest = f.get('lfs', {}).get('sha256')
        urls = [f'https://{host}/{repo}/resolve/{revision}/{name}' for host in ('hf-mirror.com', 'huggingface.co')]
        fetch(urls, dest / name, digest)
        manifest['files'][name] = {'sha256': sha256(dest / name), 'size': (dest / name).stat().st_size, 'authoritative_sha256': digest}
    (dest / 'download_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('asset', choices=['clip', 'lincir', 'tokenizer'])
    args = p.parse_args()
    if args.asset == 'clip':
        hf_assets('openai/clip-vit-large-patch14', ROOT / 'weights/clip-vit-large-patch14', ['config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.json', 'merges.txt', 'WEIGHTS'])
    elif args.asset == 'lincir':
        hf_assets('navervision/zeroshot-cir-models', ROOT / 'weights/lincir', ['lincir_large.pt'])
    else:
        hf_assets('stabilityai/stable-diffusion-xl-base-1.0', ROOT / 'weights/sdxl-tokenizer', ['tokenizer_2/tokenizer_config.json', 'tokenizer_2/special_tokens_map.json', 'tokenizer_2/vocab.json', 'tokenizer_2/merges.txt'])
