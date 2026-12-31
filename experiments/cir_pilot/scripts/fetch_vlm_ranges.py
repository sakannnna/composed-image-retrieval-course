"""Pinned, resumable Qwen VL download; run only AFTER stopping the serial writer.

Retains its model.safetensors.part prefix unchanged. Bounded responses are checked
before any bytes are appended; the assembled file must match authoritative SHA256.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

from fetch_assets import ROOT, sha256, read_json

REPO = 'Qwen/Qwen3-VL-2B-Instruct'
REVISION = '89644892e4d85e24eaac8bacfd4f463576704203'
TOTAL = 4255140312
EXPECTED = '7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0'
DEST = ROOT/'weights/Qwen3-VL-2B-Instruct'
CONFIG_FILES = ['config.json', 'generation_config.json', 'preprocessor_config.json',
                'video_preprocessor_config.json', 'tokenizer_config.json',
                'chat_template.json', 'merges.txt', 'vocab.json', 'tokenizer.json']


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6, choices=range(1, 9))
    parser.add_argument('--chunk-mib', type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.chunk_mib <= 64:
        raise ValueError('chunk-mib must be 1..64')
    final = DEST/'model.safetensors'
    if final.exists():
        assert final.stat().st_size == TOTAL and sha256(final) == EXPECTED
        print('REUSE VERIFIED', final.name, flush=True)
        return
    prefix = DEST/'model.safetensors.part'
    folder = DEST/'model_download_chunks'
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder/'download.lock'
    # Prevent two instances of this downloader. The legacy serial writer must be
    # stopped explicitly before invocation; it does not share this lock protocol.
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        size = prefix.stat().st_size if prefix.exists() else 0
        assert 0 <= size <= TOTAL
        time.sleep(0.5)
        assert (prefix.stat().st_size if prefix.exists() else 0) == size, 'Serial download still writing'
        prefix_hash = sha256(prefix) if size else hashlib.sha256(b'').hexdigest()
        info = {'repo': REPO, 'revision': REVISION, 'total': TOTAL,
                'expected_sha256': EXPECTED, 'prefix_bytes': size,
                'prefix_sha256': prefix_hash, 'chunk_bytes': args.chunk_mib*1024**2}
        manifest_path = folder/'manifest.json'
        if manifest_path.exists():
            assert json.loads(manifest_path.read_text()) == info, 'Prefix/config changed; inspect existing chunks'
        else:
            atomic_json(manifest_path, info)
        tasks = [(a, min(a+info['chunk_bytes'], TOTAL)-1)
                 for a in range(size, TOTAL, info['chunk_bytes'])]

        def fetch(bounds):
            a, b = bounds
            completed = folder/f'{a:012d}-{b:012d}.bin'
            part = completed.with_suffix('.part')
            length = b-a+1
            if completed.exists():
                assert completed.stat().st_size == length
                return length
            for attempt in range(8):
                try:
                    offset = part.stat().st_size if part.exists() else 0
                    assert offset <= length, 'Oversized chunk; manual inspection required'
                    if offset == length:
                        part.replace(completed)
                        return length
                    start = a+offset
                    # Alternate source after failures, preserving valid chunk prefixes.
                    host = ('hf-mirror.com', 'huggingface.co')[attempt % 2]
                    url = (f'https://{host}/{REPO}/resolve/{REVISION}/model.safetensors'
                           f'?cir_range={start}-{b}&attempt={attempt}')
                    req = urllib.request.Request(url, headers={
                        'Range': f'bytes={start}-{b}', 'Accept-Encoding': 'identity',
                        'User-Agent': 'CIR-course-pilot/1.0'})
                    with urllib.request.urlopen(req, timeout=35) as r:
                        assert r.status == 206, f'Expected 206, got {r.status}'
                        assert r.headers.get('Content-Range') == f'bytes {start}-{b}/{TOTAL}', 'Range mismatch'
                        if r.headers.get('Content-Length') is not None:
                            assert int(r.headers['Content-Length']) == b-start+1
                        remaining = b-start+1
                        with part.open('ab') as out:
                            while remaining:
                                block = r.read(min(1<<20, remaining))
                                if not block:
                                    raise EOFError('Incomplete bounded response')
                                out.write(block)
                                remaining -= len(block)
                    assert part.stat().st_size == length
                    part.replace(completed)
                    return length
                except Exception as exc:
                    print('RETRY', a, 'attempt', attempt+1, type(exc).__name__, str(exc), flush=True)
                    if attempt == 7:
                        raise
                    time.sleep(min(attempt+1, 4))

        def completed_bytes():
            return size + sum(p.stat().st_size for p in folder.glob('*.bin'))

        initial = completed_bytes()
        started = last = time.monotonic()
        print('RANGE START', 'prefix', size, 'workers', args.workers, 'chunks', len(tasks), flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fetch, task) for task in tasks]
            for future in concurrent.futures.as_completed(futures):
                future.result()
                now = time.monotonic()
                if now-last >= 10 or completed_bytes() == TOTAL:
                    done = completed_bytes()
                    print('RANGE PROGRESS', round(done/1e6, 1), '/', round(TOTAL/1e6, 1),
                          'MB', round((done-initial)/1e6/(now-started), 2), 'new MB/s', flush=True)
                    last = now
        assert (prefix.stat().st_size if prefix.exists() else 0) == size, 'Prefix writer changed file'
        assert (sha256(prefix) if size else hashlib.sha256(b'').hexdigest()) == prefix_hash
        assembled = DEST/'model.safetensors.assembled'
        digest = hashlib.sha256()
        with assembled.open('wb') as out:
            paths = ([prefix] if size else []) + [folder/f'{a:012d}-{b:012d}.bin' for a, b in tasks]
            for item in paths:
                with item.open('rb') as src:
                    for block in iter(lambda: src.read(8<<20), b''):
                        out.write(block)
                        digest.update(block)
        assert assembled.stat().st_size == TOTAL
        assert digest.hexdigest() == EXPECTED, 'SHA256 mismatch; retained all files for inspection'
        assembled.replace(final)
        # Same schema as fetch_assets.hf_assets; do not include temporary chunks.
        manifest = {'repo': REPO, 'revision': REVISION, 'files': {}}
        for name in CONFIG_FILES + ['model.safetensors']:
            item = DEST/name
            if item.exists():
                manifest['files'][name] = {'sha256': sha256(item), 'size': item.stat().st_size,
                    'authoritative_sha256': EXPECTED if name == 'model.safetensors' else None}
        atomic_json(DEST/'download_manifest.json', manifest)
        print('COMPLETE VERIFIED SHA256', EXPECTED, flush=True)
        print('Original prefix and chunks retained for safe cleanup after caller review.', flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
