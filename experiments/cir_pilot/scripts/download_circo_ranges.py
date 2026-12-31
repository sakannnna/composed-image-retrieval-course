"""Resumable bounded-range fallback after non-resumable mirror disconnects."""
import concurrent.futures
import ctypes
import hashlib
import json
import os
import time
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/circo'
TOTAL = 20126613414
URL = 'https://s3.amazonaws.com/images.cocodataset.org/zips/unlabeled2017.zip'
EXPECTED = '7ebc562819fdb32847aab79530457326'


def main():
    final = DATA/'unlabeled2017.zip'
    if final.exists(): return
    folder = DATA/'download_chunks'
    folder.mkdir(exist_ok=True)
    prefix = DATA/'unlabeled2017.zip.part'
    manifest = folder/'manifest.json'
    if manifest.exists():
        info = json.loads(manifest.read_text())
        assert prefix.stat().st_size == info['prefix_bytes']
    else:
        info = {'prefix_bytes':prefix.stat().st_size if prefix.exists() else 0,
                'chunk_bytes':16*1024**2,'total':TOTAL,'source':URL,'expected_md5':EXPECTED}
        manifest.write_text(json.dumps(info,indent=2))
    tasks = [(start,min(start+info['chunk_bytes'],TOTAL)-1) for start in range(info['prefix_bytes'],TOTAL,info['chunk_bytes'])]
    stop_mirror = threading.Event()

    def mirror_help():
        if os.environ.get('CIRCO_MIRROR_HELP') == '0':return
        # The mirror ignores Range. Preserve completed chunks across disconnects,
        # while S3 works backwards from the tail to minimize duplicate traffic.
        mirror = 'https://scidata.sjtu.edu.cn/records/7rp0x-d6e31/files/unlabeled2017.zip?download=1'
        for attempt in range(3):
            try:
                # Direct mirror access avoids the local HTTP proxy that repeatedly
                # truncated long responses. This does not change system settings.
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(mirror,timeout=30) as response:
                    assert int(response.headers['Content-Length']) == TOTAL
                    skipped = 0
                    while skipped < info['prefix_bytes']:
                        if stop_mirror.is_set():return
                        block = response.read(min(1<<20,info['prefix_bytes']-skipped))
                        if not block:raise EOFError('Mirror prefix interrupted')
                        skipped += len(block)
                    last = time.monotonic()
                    for a,b in tasks:
                        if stop_mirror.is_set():return
                        dest = folder/f'{a:012d}-{b:012d}.bin'
                        block = response.read(b-a+1)
                        if len(block) != b-a+1:raise EOFError(f'Mirror interrupted at {a}')
                        if not dest.exists():
                            temp = dest.with_suffix('.mirror')
                            temp.write_bytes(block)
                            temp.replace(dest)
                        if time.monotonic()-last > 30:
                            print('MIRROR PREFIX',round((b+1)/1e9,3),'GB',flush=True)
                            last = time.monotonic()
                    return
            except Exception as e:print('MIRROR RETRY, preserved chunks:',str(e),flush=True)

    def fetch(bounds):
        start,end = bounds
        dest = folder/f'{start:012d}-{end:012d}.bin'
        length = end-start+1
        if dest.exists() and dest.stat().st_size == length: return length
        part = dest.with_suffix('.part')
        for attempt in range(8):
            try:
                if dest.exists() and dest.stat().st_size == length:return length
                offset = part.stat().st_size if part.exists() else 0
                if offset == length:
                    part.replace(dest)
                    return length
                request_start = start+offset
                request = urllib.request.Request(URL+f'?circo_range={request_start}-{end}&retry={attempt}',
                           headers={'Range':f'bytes={request_start}-{end}','User-Agent':'CIR-course-pilot/1.0'})
                with urllib.request.urlopen(request,timeout=25) as response:
                    assert response.status == 206
                    assert response.headers.get('Content-Range') == f'bytes {request_start}-{end}/{TOTAL}'
                    connection_start = time.monotonic()
                    with part.open('ab') as out:
                        while block := response.read1(1<<20):
                            out.write(block)
                            if time.monotonic()-connection_start > 45:
                                raise TimeoutError('Slow range connection; resume saved bytes on a fresh request')
                assert part.stat().st_size == length
                part.replace(dest)
                return length
            except Exception as e:
                if attempt == 7: raise RuntimeError(f'Chunk {start}: {e}') from e
                time.sleep(min(attempt+1,5))
        raise RuntimeError('unreachable')

    helper = threading.Thread(target=mirror_help,daemon=True)
    helper.start()
    done = info['prefix_bytes']
    initial_bytes = info['prefix_bytes'] + sum(p.stat().st_size for p in folder.glob('*.bin'))
    start_time = last = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        pending = [pool.submit(fetch,t) for t in reversed(tasks)]
        failed = []
        for future in concurrent.futures.as_completed(pending):
            try:done += future.result()
            except Exception as e:
                failed.append(str(e))
                print('CHUNK RETRIES EXHAUSTED; preserving other progress:',str(e),flush=True)
                continue
            if time.monotonic()-last > 20 or done == TOTAL:
                completed_bytes = info['prefix_bytes'] + sum(p.stat().st_size for p in folder.glob('*.bin'))
                print('DOWNLOADED',round(completed_bytes/1e9,3),'/',round(TOTAL/1e9,3),'GB',
                      round(max(0,completed_bytes-initial_bytes)/1e6/(time.monotonic()-start_time),2),'new MB/s',flush=True)
                last = time.monotonic()
    stop_mirror.set()
    helper.join(timeout=40)
    for bounds in tasks:fetch(bounds)
    assembled = DATA/'unlabeled2017.zip.assembled'
    md5 = hashlib.md5()
    with assembled.open('wb') as out:
        paths = ([prefix] if info['prefix_bytes'] else []) + [folder/f'{a:012d}-{b:012d}.bin' for a,b in tasks]
        for path in paths:
            with path.open('rb') as f:
                for block in iter(lambda:f.read(8<<20),b''):
                    out.write(block);md5.update(block)
    assert assembled.stat().st_size == TOTAL
    assert md5.hexdigest() == EXPECTED,md5.hexdigest()
    assembled.replace(final)
    # Delete only exact downloaded chunk files after authoritative full-file verification.
    for path in paths:path.unlink()
    print('COMPLETE VERIFIED MD5',EXPECTED,flush=True)


if __name__ == '__main__':
    if os.name == 'nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:main()
    finally:
        if os.name == 'nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
