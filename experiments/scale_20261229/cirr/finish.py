"""Finish CIRR preparation after the snapshot downloads. No GPU or historical writes."""
import time,sys,subprocess
from fetch import HERE,read

def complete():
    path=HERE/'train_download.json'
    if path.exists():
        data=read(path)
        return len(data['photos'])==data['total']
    return False

def call(*args):
    print(time.strftime('%H:%M:%S'),*args,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8','-u',*args],cwd=HERE,check=True)

if __name__=='__main__':
    start=time.monotonic()
    # Download ledger is updated atomically, only on a block boundary.
    while not complete():
        if time.monotonic()-start>3*3600:raise RuntimeError('missing train files, rerun fetch.py')
        time.sleep(20)
    for i in range(2):
        missing=sum('error' in x for x in read(HERE/'train_download.json')['photos'].values())
        if not missing:break
        call('fetch.py','--splits','train')
    call('dedup.py','train','--mit')
    call('prepare.py','train')
    call('lexical.py')
    print('done',flush=True)
