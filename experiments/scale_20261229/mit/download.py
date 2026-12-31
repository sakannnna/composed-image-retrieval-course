"""Public compressed MIT-States / UT-Zappos corpus, verified by published LFS hash."""
from pathlib import Path
import requests, json, sys, zipfile
ROOT=Path(__file__).resolve().parent
ID='AaronWu901225/MIT_states_UT_zappos'
REV='d3f1d1b05431a92aed318c5dd9f660866fcfa2a6'
SHA='ebd1b4bce5fcd9918f12d78ab7f1160dd3cccb61d9887301958d5bca96b03d4b'
sys.path.insert(0,str(ROOT.parent/'f200k'))
import fetch as job
def main():
    meta=ROOT/'MIT_states_UT_zappos.json'
    if not meta.exists():
        r=requests.get('https://huggingface.co/api/datasets/'+ID+'/revision/'+REV+'?blobs=true',timeout=30)
        r.raise_for_status();meta.write_bytes(r.content)
    f=json.loads(meta.read_bytes())
    row=next(r for r in f['siblings'] if r['rfilename']=='dataset.zip')
    assert f['sha']==REV and row['lfs']['sha256']==SHA
    job.URL='https://huggingface.co/datasets/'+ID+'/resolve/'+REV+'/'
    job.FILES=[dict(size=row['size'],path='dataset.zip',lfs=dict(oid=SHA))]
    job.path=lambda i:ROOT/'dataset.zip'
    p=job.fetch(0)
    with zipfile.ZipFile(p) as z:
        print(len(z.filelist),z.namelist()[:5])
if __name__=='__main__':main()
