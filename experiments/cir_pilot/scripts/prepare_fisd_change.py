"""Fetch the pinned 200-query FISD change split and extract only its annotated PNG files."""
import concurrent.futures
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
import urllib.request

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]/"data/FISD/change"
REVISION = "71bc5c6407f5f4cf5100520b369dd2e6d2675f37"
EXPECTED_SIZE = 912652623
EXPECTED_SHA = "ef83c839f51eb10ef63019227e96be8234220b5e04da1840adc585b59d4a0a12"
ROUTE = f"/datasets/code-kunkun/FISD/resolve/{REVISION}"
HOSTS = ("https://hf-mirror.com", "https://huggingface.co")
CHUNK = 8*1024*1024
KEYS = ("reference_image","target_image","hard_negative_image")


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def download_chunk(index):
    start = index*CHUNK
    end = min(start+CHUNK,EXPECTED_SIZE)-1
    filename = ROOT / f"change.tar.part{index:03d}"
    if filename.is_file() and filename.stat().st_size == end-start+1:
        return filename
    tmp = filename.with_suffix(".writing"+str(index))
    errors = []
    for i in range(5):
        host=HOSTS[min(i,1)]
        url=f"{host}{ROUTE}/images/change.tar.gz?download=true&range_start={start}"
        try:
            request=urllib.request.Request(url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
            with urllib.request.urlopen(request, timeout=50) as source:
                if source.status!=206 or source.headers.get("Content-Range")!=f"bytes {start}-{end}/{EXPECTED_SIZE}":
                    raise ValueError(f"Unexpected range status {source.status}, header {source.headers.get('Content-Range')}")
                with tmp.open("wb") as target:
                    shutil.copyfileobj(source,target,1024*1024)
            if tmp.stat().st_size!=end-start+1:
                raise ValueError("Short range")
            tmp.replace(filename)
            return filename
        except (ValueError, OSError) as err:
            errors.append(type(err).__name__)
            time.sleep(i)
    raise RuntimeError(f"Range {index} failed: {errors}")


def archive():
    path=ROOT/"change.tar.gz"
    if path.is_file():
        if path.stat().st_size==EXPECTED_SIZE and sha(path)==EXPECTED_SHA:
            return path
        raise RuntimeError("The existing archive differs from the pinned checksum.")
    count=(EXPECTED_SIZE+CHUNK-1)//CHUNK
    completed=0
    paths=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for future in concurrent.futures.as_completed([pool.submit(download_chunk,i) for i in range(count)]):
            paths.append(future.result())
            completed+=1
            if completed%10==0 or completed==count:
                print(f"Downloaded {completed}/{count} ranges",flush=True)
    raw=ROOT/"change.tar.gz.partial"
    with raw.open("wb") as output:
        for part in sorted(paths):
            with part.open("rb") as source:
                shutil.copyfileobj(source,output,1024*1024)
    if raw.stat().st_size!=EXPECTED_SIZE or sha(raw)!=EXPECTED_SHA:
        raise RuntimeError("Downloaded archive checksum mismatch.")
    raw.replace(path)
    for file in paths:
        file.unlink()
    return path


def annotations():
    annotation=ROOT/"change_triplets_200.json"
    if not annotation.exists():
        for host in HOSTS:
            try:
                with urllib.request.urlopen(host+ROUTE+"/annotations/change_triplets_200.json",timeout=30) as source:
                    data=source.read()
                if len(data)!=57539 or len(json.loads(data))!=200:
                    raise ValueError("Invalid annotations")
                annotation.write_bytes(data)
                break
            except (OSError,ValueError):
                if host==HOSTS[-1]:
                    raise
    raw=annotation.read_bytes()
    rows=json.loads(raw)
    if len(rows)!=200 or len(raw)!=57539:
        raise ValueError("Annotation row or byte count mismatch")
    expected=set()
    for r in rows:
        if any(not r[k].strip() for k in (*KEYS,"instruction")):
            raise ValueError("Missing triplet field")
        for key in KEYS:
            name=r[key]
            parts=PurePosixPath(name).parts
            if len(parts)!=4 or parts[:2]!=("images","change") or not parts[2].isdigit() or not name.endswith(".png") or any("\\" in s or ":" in s or s in ("..",".") for s in parts):
                raise ValueError("Unexpected annotation path")
            expected.add(name)
    assert len(expected)==600
    return annotation, expected


def extract(path, expected):
    found={}
    shapes=set()
    extras=0
    with tarfile.open(path,"r|gz") as stream:
        for member in stream:
            parts=PurePosixPath(member.name).parts
            if any(s in ("/","..") or "\\" in s or ":" in s for s in parts):
                raise ValueError("Unsafe archive member path")
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError("Archive contains a non-regular member")
            relative=PurePosixPath(*parts).as_posix()
            mapping=next((name for name in (relative,"images/"+relative,"images/change/"+relative) if name in expected),None)
            if mapping is None:
                extras+=1
                continue
            if mapping in found or member.size>32*1024*1024:
                raise ValueError("Unexpected duplicate or image size")
            dest=ROOT/mapping
            if not dest.resolve().is_relative_to(ROOT.resolve()):
                raise ValueError("Invalid destination")
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix(".writing")
            with stream.extractfile(member) as source, tmp.open("wb") as output:
                shutil.copyfileobj(source,output)
            with Image.open(tmp) as img:
                assert img.format=="PNG"
                img.load()
                shapes.add(img.size)
            assert tmp.stat().st_size==member.size
            tmp.replace(dest)
            found[mapping]=member.size
    missing=expected-set(found)
    if missing:
        raise RuntimeError(f"Missing {len(missing)} annotated images: {sorted(missing)[:3]}")
    return {"number_of_decoded_pngs":len(found),"png_dimensions":sorted(shapes),"missing":[],
            "extracted_bytes":sum(found.values()),"unannotated_members_skipped":extras}


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    annotation,expected=annotations()
    path=archive()
    print("Verified archive SHA256; validating images", flush=True)
    report={"repository":"code-kunkun/FISD","revision":REVISION,"split":"change","queries":200,
            "archive_bytes":EXPECTED_SIZE,"archive_sha256":EXPECTED_SHA,"annotation_sha256":sha(annotation),
            "annotation_file":annotation.name,"stored_paths_relative_to":".",**extract(path,expected)}
    (ROOT/"verified.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(report,flush=True)
