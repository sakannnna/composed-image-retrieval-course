"""Check local handoff links, key assertions and record an integrity manifest."""
import csv, hashlib, json, re
from pathlib import Path
from urllib.parse import unquote
root=Path(__file__).resolve().parent
project=root.parents[1]
out=root/'results'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def table(file):
    with (out/file).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
docs=[project/'README.md',project/'AGENTS.md',*(project/'研究档案').glob('*.md'),*root.rglob('*.md')]
n=0;missing=[]
for p in docs:
    for ref in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
        if ref.startswith(('https://','http://','#')):continue
        dest=p.parent/unquote(ref.split('#')[0])
        n+=1
        if not dest.exists():missing.append([p.name,ref])
assert not missing,missing
want={'base':(14.8,4.2,137.6,260.2,697.4),'learned':(68.8,19,220.4,371.6,858),'local':(176,69,226,485.6,851)}
for m,a in want.items():
    tag='post_' if m=='local' else ''
    row=next(r for r in table(tag+'pairs.csv') if r['pair']=='object_both' and r['method']==m)
    hits=next(r for r in table(tag+'retrieval.csv') if r['gallery']=='whatsup' and r['method']==m)
    assert tuple(float(t) for t in (row['ok'],row['both1'],row['both5'],hits['hits1'],hits['hits5']))==a
    assert int(float(row['eligible']))==268 and float(hits['hits20'])==949
rewrites=table('rewrite/parse.csv')
assert [sum(int(r['exact']) for r in rewrites if r['version']==k) for k in ['rule','llm','hybrid']]==[1,84,81]
assert read(out/'replay.json')['identical_orders']
assert read(out/'verified.json')['queries']==11273
for p in [project/'研究档案/00_项目现状.md',project/'研究档案/04_核心实验结果.md',root/'实验报告.md']:
    assert all(v in p.read_text(encoding='utf8') for v in ('14.8','68.8','176','268'))
for p in root.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')
path=out/'archive.json'
sha={p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob('*')) if p.is_file() and p!=path and '__pycache__' not in p.parts}
path.write_text(json.dumps(dict(markdown=len(docs),links=n,missing=missing,sha256=sha),ensure_ascii=False,indent=1),encoding='utf8')
print(len(docs),'documents',n,'links',len(sha),'files hashed')
