"""Export the portable results and methods, excluding source images, caches and external models."""
from pathlib import Path
import csv, hashlib, io, re, zipfile
ROOT=Path(__file__).resolve().parent
def verify_export(z):
    assert z.testzip() is None
    names=z.namelist()
    for doc in ['实验报告.md','评测明细.md','服装实验.md','复跑.md']:
        links=re.findall(r'\]\(([^)]+)\)',z.read(doc).decode())
        for f in links:
            if f.startswith(('http://','https://','#')):continue
            assert (ROOT/f).exists() and any(x==f or x.startswith(f.rstrip('/')+'/') for x in names), (doc,f)
    def rows(name):return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))
    scores=rows('results/跨域结果总表.csv')
    expected=rows('results/general/comparison.csv')
    assert len(scores)==len(expected)==40
    assert all(len([v for v in scores if v['测试集']==r['测试集']])==5 for r in scores)
    lines=[q.split('|')[1:-1] for q in z.read('实验报告.md').decode().splitlines() if q.startswith('|') and re.search(r'（[0-9,]+）',q) and q.count('|')==9]
    assert len(lines)==8
    for vals,key in zip(lines,'cirrval mitval macir whatsup zapval pants skirts shirt'.split()):
        s=[r for r in expected if r['test']==key]
        assert vals[1:6]==[f"{float(r['R5']):.2f}" for r in s],vals
        assert vals[6].replace('−','-')==f"{float(s[3]['delta_pp_vs_old']):+.2f}"
        assert vals[7]==f"{float(s[3]['gain_vs_old']):.1f} / {float(s[3]['loss_vs_old']):.1f}"
    print('verified table rows',len(lines),'weights',sum(p.endswith('.pt') for p in names),'csv',sum(p.endswith('.csv') for p in names))
def pack():
    reports=ROOT/'results'
    assert (reports/'verified.json').exists() and (ROOT/'实验报告.md').exists()
    files=set(ROOT.glob('*.md'))|set(ROOT.glob('*.py'))
    for p in reports.rglob('*'):
        if p.is_file() and p.suffix.lower() in {'.csv','.json','.png','.svg'}:files.add(p)
    for d in ('audit','cirr','fiq','mit','zap','scenes','f200k'):
        for p in (ROOT/d).glob('*'):
            if p.is_file() and (p.suffix in ('.py','.md','.csv') or p.name in ('summary.json','scenes_summary.json','checked.json','train_filter.json','manifest.json','within_pairs.json')):files.add(p)
    files.add(ROOT/'logs/queue.jsonl')
    for doc in ('cache/dress/pilot.json','cache/dress/coverage.json','scenes/macir/stats.json','scenes/whatsup/stats.json','scenes/macir/reuse.json',
                'zap/zapval/stats.json','zap/zapval/quality.csv','zap/zapval/verification.json','zap/zapval/relative_annotations.json','zap/zapval/visual_diagnostics.csv',
                'fiq/dress_audit.json','fiq/shirt_audit.json','fiq/toptee_train_audit.json','audit/mit_pilot_summary.json','audit/shirt_template_ids.json'):
        if (ROOT/doc).is_file():files.add(ROOT/doc)
    for k in ['old678_41','top3097_41','mix3808_41','human_balanced_41','all_sources_41']:
        files.add(ROOT/'models'/(k+'.pt'))
    out=ROOT/'扩容实验结果与代码.zip'
    note='本包包含报告、主表、逐题排名、复算与诊断代码和种子 41 的五份代表性权重。其余种子保留在实验目录。复跑需要原项目与本地数据快照。未打包源图片、特征库、基础模型或第三方数据归档。'
    with zipfile.ZipFile(out.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        z.writestr('说明.txt',note)
        for p in sorted(files):z.write(p,p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(out.with_suffix('.part')) as z:verify_export(z)
    out.with_suffix('.part').replace(out)
    print(len(files),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':pack()
