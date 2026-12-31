"""Aggregate labels, unique products, hit selection, quality proxies and local resource use."""
from encode import *
def describe_rows(name,rows):
    ss=Counter(a['initial']<=20 for a in rows)
    attr=Counter(a['kind'] for a in rows)
    ref={a['a'] for a in rows};target={a['target'] for a in rows}
    return dict(pool=name,total=len(rows),eligible=ss[True],R20=ss[True]*100/len(rows),
                sources=len(set(a['source'] for a in rows)),components=len(set(a['group'] for a in rows)),
                references=len(ref),targets=len(target),products=len(ref|target),
                queries=len(set((a['a'],' '.join(re.findall('[a-z0-9]+',a['text'].lower()))) for a in rows)),
                unique_words_sequences=len(set(' '.join(re.findall('[a-z0-9]+',a['text'].lower())) for a in rows)),
                directed=len(set((a['a'],a['target']) for a in rows)),
                unordered=len(set(tuple(sorted([a['a'],a['target']])) for a in rows)))
def main():
    import importlib.metadata
    rows=[];strata=[];runs=[];dic={}
    with (HERE/'fiq/quality_rows.csv').open(encoding='utf-8-sig') as f:
        kinds={(a['source'],int(a['i'])):a['kind'] for a in csv.DictReader(f)}
    for name in ('old_train','old_dev','pants','auto','dress','top1','top2','top3','skirts','shirt'):
        src='old' if name.startswith('old_') else name
        data=load(CACHE/(src+'.pt'))
        rs=[q for q in data['rows'] if src!='old' or q['split']==name[4:]]
        if src=='old':
            for q in rs:q['kind']=kinds[name,q['i']]
        dic[name]=rs
        aux={}
        if name in ('auto','skirts'):
            qa={a['pair']:a for a in read(folder(name)/'quality.json')}
            for r in rs:
                p=qa[r['pair']]
                for field in ['support','old_frame','same_subtype','conflict']:r[field]=p[field]
                r['both_supported']=p['support']==2 and not p['conflict']
        if src not in ('old','pants'):
            key=stage('pants4' if name=='auto' else name)
            timing=read(key/'encode.json');at=read(stage(name)/'attribute.json')
            runs.append(dict(pool=name,images_before_filter=timing['images'],images=len(data['ids']),questions=len(rs),
                        clip_reused=timing['reused_clip'],retrieval_s=timing['seconds'],retrieval_peak_MiB=timing['max_allocated_MiB'],
                        qwen_images=at['images'],qwen_vectors=at['vectors'],qwen_compute_s=at['compute_s'],qwen_peak_MiB=at['max_allocated_MiB']))
    dic['new_top']=dic['top1']+dic['top2']+dic['top3']
    dic['top']=dic['old_train']+dic['new_top']
    dic['mix']=dic['top']+dic['dress']
    dic['added']=dic['new_top']+dic['dress']+dic['auto']
    for name,rs in dic.items():
        for status,sub in [('all',rs),('in20',[r for r in rs if r['initial']<=20])]:
            rows.append(dict(stage=status,**describe_rows(name,sub)))
        for field in ['kind','guard','support','conflict','old_frame','same_subtype','both_supported']:
            if field not in rs[0] or (name=='added' and field not in ('kind','guard')):continue
            for val in sorted(set(str(r[field]) for r in rs)):
                sel=[r for r in rs if str(r[field])==val]
                ok=[r for r in sel if r['initial']<=20]
                strata.append(dict(pool=name,field=field,value=val,total=len(sel),eligible=len(ok),
                      R20=100*len(ok)/len(sel),share_all=100*len(sel)/len(rs),
                      share_in20=100*len(ok)/sum(1 for r in rs if r['initial']<=20)))
    table(OUT/'data.csv',rows);table(OUT/'attributes.csv',strata);table(OUT/'resources.csv',runs)
    put(OUT/'environment.json',dict(python=sys.version,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
            vram_MiB=torch.cuda.get_device_properties(0).total_memory/2**20,cuda=torch.version.cuda,
            packages={n:importlib.metadata.version(n) for n in ['transformers','pillow','numpy','pyarrow','requests']}))
if __name__=='__main__':main()
