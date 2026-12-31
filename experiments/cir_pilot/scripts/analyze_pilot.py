"""Diagnostics and one pre-specified equal RRF control; no parameter fitting."""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def family(name):
    return name.split('_edit_')[0] if '_edit_' in name else Path(name).stem


def main():
    folder = ROOT/'results/pilot'
    methods = ['image_only','text_only','equal_image_text','lincir','searle_xl']
    rows = {m:json.loads((folder/f'{m}_rankings.json').read_text(encoding='utf-8')) for m in methods}
    out = {'scope':'100 frozen development queries; descriptive diagnostics, not held-out claims',
           'same_source_family_definition':'filename prefix before _edit_, otherwise stem; this is a dataset proxy, not a semantic correctness label',
           'same_source_top1_percent':{m:100*sum(family(q['top100'][0]['image'])==family(q['reference_image']) for q in rs)/len(rs) for m,rs in rows.items()}}
    a,b=rows['lincir'],rows['searle_xl']
    out['lincir_searle_same_top1_percent']=100*sum(x['top100'][0]['image']==y['top100'][0]['image'] for x,y in zip(a,b))/len(a)
    fused=[]
    for x,y in zip(a,b):
        assert x['query_id']==y['query_id']
        scores=collections.defaultdict(float)
        for rs in (x,y):
            for rank,p in enumerate(rs['top100'],1): scores[p['image']]+=0.5/(60+rank)
        ranked=sorted(scores,key=lambda n:(-scores[n],n))
        target_rank=ranked.index(x['target_image'])+1 if x['target_image'] in scores else None
        fused.append({'query_id':x['query_id'],'target_rank':target_rank,
                      'lincir_rank':x['target_rank'],'searle_rank':y['target_rank'],
                      'top5':ranked[:5]})
    out['fixed_rrf']={'alpha':0.5,'k':60,'depth':100,'parameter_search':False,
                      'metrics':{f'R@{k}':100*sum(q['target_rank'] is not None and q['target_rank']<=k for q in fused)/len(fused) for k in (1,5,10,50,100)},
                      'gained_top1_vs_lincir':[q['query_id'] for q in fused if q['target_rank']==1 and q['lincir_rank']!=1],
                      'lost_top1_vs_lincir':[q['query_id'] for q in fused if q['target_rank']!=1 and q['lincir_rank']==1],
                      'queries':fused}
    (folder/'extension_diagnostics.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k!='fixed_rrf'},ensure_ascii=False,indent=2))
    print('FIXED RRF',out['fixed_rrf']['metrics'],'gained',len(out['fixed_rrf']['gained_top1_vs_lincir']),'lost',len(out['fixed_rrf']['lost_top1_vs_lincir']))


if __name__=='__main__': main()
