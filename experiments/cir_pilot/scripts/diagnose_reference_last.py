"""Post-hoc CIRCO reference-last control; not a frozen validation method.

Move only the exact reference to rank10 when already in saved LinCIR top10.
Keep every other candidate in relative order and ranks11–100 unchanged.
No model calls, candidate replacement, target-driven routing, or tuning.
"""
import hashlib
import json
from pathlib import Path

from audit_frozen_validation import calculate, official_circo

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/固定验证_20261118/circo-val'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reorder(order,reference):
    """The decision function receives no targets or relevance annotations."""
    prefix=order[:10]
    moved=[image for image in prefix if image!=reference]
    if reference in prefix:
        moved.append(reference)
    return moved+order[10:]


def ap(order,positives,k):
    positives=set(positives)
    hits,total=0,0.0
    for rank,image in enumerate(order[:k],1):
        if image in positives:
            hits+=1
            total+=hits/rank
    return total/min(len(positives),k)


def main():
    summary=read(OUT/'direct_latest_summary.json')
    assert summary['all_queries_complete'] and summary['config_hash']=='c423d02baa3cd5a3'
    baseline_path=Path(summary['probe']['baseline_path'])
    assert sha(baseline_path)==summary['probe']['baseline_sha256']
    baseline={q['id']:q for q in read(baseline_path)}
    direct_path=Path(summary['ranking_paths']['direct_pure'])
    direct={q['id']:q for q in read(direct_path)}
    ann_path=ROOT/'data/circo/annotations/val.json'
    annotations={q['id']:q for q in read(ann_path)}
    assert set(baseline)==set(direct)==set(annotations) and len(baseline)==220
    output={}
    decisions=[]
    for qid,old in baseline.items():
        order=old['top100'];reference=old['reference_img_id']
        chosen=reorder(order,reference)
        assert len(chosen)==len(set(chosen))==100
        assert set(chosen[:10])==set(order[:10]) and chosen[10:]==order[10:]
        assert [i for i in chosen if i!=reference]==[i for i in order if i!=reference]
        # Only after the target-independent order is fixed, attach evaluation.
        ann=annotations[qid]
        assert ann['reference_img_id']==reference and ann['gt_img_ids']==old['gt_img_ids']
        score_by_id=dict(zip(order,old['top100_scores']))
        gt_ranks=[chosen.index(gt)+1 if gt in chosen else rank for gt,rank in zip(old['gt_img_ids'],old['positive_ranks'])]
        row={**old,'top100':chosen,'top100_scores':[score_by_id[i] for i in chosen],
             'positive_ranks':gt_ranks,'ap':{str(k):ap(chosen,old['gt_img_ids'],k) for k in (5,10,25,50)},
             'order_is_authoritative':True,
             'diagnostic_policy':'post-hoc exact reference last inside unchanged top10; not a frozen method'}
        output[qid]=row
        decisions.append({'query_id':qid,'reference_id':reference,
            'original_reference_rank_top100':order.index(reference)+1 if reference in order else None,
            'reference_present_top10':reference in order[:10],
            'original_top1_is_reference':order[0]==reference,'order_changed':chosen!=order,
            'baseline_AP10':old['ap']['10'],'reference_last_AP10':row['ap']['10'],'direct_pure_AP10':direct[qid]['ap']['10'],
            'reference_last_minus_baseline_AP10_pp':100*(row['ap']['10']-old['ap']['10']),
            'direct_pure_minus_reference_last_AP10_pp':100*(direct[qid]['ap']['10']-row['ap']['10'])})
    rows_path=OUT/'reference_last_diagnostic_rankings.json'
    rows_path.write_text(json.dumps(list(output.values()),ensure_ascii=False,indent=2),encoding='utf-8')
    metrics={name:calculate('circo-val',rows,annotations,baseline) for name,rows in [('lincir',baseline),('reference_last',output),('direct_pure',direct)]}
    official={name:official_circo(rows,metrics[name]) for name,rows in [('lincir',baseline),('reference_last',output),('direct_pure',direct)]}
    delta={}
    for metric in ('mAP@5','mAP@10','mAP@25','mAP@50','any_annotated_positive_top1_percent'):
        delta[metric]={'reference_last_minus_lincir_pp':metrics['reference_last'][metric]-metrics['lincir'][metric],
                       'direct_pure_minus_lincir_pp':metrics['direct_pure'][metric]-metrics['lincir'][metric],
                       'direct_pure_minus_reference_last_pp':metrics['direct_pure'][metric]-metrics['reference_last'][metric]}
    result={'scope':'看到完整CIRCO结果后的post-hoc诊断；不是预先冻结四配置之一，不改正式methods表，不用于本轮选参数。',
        'rule':'仅当exact reference已在LinCIR前10时移到第10名；其他候选完全保序，11–100名原样保留。不删除、不补位、不注入目标。',
        'no_new_inference':True,'no_target_used_by_decision':True,'same_top10_set':True,'same_rank11_to100_order':True,
        'n':220,'original_top1_is_reference_queries':sum(d['original_top1_is_reference'] for d in decisions),
        'original_reference_present_top10_queries':sum(d['reference_present_top10'] for d in decisions),
        'changed_order_queries':sum(d['order_changed'] for d in decisions),
        'inputs_sha256':{str(p.resolve()):sha(p) for p in (baseline_path,direct_path,ann_path)},
        'rankings_path':str(rows_path.resolve()),'rankings_sha256':sha(rows_path),
        'official_scorer_sha256':sha(ROOT/'vendor/circo/src/evaluation.py'),
        'metrics':metrics,'official_evaluator_results':official,'differences_percentage_points':delta,
        'interpretation':['reference-last是简单规则的事后对照，用于排查将参考图降位能带来多少表面增益。',
            'VLM相对reference-last的差值是同一查询集上的方法差异，不是对VLM语义能力贡献的严格因果分解。',
            '该规则仍保留官方候选集合，不等同于删除参考图后从第11名补位的新检索协议。',
            '官方多GT AP、单目标Recall及语义分项已实际调用未改动compute_metrics重算；any-positive top1按原标注独立计算。'],
        'per_query':decisions}
    destination=OUT/'reference_last_diagnostic.json'
    destination.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'n':220,'top1_reference':result['original_top1_is_reference_queries'],
                     'top10_reference':result['original_reference_present_top10_queries'],
                     'changed_queries':result['changed_order_queries'],
                     'mAP10':{n:m['mAP@10'] for n,m in metrics.items()},
                     'any_positive_R1':{n:m['any_annotated_positive_top1_percent'] for n,m in metrics.items()},
                     'delta':delta['mAP@10']},ensure_ascii=True))


if __name__=='__main__':
    main()
