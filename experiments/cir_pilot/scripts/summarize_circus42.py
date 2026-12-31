"""CPU-only descriptive slice of four already frozen CIRCO rankings.

The externally selected 42 IDs are fixed by the saved CIRCUS mapping. This
does not implement CIRCUS's catalog evaluation, run inference, or select a
prompt/threshold on this subset.
"""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[1]
OUT=ROOT/'results/固定验证_20261118/circo-val'
MAPPING=PROJECT/'选题调研/组合图像检索/数据可用性核查/20261118_CIRCUS子集映射核查.json'
LABELS={'lincir':'LinCIR 原检索','direct_pure':'原提示 · 纯 VLM','gap0p50':'原提示 · 固定 gap0.5 回退','direct_edit_pure':'操作提示 · 纯 VLM'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ap(order,positives,k):
    positives=set(positives)
    hits=0
    total=0.0
    for rank,image in enumerate(order[:k],1):
        if image in positives:
            hits+=1
            total+=hits/rank
    return total/min(len(positives),k)


def query_values(row,ann):
    order=row['top100'];positives=set(ann['gt_img_ids'])
    assert len(order)==len(set(order))==100
    assert row['gt_img_ids']==ann['gt_img_ids'] and row['target_img_id']==ann['target_img_id']
    return {'ap':{str(k):ap(order,positives,k) for k in (5,10,25,50)},
            'any_positive':{str(k):int(bool(set(order[:k])&positives)) for k in (1,5,10)},
            'single_target':{str(k):int(ann['target_img_id'] in order[:k]) for k in (1,5,10,25,50)},
            'target_rank':dict(zip(row['gt_img_ids'],row['positive_ranks']))[ann['target_img_id']],
            'top1_id':order[0], 'annotated_positive_count_top10':len(set(order[:10])&positives)}


def main():
    mapping=read(MAPPING)
    ids=mapping['combined_query_ids']
    assert len(ids)==len(set(ids))==mapping['combined_count']==42
    assert all(g['local_caption_reference_target_gt_exact_match'] for g in mapping['groups'])
    annotations_path=ROOT/'data/circo/annotations/val.json'
    assert sha(annotations_path)==mapping['local_annotation_sha256']
    annotations={q['id']:q for q in read(annotations_path)}
    assert set(ids)<=set(annotations)
    direct=read(OUT/'direct_latest_summary.json')
    edited=read(OUT/'direct-edit_latest_summary.json')
    assert direct['all_queries_complete'] and edited['all_queries_complete']
    assert direct['config_hash']=='c423d02baa3cd5a3' and edited['config_hash']=='ec4ecb59128a66c1'
    paths={name:Path(direct['ranking_paths'][name]) for name in ('lincir','direct_pure','gap0p50')}
    paths['direct_edit_pure']=Path(edited['ranking_paths']['direct_pure'])
    ranks={name:{q['id']:q for q in read(path)} for name,path in paths.items()}
    assert all(set(rows)==set(annotations) for rows in ranks.values())
    values={name:{qid:query_values(rows[qid],annotations[qid]) for qid in ids} for name,rows in ranks.items()}
    for qid in ids:
        baseline=ranks['lincir'][qid]['top100']
        for name,rows in ranks.items():
            order=rows[qid]['top100']
            assert set(order[:10])==set(baseline[:10]) and order[10:]==baseline[10:]
            for k in (5,10,25,50):
                assert abs(values[name][qid]['ap'][str(k)]-rows[qid]['ap'][str(k)])<1e-10
    external_groups={g['group']:g['query_ids'] for g in mapping['groups']}
    assert set(external_groups)=={'solved','unsolved'}
    assert len(external_groups['solved'])==39 and len(external_groups['unsolved'])==3
    assert not set(external_groups['solved'])&set(external_groups['unsolved'])
    assert set(external_groups['solved'])|set(external_groups['unsolved'])==set(ids)
    slices={'all42':ids,'solved39':external_groups['solved'],'unsolved3':external_groups['unsolved']}
    groups={}
    for group,selected in slices.items():
        n=len(selected);methods={}
        for name in paths:
            vs=[values[name][q] for q in selected]
            diff=[values[name][q]['ap']['10']-values['lincir'][q]['ap']['10'] for q in selected]
            methods[name]={'label':LABELS[name],'n':n,
                **{f'mAP@{k}':100*sum(v['ap'][str(k)] for v in vs)/n for k in (5,10,25,50)},
                **{f'any_positive_R@{k}':100*sum(v['any_positive'][str(k)] for v in vs)/n for k in (1,5,10)},
                **{f'single_target_R@{k}':100*sum(v['single_target'][str(k)] for v in vs)/n for k in (1,5,10,25,50)},
                'AP10_improved_vs_lincir':sum(d>1e-12 for d in diff),
                'AP10_degraded_vs_lincir':sum(d< -1e-12 for d in diff),
                'AP10_equal_vs_lincir':sum(abs(d)<=1e-12 for d in diff)}
        counts=[values['lincir'][q]['annotated_positive_count_top10'] for q in selected]
        oracle_orders={}
        for q in selected:
            order=ranks['lincir'][q]['top100'];gt=set(annotations[q]['gt_img_ids'])
            oracle_orders[q]=[i for i in order[:10] if i in gt]+[i for i in order[:10] if i not in gt]+order[10:]
        ceilings={f'mAP@{k}_oracle_top10_percent':100*sum(ap(oracle_orders[q],annotations[q]['gt_img_ids'],k) for q in selected)/n for k in (5,10,25,50)}
        ceilings.update({'any_positive_R@1_oracle_top10_percent':100*sum(c>0 for c in counts)/n,
            'target_R@1_oracle_top10_percent':100*sum(annotations[q]['target_img_id'] in ranks['lincir'][q]['top100'][:10] for q in selected)/n,
            'queries_without_annotated_positive_in_top10':sum(c==0 for c in counts),
            'mean_annotated_positives_in_top10':sum(counts)/n,
            'mean_fraction_of_all_annotated_positives_in_top10':sum(c/len(annotations[q]['gt_img_ids']) for q,c in zip(selected,counts))/n,
            'reference_present_in_top10_queries':sum(annotations[q]['reference_img_id'] in ranks['lincir'][q]['top100'][:10] for q in selected)})
        groups[group]={'n':n,'query_ids':selected,'methods':methods,'candidate_ceiling':ceilings}
    per_query=[]
    for q in ids:
        entry={'query_id':q,'external_group':'unsolved' if q in external_groups['unsolved'] else 'solved',
               'instruction':annotations[q]['relative_caption'],'reference_img_id':annotations[q]['reference_img_id'],
               'target_img_id':annotations[q]['target_img_id'],'gt_img_ids':annotations[q]['gt_img_ids'],
               'annotated_positive_count':len(annotations[q]['gt_img_ids']),
               'baseline_candidate_top10':ranks['lincir'][q]['top100'][:10],
               'methods':{}}
        for name in paths:
            v=values[name][q]
            entry['methods'][name]={**v,
                'AP_delta_vs_lincir_percentage_points':{str(k):100*(v['ap'][str(k)]-values['lincir'][q]['ap'][str(k)]) for k in (5,10,25,50)},
                'AP_delta_vs_direct_percentage_points':{str(k):100*(v['ap'][str(k)]-values['direct_pure'][q]['ap'][str(k)]) for k in (5,10,25,50)}}
        per_query.append(entry)
    result={'scope':'Fixed external CIRCUS-derived diagnostic slice of already evaluated CIRCO public validation, not an independent new test.',
        'query_ids':ids,'query_count':42,'no_new_inference':True,'no_parameter_or_prompt_selection':True,
        'subset_provenance':{'selection':'外部作者先依据11个模型的检索表现筛选，再人工复核；solved/unsolved是作者提供的分组，不是本项目按结果划分。',
            'mapping_file':str(MAPPING.resolve()),'mapping_sha256':sha(MAPPING),
            'upstream_commit':mapping['upstream_commit'],'groups':mapping['groups'],
            'local_annotations_sha256':mapping['local_annotation_sha256'],
            'caveat':'这是现有220条CIRCO验证查询中的42条外部复核切片；筛选依赖既有模型，不能视为独立随机测试或对全部CIRCO的无偏代表。'},
        'evaluation_protocol':'沿用本项目完整CIRCO图库原排名与官方多GT AP定义，保持参考图不排除。不是原CIRCUS全catalog检索协议，也不报告或冒充其nDCG。',
        'metric_definitions':{'mAP':'Official CIRCO AP@k = sum of precision at annotated-positive positions within k / min(number of annotated positives,k); mean over selected queries, reported in percent.',
            'any_positive_R':'Percentage of queries with at least one annotated positive among first k; not fraction of all positives retrieved.',
            'single_target_R':'Percentage of queries with the designated original target among first k.',
            'per_query_ap':'AP values are fractions in [0,1]; AP deltas explicitly use percentage points.',
            'candidate_ceiling':'Oracle upper bound from placing annotated positives first within the same ten LinCIR candidates, leaving ranks11–100 unchanged. Labels are used only to compute this bound, never by the methods.',
            'unsolved_warning':'The external unsolved split contains only3 queries; report individual cases and counts without claiming a stable group-level improvement.'},
        'method_sources':{name:{'label':LABELS[name],'ranking_file':str(path.resolve()),'ranking_sha256':sha(path),
                              'config_hash':edited['config_hash'] if name=='direct_edit_pure' else direct['config_hash']} for name,path in paths.items()},
        'groups':groups,'per_query':per_query}
    destination=OUT/'circus42_diagnostic.json'
    destination.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'file':str(destination),'groups':{g:{'n':v['n'],'mAP10':{m:r['mAP@10'] for m,r in v['methods'].items()},'ceiling':v['candidate_ceiling']} for g,v in groups.items()}},ensure_ascii=True))


if __name__=='__main__':
    main()
