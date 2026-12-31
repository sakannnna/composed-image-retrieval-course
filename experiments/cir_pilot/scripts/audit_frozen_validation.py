"""Independent, CPU-only audit of the frozen MA-CIR/CIRCO validation.

Uses only the standard library. Does not import the inference runner/scorer,
load models, tune thresholds, or modify original rankings/annotations.
"""
import argparse
import ast
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/固定验证_20261118'
INPUT_KEYS = {'query_id','reference_id','reference_image','instruction','candidate_ids','candidate_images'}
FROZEN_CONFIG_HASHES = {'direct':'c423d02baa3cd5a3','direct-edit':'ec4ecb59128a66c1'}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_order(dataset, row):
    return [p['image'] for p in row['top100']] if dataset == 'macir-heldout' else row['top100']


def average_precision(order, positives, cutoff):
    """CIRCO official definition: denominator min(number of positives, k)."""
    positives = set(positives)
    assert positives
    indicators = [int(image in positives) for image in order[:cutoff]]
    return sum(sum(indicators[:i+1])/(i+1) for i,hit in enumerate(indicators) if hit)/min(len(positives),cutoff)


def calculate(dataset, rows, annotations, baseline):
    n=len(rows)
    if dataset == 'macir-heldout':
        ranks={q:row['target_rank'] for q,row in rows.items()}
        return {'n':n, **{f'R@{k}':100*sum(rank<=k for rank in ranks.values())/n for k in (1,5,10)},
                'gained_top1_ids':sorted(q for q in rows if baseline[q]['target_rank']!=1 and ranks[q]==1),
                'lost_top1_ids':sorted(q for q in rows if baseline[q]['target_rank']==1 and ranks[q]!=1)}
    aps={qid:{k:average_precision(row['top100'],annotations[qid]['gt_img_ids'],k) for k in (5,10,25,50)} for qid,row in rows.items()}
    result={'n':n, **{f'mAP@{k}':100*sum(ap[k] for ap in aps.values())/n for k in (5,10,25,50)},
            **{f'single_target_R@{k}':100*sum(annotations[q]['target_img_id'] in row['top100'][:k] for q,row in rows.items())/n for k in (5,10,25,50)},
            'any_annotated_positive_top1_percent':100*sum(row['top100'][0] in annotations[q]['gt_img_ids'] for q,row in rows.items())/n}
    aspects={a for q in rows for a in annotations[q]['semantic_aspects']}
    result['semantic_mAP@10']={a:100*sum(aps[q][10] for q in rows if a in annotations[q]['semantic_aspects'])/sum(a in annotations[q]['semantic_aspects'] for q in rows) for a in aspects}
    for q,row in rows.items():
        for k,value in aps[q].items():
            assert abs(row['ap'][str(k)]-value)<1e-10, ('per-query AP mismatch',q,k)
    return result


def same_metrics(actual, expected, path=''):
    for key,value in expected.items():
        observed=actual[key]
        if isinstance(value,dict):
            same_metrics(observed,value,path+'.'+key)
        elif isinstance(value,list):
            assert sorted(observed)==sorted(value),(path,key)
        else:
            assert abs(observed-value)<1e-8,(path,key,observed,value)


def official_circo(rows, expected):
    """Actually invoke the vendored, unchanged official evaluator on CPU."""
    sys.path.insert(0,str(ROOT/'vendor/circo/src'))
    from evaluation import compute_metrics
    maps,recalls,semantic=compute_metrics(ROOT/'data/circo',{str(q):r['top100'][:50] for q,r in rows.items()},[5,10,25,50])
    result={**{f'mAP@{k}':100*v for k,v in maps.items()},
            **{f'single_target_R@{k}':100*v for k,v in recalls.items()},
            'semantic_mAP@10':{k:100*v for k,v in semantic.items()}}
    same_metrics(expected,result,'official compute_metrics')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=['macir-heldout','circo-val'])
    p.add_argument('--mode',choices=['direct','direct-edit'],default='direct')
    p.add_argument('--directory',type=Path,help='dataset output directory')
    p.add_argument('--baseline-only',action='store_true')
    p.add_argument('--official-circo',action='store_true',help='invoke official evaluator; run with the existing cir_pilot .venv')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    folder=args.directory or OUT/args.dataset
    manifest=load(folder/'probe_manifest.json')
    assert manifest['dataset']==args.dataset and manifest['top_k']==10
    assert manifest['fixed_gap_threshold']==0.5 and manifest['gap_tolerance']==1e-6
    if 'frozen_plan_sha256' in manifest:
        assert manifest['frozen_plan_sha256']==sha(OUT/'frozen_plan.json')
    baseline_path=Path(manifest['baseline_path'])
    assert sha(baseline_path)==manifest['baseline_sha256']
    if args.dataset=='macir-heldout':
        split=load(ROOT/'results/frozen_split.json')
        root=Path(load(ROOT/'results/data_audit.json')['dataset_root'])
        assert sha(root/'meta_data/macir_meta_full.json')==split['metadata_sha256']
        assert sha(root/'meta_data/image_ids.json')==split['gallery_sha256']
        ann_list=load(root/'meta_data/macir_meta_full.json')
        expected_ids=split['heldout_ids']
        annotations={q:ann_list[q] for q in expected_ids}
        assert not set(expected_ids)&set(split['development_ids'])
        assert manifest['reference_filtering']=='remove reference, unchanged MA-CIR protocol'
        gallery=set(load(root/'meta_data/image_ids.json'))
        names={name:name for name in gallery}
        query_key='query_id'
    else:
        root=ROOT/'data/circo'
        assert sha(root/'annotations/val.json')==manifest['annotations_sha256']
        assert sha(root/'COCO2017_unlabeled/annotations/image_info_unlabeled2017.json')==manifest['metadata_sha256']
        annotations={q['id']:q for q in load(root/'annotations/val.json')}
        expected_ids=list(annotations)
        names={image['id']:image['file_name'] for image in load(root/'COCO2017_unlabeled/annotations/image_info_unlabeled2017.json')['images']}
        gallery=set(names)
        assert manifest['reference_filtering']=='none, unchanged official CIRCO/LinCIR protocol'
        query_key='id'
    assert manifest['query_ids']==expected_ids
    assert len(set(expected_ids))==len(expected_ids)==(1621 if args.dataset=='macir-heldout' else 220)
    baseline_rows=load(baseline_path)
    baseline={r[query_key]:r for r in baseline_rows}
    assert len(baseline_rows)==len(baseline)==len(expected_ids) and set(baseline)==set(expected_ids)
    tasks={t['query_id']:t for t in manifest['queries']}
    assert len(tasks)==len(manifest['queries'])==len(expected_ids) and set(tasks)==set(expected_ids)
    reference_in_top10=0
    for qid in expected_ids:
        row,ann,task=baseline[qid],annotations[qid],tasks[qid]
        assert set(task)==INPUT_KEYS,('Non-whitelisted inference input',qid,set(task)-INPUT_KEYS)
        order=candidate_order(args.dataset,row)
        assert len(order)==len(set(order))==100 and set(order)<=gallery
        reference=ann['reference_image'] if args.dataset=='macir-heldout' else ann['reference_img_id']
        assert task['instruction']==ann['relative_caption'] and task['reference_id']==reference
        assert task['reference_image']==names[reference]
        assert task['candidate_ids']==order[:10]
        assert task['candidate_images']==[names[c] for c in order[:10]]
        reference_in_top10+=reference in order[:10]
        if args.dataset=='macir-heldout':
            assert reference not in order
            assert row['target_image']==ann['target_image'] and row['reference_image']==reference
            if ann['target_image'] in order:
                assert row['target_rank']==order.index(ann['target_image'])+1
            else:
                assert row['target_rank']>100
        else:
            assert row['reference_img_id']==reference
            assert row['target_img_id']==ann['target_img_id']
            assert row['gt_img_ids']==ann['gt_img_ids'] and len(set(ann['gt_img_ids']))==len(ann['gt_img_ids'])
            assert set(ann['gt_img_ids'])<=gallery
    baseline_metric=calculate(args.dataset,baseline,annotations,baseline)
    if args.dataset=='circo-val':
        official_baseline=load(ROOT/'results/circo/metrics.json')['lincir']
        same_metrics(official_baseline,{k:v for k,v in baseline_metric.items() if k!='n'},'official CIRCO baseline')
    report={'dataset':args.dataset,'mode':args.mode,'n':len(expected_ids),'baseline_path':str(baseline_path),
            'baseline_sha256':sha(baseline_path),'reference_filtering':manifest['reference_filtering'],
            'reference_present_in_baseline_top10_queries':reference_in_top10,'input_fields_whitelisted':True,
            'candidate_source_exact_saved_lincir_top10':True,'candidate_target_injection_detected':False,
            'baseline_metrics':baseline_metric,'checks':['Exact frozen split/public validation query IDs.',
                'Inference tasks contain only reference, instruction and saved LinCIR candidates; no target/condition labels.',
                'MA-CIR excludes reference; CIRCO preserves official unfiltered gallery.',
                'Metrics independently recomputed from original annotations.']}
    if args.official_circo:
        assert args.dataset=='circo-val'
        report['official_scorer_sha256']=sha(ROOT/'vendor/circo/src/evaluation.py')
        report['official_evaluator_results']={'lincir':official_circo(baseline,baseline_metric)}
    if not args.baseline_only:
        summary=load(folder/f'{args.mode}_latest_summary.json')
        assert summary['all_queries_complete'] is True,'Do not publish partial aggregate scores'
        assert summary['mode']==args.mode and summary['dataset']==args.dataset
        assert summary['config_hash']==FROZEN_CONFIG_HASHES[args.mode]
        assert summary['probe']=={k:v for k,v in manifest.items() if k!='queries'}
        run=folder/args.mode/summary['config_hash']
        config=load(run/'config.json')
        assert config['mode']==args.mode and config['prompt_sha256']==manifest['prompts_sha256'][args.mode]
        records={}
        source_tree=ast.parse((ROOT/'scripts/try_vlm_dev.py').read_text(encoding='utf-8'))
        prompt_name='DIRECT_PROMPT' if args.mode=='direct' else 'DIRECT_EDIT_PROMPT'
        template=next(ast.literal_eval(n.value) for n in source_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==prompt_name for t in n.targets))
        for path in (run/'records').glob('*.json'):
            r=load(path)
            key=(r['query_id'],r['candidate'])
            assert key not in records,('Duplicate candidate record',key)
            task=tasks[r['query_id']]
            assert r['reference']==task['reference_image']
            index=task['candidate_ids'].index(r['candidate'])
            assert r['candidate_image']==task['candidate_images'][index]
            expected_prompt=template.format(instruction=task['instruction'])
            expected_hash=hashlib.sha256(json.dumps(expected_prompt,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            assert r['prompt_sha256']==expected_hash,('Prompt contains unexpected inputs',key)
            records[key]=r
        assert set(records)=={(q,c) for q,t in tasks.items() for c in t['candidate_ids']}
        assert all(r['config_hash']==summary['config_hash'] for r in records.values())
        policies=['lincir','direct_pure']+(['gap0p50'] if args.mode=='direct' else [])
        assert set(summary['ranking_paths'])==set(policies)
        report['policy_metrics']={}
        for policy in policies:
            saved=load(Path(summary['ranking_paths'][policy]))
            rows={r[query_key]:r for r in saved}
            assert len(saved)==len(rows)==len(expected_ids) and set(rows)==set(expected_ids)
            fallbacks=0
            for qid in expected_ids:
                candidates=tasks[qid]['candidate_ids']
                rs=[records[(qid,c)] for c in candidates]
                valid=all(r['status']=='ok' and all(math.isfinite(r['parsed'][key]) for key in ('yes_probability','yes_logit','no_logit')) for r in rs)
                pure=sorted(range(10),key=lambda i:(-rs[i]['parsed']['yes_probability'],i)) if valid else list(range(10))
                gain=(rs[pure[0]]['parsed']['yes_logit']-rs[pure[0]]['parsed']['no_logit'])-(rs[0]['parsed']['yes_logit']-rs[0]['parsed']['no_logit']) if valid else None
                keep=not valid or policy=='lincir' or (policy=='gap0p50' and gain<0.5-1e-6)
                expected=(candidates if keep else [candidates[i] for i in pure])+candidate_order(args.dataset,baseline[qid])[10:]
                row=rows[qid]
                assert candidate_order(args.dataset,row)==expected,('Frozen policy order mismatch',policy,qid)
                assert set(expected[:10])==set(candidates)
                assert row['kept_original_order']==keep and row['invalid_query_fallback']==(not valid)
                fallbacks+=not valid
                if args.dataset=='macir-heldout':
                    target=annotations[qid]['target_image']
                    rank=expected.index(target)+1 if target in expected else baseline[qid]['target_rank']
                    assert row['target_rank']==rank
                else:
                    assert row['gt_img_ids']==annotations[qid]['gt_img_ids']
                    expected_ranks=[expected.index(gt)+1 if gt in expected else rank for gt,rank in zip(baseline[qid]['gt_img_ids'],baseline[qid]['positive_ranks'])]
                    assert row['positive_ranks']==expected_ranks
            computed=calculate(args.dataset,rows,annotations,baseline)
            same_metrics(summary['metrics'][policy]['overall'],computed,policy)
            fixed_metric='R@10' if args.dataset=='macir-heldout' else 'single_target_R@10'
            assert abs(computed[fixed_metric]-baseline_metric[fixed_metric])<1e-8
            assert summary['metrics'][policy]['invalid_query_fallbacks']==fallbacks
            if args.dataset=='macir-heldout':
                for field in ('condition_type','composition_type'):
                    for value in {annotations[q][field] for q in rows}:
                        selected={q:r for q,r in rows.items() if annotations[q][field]==value}
                        same_metrics(summary['metrics'][policy][field][value],calculate(args.dataset,selected,annotations,baseline),policy+'.'+field+'.'+value)
            report['policy_metrics'][policy]=computed
            if args.official_circo:
                report['official_evaluator_results'][policy]=official_circo(rows,computed)
        report['record_count']=len(records)
        report['checks'] += ['All saved raw-score decisions replayed independently at frozen gap >= 0.5 - 1e-6.',
                             'Only original top10 order changes; candidate set and complete remaining top100 tail unchanged.',
                             'Saved aggregate/per-type metrics match independent calculations.']
    destination=args.output or folder/f'audit_{args.mode}_{"baseline" if args.baseline_only else "complete"}.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    report['passed']=True
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':True,'dataset':args.dataset,'mode':args.mode,'n':len(expected_ids),'report':str(destination)},ensure_ascii=True))


if __name__=='__main__':
    main()
