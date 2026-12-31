"""Post-hoc development ablation of direct VLM score fusion; no inference."""
import json
import argparse
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/方案试跑_20261118/direct_ablation'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def stats(rows, base):
    n=len(rows)
    gained=[r['query_id'] for r in rows if r['target_rank']==1 and base[r['query_id']]['target_rank']!=1]
    lost=[r['query_id'] for r in rows if r['target_rank']!=1 and base[r['query_id']]['target_rank']==1]
    return {'n':n, **{f'R@{k}':100*sum(r['target_rank']<=k for r in rows)/n for k in (1,5,10)},
            'gained_top1_ids':gained,'lost_top1_ids':lost,'gained_top1_n':len(gained),'lost_top1_n':len(lost)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vlm-dir',type=Path,default=ROOT/'results/方案试跑_20261118/vlm')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--development',action='store_true',help='use the frozen 292-query development baseline')
    parser.add_argument('--mode',choices=['direct','direct-edit'],default='direct')
    args=parser.parse_args()
    output=args.output_dir or (OUT if args.vlm_dir.resolve()==(ROOT/'results/方案试跑_20261118/vlm').resolve() else args.vlm_dir/'score_ablation')
    source=read(args.vlm_dir/f'{args.mode}_latest_summary.json')
    manifest=read(args.vlm_dir/'probe_manifest.json')
    assert source['probe']==manifest
    ids=manifest['query_ids'];k=manifest['top_k']
    split=read(ROOT/'results/frozen_split.json')
    assert set(ids)<=set(split['development_ids']) and not set(ids)&set(split['heldout_ids'])
    baseline=ROOT/('results/development/lincir_rankings.json' if args.development else 'results/pilot/lincir_rankings.json')
    base={r['query_id']:r for r in read(baseline)}
    assert set(ids)<=set(base)
    observed={r['query_id']:r for r in source['evaluation']['rows']}
    assert set(observed)==set(ids),'Wait for all fixed probe queries'
    results={}; diagnostics=[]; winner_changes=[]
    for prior_weight in (0,.2,.5):
        name={0:'direct_semantic_only',.2:'direct_prior0p20',.5:'direct_prior0p50'}[prior_weight]
        rows=[]
        for qid in ids:
            old=base[qid]; prior_candidates=manifest['candidates'][str(qid)]
            previous={r['image']:r for r in observed[qid]['top_k']}
            assert set(previous)==set(prior_candidates)
            semantics=[previous[name]['semantic_score'] for name in prior_candidates]
            fallback=any(v is None for v in semantics)
            scored=[]
            for original_rank,(image,semantic) in enumerate(zip(prior_candidates,semantics),1):
                prior=(k-original_rank)/max(k-1,1)
                score=prior if fallback else prior_weight*prior+(1-prior_weight)*semantic
                scored.append({'image':image,'score':score,'semantic_score':semantic,'original_rank':original_rank})
            ordered=sorted(scored,key=lambda r:(-r['score'],r['original_rank']))
            target_names=[r['image'] for r in ordered]
            target_rank=target_names.index(old['target_image'])+1 if old['target_rank']<=k else old['target_rank']
            row={**{a:b for a,b in old.items() if a not in ('top100','target_rank')},
                 'target_rank':target_rank,'query_fallback':fallback,'base_rank':old['target_rank'],
                 'top100':ordered+old['top100'][k:]}
            rows.append(row)
            if prior_weight==.2:
                assert target_rank==observed[qid]['target_rank']
                assert target_names==[r['image'] for r in observed[qid]['top_k']]
                semantic_winner=max(scored,key=lambda r:((r['semantic_score'] if r['semantic_score'] is not None else -1),-r['original_rank']))
                fused_winner=ordered[0]
                if not fallback and semantic_winner['image']!=fused_winner['image']:
                    winner_changes.append({'query_id':qid,'semantic_winner':semantic_winner['image'],
                        'fused_winner':fused_winner['image'],
                        'semantic_gap':semantic_winner['semantic_score']-fused_winner['semantic_score'],
                        'weighted_semantic_gap':.8*(semantic_winner['semantic_score']-fused_winner['semantic_score']),
                        'rank_prior_advantage_of_fused_winner':.2*(semantic_winner['original_rank']-fused_winner['original_rank'])/max(k-1,1),
                        'semantic_winner_is_target':semantic_winner['image']==old['target_image'],
                        'fused_winner_is_target':fused_winner['image']==old['target_image']})
            if prior_weight==0:
                usable=[v for v in semantics if v is not None]
                span=max(usable)-min(usable) if usable else None
                diagnostics.append({'query_id':qid,'minimum_yes_probability':min(usable) if usable else None,
                                    'maximum_yes_probability':max(usable) if usable else None,'range':span,
                                    'weighted_range_at_prior0p2':.8*span if span is not None else None,
                                    'one_rank_prior_step_at_prior0p2':.2/max(k-1,1),
                                    'entire_model_range_below_one_rank_prior_step': .8*span<.2/max(k-1,1) if span is not None else None})
        output.mkdir(parents=True,exist_ok=True)
        (output/f'{name}_rankings.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
        result={'overall':stats(rows,base)}
        for field in ('condition_type','composition_type'):
            result[field]={v:stats([r for r in rows if r[field]==v],base) for v in sorted({r[field] for r in rows})}
        result['vs_lincir']={a:b for a,b in result['overall'].items() if a.startswith(('gained_','lost_'))}
        results[name]=result
    (output/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    run={'scope':'post-hoc development score ablation, not independent validation or a new algorithm',
         'query_ids':ids,'top_k':k,'new_model_calls':0,'source_config_hash':source['config_hash'],
         'source_mode':args.mode,
         'baseline_source':str(baseline.resolve()),
         'formula':'prior_weight * original_rank_normalized + (1-prior_weight) * conditional_Yes_probability',
         'prior_weights':[0,.2,.5],'ties':'original candidate rank',
         'source_replay_0p2_matches':True,'score_range_median':statistics.median(r['range'] for r in diagnostics if r['range'] is not None),
         'range_below_one_prior_step_queries':sum(bool(r['entire_model_range_below_one_rank_prior_step']) for r in diagnostics),
         'changed_winners_at_prior0p2':winner_changes,
         'semantic_target_lost_by_prior0p2':sum(r['semantic_winner_is_target'] and not r['fused_winner_is_target'] for r in winner_changes),
         'semantic_miss_rescued_by_prior0p2':sum(not r['semantic_winner_is_target'] and r['fused_winner_is_target'] for r in winner_changes),
         'score_diagnostics':diagnostics,
         'interpretation':'Yes/No conditional preference is not calibrated confidence. Fusion weights assume compatible scales; a small within-query semantic range may be overwhelmed by the linear rank prior. This diagnosis was performed after seeing development results.'}
    (output/'run.json').write_text(json.dumps(run,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v['overall'] for k,v in results.items()},ensure_ascii=True))
    print('median_range',run['score_range_median'],'below_prior_step',run['range_below_one_prior_step_queries'])


if __name__=='__main__':main()
