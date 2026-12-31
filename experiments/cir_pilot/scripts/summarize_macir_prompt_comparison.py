"""Compare two fully completed frozen MA-CIR prompts on CPU only.

Refuses partial results. No model calls, threshold selection, polling, or
changes to existing statistics. Output: macir-heldout/edit_vs_direct.json.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from summarize_validation_statistics import components, paired_interval

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'results/固定验证_20261118/macir-heldout'
CONFIGS={'direct':'c423d02baa3cd5a3','direct-edit':'ec4ecb59128a66c1'}
FIXED_EXAMPLES=[208,369,177,623]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def indexed(rows,ids):
    result={r['query_id']:r for r in rows}
    assert len(rows)==len(result)==len(ids) and set(result)==set(ids)
    return result


def main():
    summary_paths={mode:FOLDER/f'{mode}_latest_summary.json' for mode in CONFIGS}
    summaries={mode:read(path) for mode,path in summary_paths.items()}
    # Completion is checked before reading any ranking or metric from either run.
    for mode,s in summaries.items():
        assert s.get('all_queries_complete') is True, f'Wait for complete {mode}; partial results are not analyzed'
        assert s['mode']==mode and s['dataset']=='macir-heldout'
        assert s['config_hash']==CONFIGS[mode]
        assert s['complete_queries']==s['expected_queries']==1621
    assert summaries['direct']['probe']==summaries['direct-edit']['probe']
    split_path=ROOT/'results/frozen_split.json'
    split=read(split_path);ids=split['heldout_ids']
    assert len(ids)==len(set(ids))==1621 and not set(ids)&set(split['development_ids'])
    assert summaries['direct']['probe']['query_ids']==ids
    baseline_path=Path(summaries['direct']['probe']['baseline_path'])
    assert sha(baseline_path)==summaries['direct']['probe']['baseline_sha256']
    rankings_paths={mode:Path(s['ranking_paths']['direct_pure']) for mode,s in summaries.items()}
    base=indexed(read(baseline_path),ids)
    direct=indexed(read(rankings_paths['direct']),ids)
    edit=indexed(read(rankings_paths['direct-edit']),ids)
    for q in ids:
        base_order=[c['image'] for c in base[q]['top100']]
        for rows in (direct,edit):
            row=rows[q];order=[c['image'] for c in row['top100']]
            assert set(order[:10])==set(base_order[:10]) and order[10:]==base_order[10:]
            assert all(row[key]==base[q][key] for key in ('reference_image','target_image','relative_caption'))
            expected=order.index(base[q]['target_image'])+1 if base[q]['target_image'] in order else base[q]['target_rank']
            assert row['target_rank']==expected
    groups=components([base[q] for q in ids],'macir-heldout')
    assert len(set(groups))==237
    comparisons={}
    for k in (1,5):
        before=np.asarray([int(direct[q]['target_rank']<=k) for q in ids])
        after=np.asarray([int(edit[q]['target_rank']<=k) for q in ids])
        delta=after-before
        gained=[q for q,d in zip(ids,delta) if d>0]
        lost=[q for q,d in zip(ids,delta) if d<0]
        comparisons[f'R@{k}']={
            'direct_score_percent':float(before.mean()*100),
            'direct_edit_score_percent':float(after.mean()*100),
            'direct_hits':int(before.sum()),'direct_edit_hits':int(after.sum()),
            **paired_interval(delta,groups),
            'edit_gain_ids':gained,'edit_loss_ids':lost,
            'edit_gains':len(gained),'edit_losses':len(lost),
            'unchanged_queries':len(ids)-len(gained)-len(lost)}
        assert int(after.sum()-before.sum())==len(gained)-len(lost)
    base_correct={q for q in ids if base[q]['target_rank']==1}
    direct_correct={q for q in ids if direct[q]['target_rank']==1}
    edit_correct={q for q in ids if edit[q]['target_rank']==1}
    original_damage=base_correct-direct_correct
    original_gain=direct_correct-base_correct
    rescued=original_damage&edit_correct
    remaining_damage=original_damage-edit_correct
    newly_damaged=(base_correct&direct_correct)-edit_correct
    edit_total_damage=base_correct-edit_correct
    lost_old_gain=original_gain-edit_correct
    new_edit_gain=edit_correct-(base_correct|direct_correct)
    assert edit_total_damage==remaining_damage|newly_damaged
    assert not remaining_damage&newly_damaged
    assert original_damage==set(summaries['direct']['metrics']['direct_pure']['overall']['lost_top1_ids'])
    assert original_gain==set(summaries['direct']['metrics']['direct_pure']['overall']['gained_top1_ids'])
    damage={
        'definition':'Damage is a query whose original LinCIR top1 was correct but the selected prompt top1 is wrong. It is distinct from all edit-vs-direct top1 losses.',
        'original_direct_damage_ids':sorted(original_damage),'original_direct_damage_count':len(original_damage),
        'rescued_original_direct_damage_ids':sorted(rescued),'rescued_original_direct_damage_count':len(rescued),
        'remaining_original_direct_damage_ids':sorted(remaining_damage),'remaining_original_direct_damage_count':len(remaining_damage),
        'newly_damaged_formerly_safe_ids':sorted(newly_damaged),'newly_damaged_formerly_safe_count':len(newly_damaged),
        'direct_edit_total_damage_ids':sorted(edit_total_damage),'direct_edit_total_damage_count':len(edit_total_damage),
        'original_direct_gain_ids':sorted(original_gain),'original_direct_gain_count':len(original_gain),
        'lost_original_direct_gain_ids':sorted(lost_old_gain),'lost_original_direct_gain_count':len(lost_old_gain),
        'new_edit_gain_over_both_baseline_and_direct_ids':sorted(new_edit_gain),'new_edit_gain_over_both_baseline_and_direct_count':len(new_edit_gain),
        'accounting':'edit_total_damage = original_direct_damage - rescued_original_direct_damage + newly_damaged_formerly_safe; edit-vs-direct R1 losses also include lost original direct gains.'}
    fixed_examples=[]
    for q in FIXED_EXAMPLES:
        assert q in base
        fixed_examples.append({'query_id':q,'lincir_target_rank':base[q]['target_rank'],
                               'direct_target_rank':direct[q]['target_rank'],'direct_edit_target_rank':edit[q]['target_rank']})
    per_query=[{'query_id':q,'source_component':g,'lincir_target_rank':base[q]['target_rank'],
                'direct_target_rank':direct[q]['target_rank'],'direct_edit_target_rank':edit[q]['target_rank'],
                'R1_change':int(edit[q]['target_rank']==1)-int(direct[q]['target_rank']==1),
                'R5_change':int(edit[q]['target_rank']<=5)-int(direct[q]['target_rank']<=5),
                'rescued_original_direct_damage':q in rescued,'newly_damaged_formerly_safe':q in newly_damaged}
               for q,g in zip(ids,groups)]
    paths=[*summary_paths.values(),*rankings_paths.values(),baseline_path,split_path,ROOT/'scripts/summarize_validation_statistics.py']
    result={'comparison':'操作提示纯重排减原提示纯重排；MA-CIR固定1621条留出查询。',
        'n_queries':len(ids),'clusters':237,'seed':20261118,'bootstrap_replicates':10000,
        'protocol':'Both modes must be complete. Same LinCIR top10 and unchanged tail; exact frozen prompts and model hashes. No inference, threshold/prompt selection, or partial evaluation.',
        'interval_method':'Paired percentile cluster bootstrap: sample the same237 connected source-image families with replacement, then compute query-weighted signed differences.95% intervals describe percentage-point differences, not absolute scores. No multiple-comparison adjustment.',
        'grouping_source':'Identical components() and paired_interval() functions from summarize_validation_statistics.py; group construction uses original baseline reference/target filenames only after predictions are frozen.',
        'source_config_hashes':CONFIGS,'input_sha256':{str(path.resolve()):sha(path) for path in paths},
        'metrics':comparisons,'top1_damage_and_gain_accounting':damage,
        'fixed_examples':fixed_examples,'fixed_examples_note':'208/369/177/623 were selected before this completed comparison. Only designated-target ranks are reported; no automatic semantic interpretation or new case selection.',
        'per_query':per_query}
    destination=FOLDER/'edit_vs_direct.json'
    destination.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'file':str(destination),'metrics':comparisons,'damage_counts':{k:v for k,v in damage.items() if k.endswith('_count')},'fixed_examples':fixed_examples},ensure_ascii=True))


if __name__=='__main__':
    main()
