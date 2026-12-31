"""Describe saved LinCIR answer coverage; no inference or candidate changes."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/固定验证_20261118'
PROJECT=ROOT.parents[1]
KS=(10,20,50,100)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coverage(rows,multiple):
    result={}
    n=len(rows)
    for k in KS:
        counts=[]
        for row in rows:
            if multiple:
                assert len(row['gt_img_ids'])==len(row['positive_ranks'])
                count=sum(rank<=k for rank in row['positive_ranks'])
                assert count==len(set(row['top100'][:k])&set(row['gt_img_ids']))
            else:
                count=int(row['target_rank']<=k)
                assert bool(count)==(row['target_image'] in [p['image'] for p in row['top100'][:k]])
            counts.append(count)
        available=sum(c>0 for c in counts)
        entry={'k':k,'queries_with_annotated_answer':available,'queries_without_annotated_answer':n-available,
               'coverage_percent':100*available/n,'candidate_judgments_per_query_if_all_scored':k,
               'candidate_judgments_for_dataset_if_all_scored':n*k,'workload_multiplier_vs_k10':k/10}
        if multiple:
            entry['annotated_positive_count_distribution']={str(c):number for c,number in sorted(Counter(counts).items())}
            entry['mean_annotated_positive_count']=sum(counts)/n
        result[str(k)]=entry
    return result


def main():
    ma_path=OUT/'baselines/macir_heldout/lincir_rankings.json'
    circo_path=ROOT/'results/circo/lincir_rankings.json'
    mapping_path=PROJECT/'选题调研/组合图像检索/数据可用性核查/20261118_CIRCUS子集映射核查.json'
    split_path=ROOT/'results/frozen_split.json'
    annotations_path=ROOT/'data/circo/annotations/val.json'
    ma=read(ma_path);circo=read(circo_path);mapping=read(mapping_path);split=read(split_path)
    assert len(ma)==1621 and {r['query_id'] for r in ma}==set(split['heldout_ids'])
    assert not {r['query_id'] for r in ma}&set(split['development_ids'])
    assert len(circo)==220 and {r['id'] for r in circo}=={r['id'] for r in read(annotations_path)}
    ids=mapping['combined_query_ids'];assert len(ids)==len(set(ids))==42
    assert sha(annotations_path)==mapping['local_annotation_sha256']
    lookup={r['id']:r for r in circo};subset=[lookup[q] for q in ids]
    inputs={str(path.resolve()):sha(path) for path in (ma_path,circo_path,mapping_path,split_path,annotations_path)}
    result={'scope':'Descriptive initial-retrieval coverage from existing complete LinCIR rankings; no new inference, re-ranking, candidate expansion, or parameter selection.',
        'input_sha256':inputs,'k_values':list(KS),
        'metric_definitions':{'macir':'Percentage of queries whose designated target already appears within baseline topK.',
            'circo':'Percentage of queries with at least one officially annotated positive within baseline topK; positive count distribution also reported.',
            'workload':'Simple candidate count only for a hypothetical later protocol. K20/50/100 imply2x/5x/10x candidate judgments per query versusK10; not measured latency or new model results.'},
        'cautions':['本轮冻结配置仍是top10，没有扩大或修改任何候选。',
            'K20/50/100覆盖率只是初检可用答案的上限描述，不是VLM在这些K上的实际重排成绩。',
            'CIRCO仅对公开标注正例计数；未标注但语义合理的候选不在本统计中。',
            'CIRCUS42来自外部11模型筛选及人工复核，不是独立随机测试；沿用CIRCO标注而非CIRCUS原nDCG。',
            '若未来扩大候选池，除调用数增加外，更多难负例也可能增加误排，不能由覆盖增益推断最终效果。'],
        'datasets':{
            'macir-heldout':{'n':len(ma),'reference_filtering':'exact reference excluded','answer_type':'designated target',
                'baseline_path':str(ma_path.resolve()),'query_ids':[r['query_id'] for r in ma],'coverage_by_k':coverage(ma,False)},
            'circo-val':{'n':len(circo),'reference_filtering':'none, official original protocol','answer_type':'any annotated positive',
                'baseline_path':str(circo_path.resolve()),'query_ids':[r['id'] for r in circo],'coverage_by_k':coverage(circo,True)},
            'circus42':{'n':len(subset),'reference_filtering':'none, inherited CIRCO protocol','answer_type':'any annotated positive',
                'baseline_path':str(circo_path.resolve()),'query_ids':ids,'subset_mapping':str(mapping_path.resolve()),'coverage_by_k':coverage(subset,True)}}}
    path=OUT/'candidate_coverage.json';path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({name:{k:{'count':v['queries_with_annotated_answer'],'percent':v['coverage_percent']} for k,v in d['coverage_by_k'].items()} for name,d in result['datasets'].items()},ensure_ascii=True))


if __name__=='__main__':
    main()
