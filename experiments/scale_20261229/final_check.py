"""Closed-loop checks on all transfer metrics, paired gain/loss figures and reports."""
from verify import *
G=OUT/'general'
T={'cirrval':'CIRR 自然场景','mitval':'MIT 物体状态','whatsup':'实拍物体与位置','macir':'MA-CIR 编辑图',
   'zapval':'UT 鞋类','pants':'裤装','skirts':'半身裙','shirt':'衬衫'}
A={'direct':'直接融合','old678':'原始上衣','mix3808':'人工服装扩容','human_balanced':'跨域人工（两域等权）','all_sources':'最大混合'}
def check():
    m=rows(G/'comparison.csv');s=rows(G/'seeds.csv');dims=rows(G/'data.csv')
    assert len(m)==len(T)*len(A)
    out=[]
    for name in T:
        r=rows(G/'ranks'/(name+'.csv'))
        for tag,txt in A.items():
            a,=[z for z in m if z['test']==name and z['arm']==tag]
            b=[z for z in s if z['test']==name and z['arm']==tag]
            assert len(b)==(1 if tag=='direct' else 5)
            a0=np.array([[int(x[f'old678_{seed}']) for x in r] for seed in range(41,46)])
            a1=np.array([[int(x['initial' if tag=='direct' else f'{tag}_{seed}']) for x in r] for seed in range(41,46)])
            assert a1.shape==a0.shape and np.array_equal(a1<=20,a0<=20)
            missing=(a1>20).sum(axis=1)
            for k in (1,5,10,20):
                v=(a1<=k).mean(axis=1)*100
                assert abs(v.mean()-float(a[f'R{k}']))<1e-8 and abs(v.std(ddof=1)-float(a[f'R{k}_sd']))<1e-8
            n=int(a['total']);h=int(a['in20'])
            assert n==len(r) and all(n-missing==h)
            gains=((a0>5)&(a1<=5)).sum(1).mean();lost=((a0<=5)&(a1>5)).sum(1).mean()
            assert abs(float(a['gain_vs_old'])-gains)<1e-8 and abs(float(a['loss_vs_old'])-lost)<1e-8
            assert abs((a1<=5).sum(1).mean()/h*100-float(a['R5_given_R20']))<1e-8
            assert abs(float(a['delta_pp_vs_old'])-(gains-lost)*100/n)<1e-8
            o={'测试集':T[name],'模型':txt,'有效训练题':int(a['n']),'评测总题数':n,'目标入围':h}
            for k in ('R1','R5','R10','R20','R5_given_R20'):
                title='入围后前五' if 'given' in k else 'R@'+k[1:]
                o[title+' (%)']=round(float(a[k]),3)
                o[title+' 标准差 (百分点)']=round(float(a[k+'_sd']),3)
            o.update({'前五命中均数':float(a['hits5']),'比原版新增':gains,'比原版丢失':lost,'净增题数':round(gains-lost,1),
                      '相对原版 R@5 变化 (百分点)':round(float(a['delta_pp_vs_old']),3)})
            out.append(o)
    table(OUT/'跨域结果总表.csv',out)
    for arm in ('human_balanced','all_sources'):
        for seed in range(41,46):
            x=load(HERE/'models'/f'{arm}_{seed}.pt')
            assert len(x['train_ids'])==len(set(map(tuple,x['train_ids'])))==x['n']
            assert x['parameters']==256 and x['kind']=='full'
    names=read(OUT/'checks.json')
    assert all(sha(OLD/k)==v for k,v in read(OUT/'history_sha.json').items())
    assert not read(HERE/'audit/summary.json')['cross_flags']
    sc=read(HERE/'audit/scenes_summary.json')
    assert not sc['missing'] and not sc['cross_flags'] and not sc['expanded_cross_role_flags']
    for p in (OUT/'scale_curve.png',OUT/'transfer.png',OUT/'original_curve.png'):
        from PIL import Image
        with Image.open(p) as im:
            assert im.size==(2560,1440)
            im.verify()
    z=dict(tables=len(out),sets=len(T),primary='human_balanced',main_runs_checked=10,unchanged_old_inputs=len(read(OUT/'history_sha.json')),
           original_ranks=names['original_10_seeds_matched'],all_ranks=names['results']['query_ranks']+names['general']['query_ranks'])
    print(z);put(OUT/'verified.json',z)
if __name__=='__main__':check()
