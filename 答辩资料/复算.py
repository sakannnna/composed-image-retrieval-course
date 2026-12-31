"""解压后执行 python 复算.py [1至400的题对号] [41至45的种子]。仅用标准库，只读。"""
from pathlib import Path
import sys, json, csv, math, statistics
if not __debug__:
    raise RuntimeError('请使用正常模式运行，不能加 -O。')
if hasattr(sys.stdout,'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
root=Path(__file__).resolve().parent
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def get(records,**kw):
    match=[r for r in records if all(r[k]==v for k,v in kw.items())]
    assert len(match)==1,kw
    return match[0]
def hit(v,budget=20):
    return bool(v) and 0<int(v)<=budget
def pct(a,b):
    return f'{100*a/b:.2f}%'
def early():
    dogs=read(root/'02_复现与对照题/固定前十/same_reference_pairs_review.json')['examples']['left_right_success_identified_during_review']['methods']
    assert dogs['LinCIR']['ranks']==[[2,1],[2,1]] and dogs['direct']['ranks']==[[2,5],[2,1]]
    a=read(root/'02_复现与对照题/同图两问/summary.json')['methods']['distance_by_scope']['totals']
    assert [a['scope_pairs'],a['which_pairs']]==[61,0]
    print('02–03   左狗/右狗，千问复核后两行名次',dogs['direct']['ranks'],'  变化量规则 61/64 和 0/32')
    a=read(root/'03_实拍六选一与选层/六选一/results.json')
    qs=[v for group in a['groups'] for v in group]
    for m in ['direct','explicit']:
        correct=sum(r['pred'][m]==r['gold'] for r in qs)
        extra=sum(r['pred'][m] is not None and r['pred'][m]>=0 and r['errors'][r['pred'][m]]=='extra' for r in qs)
        assert (correct,extra,len(qs))==({'direct':(209,126,384),'explicit':(320,32,384)}[m])
        print(f'04/15   {m}  {correct}/{len(qs)}  {pct(correct,len(qs))}  多改 {extra} 次')
    data=read(root/'03_实拍六选一与选层/单图与双图/ranking.json')
    # rank 向量中头四项是对照，随后是第 1 至 28 层。每行是一道语义题的九次比较均值。
    def layer(k,cal):
        a=[q['rank'][k+3] for q in data if q['cal']==cal]
        assert len(a)==96
        return statistics.mean(a)
    best=max(range(1,29),key=lambda k:layer(k,True))
    assert best==21 and [pct(layer(best,t),1) for t in (True,False)]==['96.30%','94.68%']
    assert [k for k in range(1,29) if layer(k,False)==layer(21,False)]==[21,25,26]
    print(f'06/16   第 {best} 层  选层 {layer(best,True):.2%}  核验 {layer(best,False):.2%}')
    x=rows(root/'04_服装检索与重排/两路初检/上衣逐题初检.csv')
    assert len(x)==1851 and [sum(hit(q[k]) for q in x) for k in ('lin','magic','equal')]==[690,796,835]
    assert [sum(hit(q[k]) and not hit(q[v]) for q in x) for k,v in [('lin','magic'),('magic','lin')]]==[150,256]
    b=get(x,i='1670')
    a=get(rows(root/'04_服装检索与重排/两路初检/开发集同候选排名.csv'),i='1670')
    assert [b['lin'],b['magic'],b['equal'],a['full'],a['no_attr'],a['scores']]==['29','1','4','3','2','1']
    print('07–08   黑背心  LinCIR 29  MagicLens 1  融合 4  完整模型 3  去属性 2  只用检索分数与名次 1')
    x=read(root/'04_服装检索与重排/裤装迁移/rows.json')
    assert len(x)==394 and sum(q['kind']=='color' for q in x)==334
    for q in x:
        assert all(set(v)==set(q['top']['direct']) and len(set(v))==20 for v in q['top'].values())
        for m,v in q['top'].items():
            assert q['ranks'][m]==(v.index(q['target'])+1 if q['target'] in v else 21)
    assert [sum(q['ranks'][m]<=5 for q in x) for m in ['direct','no_attr','full']]==[69,88,98]
    print('18      裤装全量 394 问   前五命中  融合 69  去属性 88  完整 98')
    data=rows(root/'05_扩容与跨域/数据表/transfer.csv')
    diffs={q['test']:float(q['R5_mean'])-float(get(data,arm='old678',test=q['test'])['R5_mean']) for q in data if q['arm']=='human_balanced'}
    assert len(diffs)==8 and [k for k,v in diffs.items() if v<=0]==['mitval']
    a=rows(root/'05_扩容与跨域/数据表/means.csv')
    v=[float(get(a,test='cirrval',arm=m)['R5_mean']) for m in ['cirr678','cirr18136']]
    assert round(v[1]-v[0],2)==.45
    print('09/19   跨域相对旧上衣，七升一降。仅 CIRR 训练，前五提高 %.2f 个百分点'%(v[1]-v[0]))
    vec=rows(root/'06_指令与位置/逐题数据/位置向量.csv')
    v=[[float(r['d'+str(i)]) for i in range(2048)] for r in vec]
    dot=lambda x,y:sum(i*j for i,j in zip(x,y))
    sims=[round(dot(v[0],w)/math.sqrt(dot(v[0],v[0])*dot(w,w)),3) for w in v[1:]]
    assert sims==[.997,.985,.979]
    print('10      墨镜与三只碗的位置余弦相似度',sims)
def wh():
    qs=rows(root/'06_指令与位置/逐题数据/实拍全库逐问.csv')
    assert len(qs)==1200 and sum(hit(q['initial_rank']) for q in qs)==949
    obs=rows(root/'06_指令与位置/主结果/paired_audit.csv')
    assert len(obs)==6000
    board=read(root/'06_指令与位置/逐题数据/实拍题目与名次.json')
    modes=['base','learned','local']
    # 独立重排种子 41 的 24,000 个分数。相同时沿用初检顺序。
    cards=rows(root/'06_指令与位置/逐题数据/种子41候选分.csv')
    assert len(cards)==24000
    for i,q in enumerate(qs):
        block=cards[20*i:20*i+20]
        assert all(int(r['i'])==i for r in block) and len({r['candidate'] for r in block})==20
        for m in modes:
            ranked=[r['candidate'] for r in sorted(block,key=lambda x:-float(x[m]))]
            rr=ranked.index(q['target'])+1 if q['target'] in ranked else 21
            assert rr==int(q[m+'_41'])
    print('11      方法          两次排对/268    两次第一/400     前五命中/1200')
    for mk,m in enumerate(modes):
        win=[];top=[];r5=[];same=[]
        for z,seed in enumerate(board['seeds']):
            sub=[q for q in obs if q['method']==m and int(q['seed'])==seed]
            assert len(sub)==400 and sum(int(q['own']) for q in sub)==281
            both=[q for q in sub if q['eligible']=='1']
            assert len(both)==268
            for q in sub:
                i,j=int(q['i']),int(q['j'])
                assert j==i+2 and i%3==0
                pair=board['pairs'][i//3]
                assert all(pair['qs'][n][0]==qs[h]['qid'] and pair['qs'][n][1]==qs[h]['instruction'] for n,h in enumerate((i,j)))
                assert bool(int(q['eligible']))==pair['full']
                assert [int(q['r_i']),int(q['r_j'])]==[int(qs[h][m+'_'+str(seed)]) for h in (i,j)]==[21 if item[1] is None else item[1] for item in pair['metrics'][z][mk]]
            win.append(sum(float(q['margin_i'])>0 and float(q['margin_j'])>0 for q in both))
            same.append(sum(float(q['margin_i'])*float(q['margin_j'])<0 for q in both))
            top.append(sum(q['r_i']==q['r_j']=='1' for q in sub))
            r5.append(sum(hit(q[m+'_'+str(seed)],5) for q in qs))
        w,t,r=map(statistics.mean,[win,top,r5])
        assert (w,t,r)==[(14.8,4.2,697.4),(68.8,19,858),(176,69,851)][mk]
        if m=='base':assert statistics.mean(same)==233.6
        print(f'        {m:<9}    {w:g} ({pct(w,268)})     {t:g} ({pct(t,400)})    {r:g} ({pct(r,1200)})')
    post=rows(root/'06_指令与位置/交换与等权/common_post.csv')
    swap=sum(int(q['ok']) for q in post if q['method']=='swap_increment')/5
    eq=float(get(rows(root/'06_指令与位置/交换与等权/scale_control.csv'),gallery='whatsup',method='local_equal_same_sum')['ok'])
    assert swap==5.2 and eq==173.6
    print('20      交换增量后两次排对',swap,'对，等权且保持系数总和时',eq,'对。')
    return board
def example(d,num,seed):
    if not 1<=num<=400 or seed not in d['seeds']:raise SystemExit('输入范围为题对 1–400，种子 41–45。')
    p=d['pairs'][num-1]
    print(f"\n第 {num} 对   种子 {seed}   计入 268 对统计 {p['full']}")
    for t,(qid,description,target) in enumerate(p['qs']):
        print(qid,description)
        for name,record in zip(['base','learned','local'],p['metrics'][d['seeds'].index(seed)]):
            first,r,other,diff=record[t]
            print(f"  {name:8} 本题 {r if r is not None and r<=20 else '未入围'}   另一目标 {other if other is not None and other<=20 else '未入围'}   首位 {d['files'][first][1]}")
if __name__=='__main__':
    early()
    example(wh(),int(sys.argv[1]) if len(sys.argv)>1 else 19,int(sys.argv[2]) if len(sys.argv)>2 else 41)

