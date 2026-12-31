"""Post-freeze diagnostics on stored ranks / features only. No training, model edits or GPU."""
from general_score import indicators, rows_csv
from fit import *
from contrasts import difference
DEST=OUT/'general'
TESTS=['pants','skirts','shirt','cirrval','mitval','macir','whatsup','zapval']
SEEDS5=list(range(41,46))
# Additional, overlapping surface cues. These do not alter the original 8-way
# lexical definition of compound, or any training and checkpoint decisions.
EXTRA_CUES={
    'replace_wording':re.compile(r'\b(instead of|replac\w*|swap\w*|substitut\w*)\b',re.I),
    'state_wording':re.compile(r'\b(open|opened|closed|shut|empty|full|filled|broken|intact|wet|dry|dirty|clean|frozen|melted|lit|unlit|on fire|burning|asleep|awake|dead|alive|cooked|raw|folded|unfolded|covered|uncovered)\b',re.I),
}

def split_flags(name,rs):
    masks=indicators(name,rs)
    masks['all']=np.ones(len(rs),dtype=bool)
    if name=='cirrval':
        for k in ['compound','no_color_word']:masks['not_'+k]=~masks[k]
        masks['no_color_compound']=masks['compound']&masks['no_color_word']
        for k,pattern in EXTRA_CUES.items():masks[k]=np.array([bool(pattern.search(r['text'])) for r in rs])
    if name=='macir':
        masks['replace_object_type']=np.array([a['operation']=='replace' and a['kind'] in ('naive_object','object_reasoning') for a in rs])
    return masks

def stat(key,query_mask,a,b):
    ids=np.where(query_mask)[0];u=a[:,ids];v=b[:,ids];h=(v<=5);o=(u<=5);keep=(v<=20)
    assert np.array_equal(keep,u<=20)
    n=len(ids);m=int(keep[0].sum())
    row=dict(**key,total=n,in20=m)
    for k in (1,5,10,20):
        metric=(v<=k).mean(1)*100
        row[f'R{k}']=metric.mean();row[f'R{k}_sd']=metric.std(ddof=1)
    gains=(h&~o).sum(1);losses=(~h&o).sum(1)
    row.update(hits5=h.sum(1).mean(),gain_vs_old=gains.mean(),loss_vs_old=losses.mean(),
               net_vs_old=(gains-losses).mean(),delta_pp_vs_old=100*(gains-losses).mean()/n,
               gain_sd=gains.std(ddof=1),loss_sd=losses.std(ddof=1),
               R5_given_R20=100*h.sum(1).mean()/m if m else None,
               R5_given_R20_sd=100*h.sum(1).std(ddof=1)/m if m else None,
               missed_retrieval=n-m,missed_rerank=m-h.sum(1).mean())
    return row

def census():
    rec=[];allrows=rows_csv(HERE/'cirr/lexical_rows.csv')
    for tag,sets in [('train',{'cirr1','cirr2','cirr3'}),('dev',{'cirrdev'}),('val',{'cirrval'})]:
        a=[r for r in allrows if r['source'] in sets]
        assert len(a)>0 and all(r['eligible'] in ('0','1') for r in a)
        keep=np.array([r['eligible']=='1' for r in a])
        flags={k:np.array([r[k]=='1' for r in a]) for k in
            'color position count action environment view add_remove size_shape human animal vehicle food built compound no_edit_keyword no_subject_keyword'.split()}
        texts={(s,str(r['i'])):r['text'] for s in sets for r in read(HERE/'cirr'/s/'queries.json')}
        assert len(texts)==len(a)
        for k,pattern in EXTRA_CUES.items():
            flags[k]=np.array([bool(pattern.search(texts[r['source'],r['i']])) for r in a])
        flags['not_color']=~flags['color'];flags['compound_not_color']=flags['compound']&~flags['color']
        flags['one_indicator']=np.array([r['edit_classes']=='1' for r in a])
        flags['three_plus_indicators']=np.array([int(r['edit_classes'])>=3 for r in a])
        flags['all']=np.ones(len(a),dtype=bool)
        for k,sub in flags.items():
            n=int(sub.sum());m=int(sum(keep&sub));p=100*n/len(a);q=100*m/keep.sum()
            rec.append(dict(pool=tag,indicator=k,all_queries=n,effective=m,retention_pct=100*m/n,
                        pool_share_pct=p,in20_share_pct=q,shift_pp=q-p,
                        direct_R5_of_eligible_pct=100*sum(int(r['initial'])<=5 and s for r,s in zip(a,sub))/m if m else None))
    table(DEST/'cirr_retention.csv',rec)
def diagnostic():
    lock=read(DEST/'lock.json');tags=['direct','old678','top3097','mix3808',*lock['arms']]
    arms={r['arm']:int(r['n']) for r in rows_csv(DEST/'means.csv')}
    main='human_balanced'
    results=[];strata=[];tests=[];deltas=[];samples=[];paired=[];profiles=[]
    for name in TESTS:
        saved=rows_csv(DEST/'ranks'/(name+'.csv'));d=bank(name,train=False);rs=d['rows']
        assert all(str(a['i'])==b['i'] and a['target']==b['target'] for a,b in zip(rs,saved)) and len(rs)==len(saved)
        pred={'direct':np.tile(evaluate(None,d),(5,1))}
        for tag in tags[1:]:pred[tag]=np.array([[int(r[f'{tag}_{s}']) for r in saved] for s in SEEDS5])
        old=pred['old678'];new=pred[main]
        flags=split_flags(name,rs)
        for tag,arr in pred.items():
            key=dict(test=name,arm=tag,n=arms[tag])
            results.append(stat(key,flags['all'],old,arr))
            for i,s in enumerate(SEEDS5):
                o=old[i];v=arr[i];m=sum(v<=20)
                paired.append(dict(**key,seed=s,total=len(o),in20=int(m),gain5=int(sum((o>5)&(v<=5))),loss5=int(sum((o<=5)&(v>5))),
                                   hits1=int(sum(v<=1)),hits5=int(sum(v<=5)),conditional_R5=100*sum(v<=5)/m))
            for k,mask in flags.items():
                if mask.sum() and k!='all':strata.append(stat(dict(**key,stratum=k),mask,old,arr))
        # The feature is a per-query z-score. Zero makes it identical across the 20 candidates.
        # Do not change availability, other columns, checkpoint, candidates or normalization.
        cols=load(ORIG/'full.pt')['cols'];j=cols.index('guard')
        flat=dict(d,x=d['x'].clone());flat['x'][:,:,j]=0.
        null=[]
        for i,s in enumerate(SEEDS5):
            ck=load(MODELS/f'{main}_{s}.pt')
            assert torch.equal(torch.tensor(evaluate(ck,d)),torch.tensor(new[i]))
            null.append(evaluate(ck,flat))
        null=np.stack(null)
        base=evaluate(None,d);inside=base<=20
        y=d['y'].clamp_min(0).numpy()
        feature=d['x'].numpy()
        for k,mask in flags.items():
            ind=np.where(mask&inside)[0]
            if len(ind)==0:continue
            for col in ['guard','image','edit','change']:
                x=feature[ind,:,cols.index(col)]
                t=x[np.arange(len(ind)),y[ind]]
                win=((t[:,None]>x).sum(1)+.5*((t[:,None]==x).sum(1)-1))/19
                profiles.append(dict(test=name,stratum=k,feature=col,total=int(mask.sum()),in20=len(ind),
                    target_z=t.mean(),target_below_candidate_mean=int((t<0).sum()),wins_vs_random_inside_pct=100*win.mean(),
                    mean_win_vs_best_direct_negative_pct=100*np.mean(t>x[np.arange(len(ind)),(y[ind]==0).astype(int)])))
            x=feature[ind,:,j];t=x[np.arange(len(ind)),y[ind]]
            g=(new[:,mask]<=5);off=(null[:,mask]<=5);n=mask.sum()
            tests.append(dict(test=name,stratum=k,total=int(n),in20=len(ind),target_guard_z=t.mean(),
                       target_guard_negative_pct=100*np.mean(t<0),full_R5=g.mean()*100,flat_R5=off.mean()*100,
                       full_minus_flat_pp=100*(g.mean()-off.mean()),gain_from_guard=(g&~off).sum(1).mean(),
                       loss_from_guard=(~g&off).sum(1).mean(),conditional_diff_pp=100*(g.sum()-off.sum())/(len(ind)*5)))
            if k in ('all','kind_object','kind_position','kind_both','replace_object_type','replace_wording'):
                deltas.append(difference(null[:,mask],new[:,mask],[r['group'] for r,f in zip(rs,mask) if f],dict(test=name,stratum=k)))
        for i,r in enumerate(rs):
            if not inside[i]:continue
            samples.append(dict(test=name,i=r['i'],a=r['a'],target=r['target'],kind=r['kind'],text=r['text'],
                            initial=r['initial'],target_guard_z=float(feature[i,y[i],j]),old_hits5=int((old[:,i]<=5).sum()),
                            primary_hits5=int((new[:,i]<=5).sum()),flat_hits5=int((null[:,i]<=5).sum()),
                            **{f'guard_flat_rank_{s}':int(null[k,i]) for k,s in enumerate(SEEDS5)}))
        print(name,len(rs),flush=True)
    for p,data in [('metrics',results),('matched_seeds',paired),('by_instruction',strata),('guard_test',tests),
                   ('guard_deltas',deltas),('feature_profiles',profiles),('guard_rows',samples)]:table(DEST/(p+'.csv'),data)
    # All requested models in one compact view.
    table(DEST/'comparison.csv',[r for r in results if r['arm'] in ('direct','old678','mix3808',main,'all_sources')])
if __name__=='__main__':census();diagnostic()
