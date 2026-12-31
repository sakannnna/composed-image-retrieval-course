"""Figures from measured rows. All values in percentage points, uncertainty is seed SD."""
from chart import *
def curve_rows(rs,test,prefix):
    return sorted([r for r in rs if r['test']==test and re.fullmatch(prefix+'[0-9]+',r['arm'])],key=lambda r:int(r['n']))
def panel(fig,left,rs,test,pre,title,c,unit):
    obs=curve_rows(rs,test,pre)
    xx=np.arange(len(obs))
    yy=np.array([float(r['R5_mean']) for r in obs]);se=np.array([float(r['R5_sd']) for r in obs])
    nn=[int(r['n']) for r in obs]
    n_eval=int(obs[0]['total']);n=int(obs[0]['seeds'])
    v=next(r for r in rs if r['test']==test and r['arm']=='direct')
    delta=yy[-1]-yy[0];ceiling=float(v['R20_mean'])
    fig.text(left,.74,title,fontsize=18.5,color=c,weight='bold')
    fig.text(left,.68,f'{n_eval:,} 题   /   {n} 个种子   /   R@20 固定为 {ceiling:.2f}%',fontsize=14.5,color=gray)
    ax=fig.add_axes([left+.038,.26,.376,.365])
    low=min(yy-se);high=max(yy+se)
    step=max(.5,math.ceil((high-low)*2/3)/2)
    lower=math.floor(low/step)*step
    upper=math.ceil(high/step)*step
    if upper-high<.32*step:upper+=step
    if low-lower<.2*step:lower-=step
    ax.set(ylim=(lower,upper+.23*step),xlim=(-.43,len(obs)-.57),xticks=xx,yticks=np.arange(lower,upper+.1*step,step))
    ax.set_xticklabels([f'{k:,}' for k in nn])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=12.3,colors=gray,pad=9)
    ax.grid(axis='y',color='#DBE5EB');ax.set_axisbelow(True)
    ax.errorbar(xx,yy,yerr=se,color=c,fmt='o-',ms=10.2,mec='white',mew=1.8,lw=2.7,elinewidth=1.8,capsize=5.1,capthick=1.8)
    for x,y,s in zip(xx,yy,se):ax.text(x,y+s+.15*step,f'{y:.2f}',color=ink,fontsize=13.1,weight='bold',ha='center',va='bottom')
    fig.text(left+.223,.142,f'{nn[0]:,} → {nn[-1]:,} 题    {delta:+.2f} 个百分点',fontsize=16,color=c,weight='bold',ha='center')
    return obs
def scale():
    fig=plt.figure(figsize=(16,9))
    fig.text(.055,.904,'有效训练题增加后，重排还能多找回多少目标？',weight='bold',color=ink,fontsize=28)
    fig.text(.055,.836,'纵轴为全量 R@5（%），横轴为实际有效训练题数。每条线只比较同一训练池和同一评测集。',color=gray,fontsize=16)
    a=panel(fig,.055,get(OUT/'means.csv'),'pants','top','上衣人工描述训练   /   历史裤装测试',blue,'')
    b=panel(fig,.535,get(OUT/'general/means.csv'),'cirrval','cirr','CIRR 自然场景训练   /   官方验证集',green,'')
    fig.text(.055,.045,'训练档位等距展示。点为均值，误差线为 ±1 个种子间样本标准差。固定每题前 20 个候选，未入围计失败。两图纵轴范围不同。',fontsize=12.7,color=gray)
    write(fig,'scale_curve')
    with (OUT/'scale_curve.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a+b)
def transfer():
    rows=get(OUT/'general/transfer.csv')
    obs={(r['test'],r['arm']):float(r['R5_mean']) for r in rows}
    names=[('cirrval','CIRR 自然场景'),('mitval','MIT 物体状态'),('macir','MA-CIR 编辑图'),('whatsup','实拍物体与位置'),('zapval','UT 鞋类'),('pants','历史裤装'),('skirts','半身裙'),('shirt','衬衫')]
    names=[(k,v) for k,v in names if (k,'old678') in obs]
    yy=np.arange(len(names))[::-1]
    before=np.array([obs[k,'old678'] for k,v in names]);after=np.array([obs[k,'human_balanced'] for k,v in names]);diff=after-before
    fig=plt.figure(figsize=(16,9))
    fig.text(.063,.89,'从上衣到通用场景，哪些测试集受益？',fontsize=27,color=ink,weight='bold')
    fig.text(.063,.817,'同一评测集内比较全量 R@5，按 5 个相同种子取均值。右侧为跨域模型相对原 678 题模型的变化。',fontsize=16,color=gray)
    ax=fig.add_axes([.47,.167,.448,.54])
    bound=max(1,max(abs(diff))*1.36)
    ax.set(ylim=(-.6,len(yy)-.4),xlim=(-bound,bound))
    ax.barh(yy,diff,height=.39,color=[green if d>=0 else red for d in diff])
    ax.axvline(0,color='#869BA7',lw=1.1)
    ax.spines[:].set_visible(False);ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.set_axisbelow(True);ax.grid(axis='x',color='#E2EBEE')
    ax.tick_params(length=0,labelsize=12,colors=gray,pad=7)
    for y,(k,label),a,b,d in zip(yy,names,before,after,diff):
        loc=.167+.54*(y+.6)/(len(yy)+.2)
        for x,txt,ha in [(.064,label,'left'),(.321,f'{a:.2f}%','right'),(.431,f'{b:.2f}%','right')]:
            fig.text(x,loc,txt,fontsize=15,va='center',ha=ha,color=ink)
        ax.text(d+(.026*bound if d>=0 else -.026*bound),y,f'{d:+.2f}',ha='left' if d>=0 else 'right',va='center',fontsize=14,weight='bold',color=green if d>=0 else red)
    for x,txt,ha in [(.064,'评测集','left'),(.321,'原 678 题','right'),(.431,'跨域模型','right'),(.693,'R@5 差值（百分点）','center')]:
        fig.text(x,.732,txt,ha=ha,weight='bold',color=gray,fontsize=14)
    fig.text(.063,.053,'跨域模型采用全部上衣、连衣裙和 CIRR 人工题，按领域等权训练。图库规模与标签来源不同，不横向比较绝对命中率。',color=gray,fontsize=13.4)
    write(fig,'transfer')
if __name__=='__main__':scale();transfer()
