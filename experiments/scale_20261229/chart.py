"""Static 16:9 plot from reviewed, full-denominator CSV rows. No smoothing."""
from pathlib import Path
import csv, sys, re, math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.ticker import MaxNLocator
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
for f in ['msyh.ttc','msyhbd.ttc']:
    if Path('C:/Windows/Fonts',f).exists():fontManager.addfont('C:/Windows/Fonts/'+f)
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'svg.fonttype':'path','pdf.fonttype':42})
ink='#162C40';gray='#526C7B';blue='#036A9A';green='#008271';red='#BB532A'
def get(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(fig,name):
    for fmt in ('png','svg'):fig.savefig(OUT/(name+'.'+fmt),dpi=160,facecolor='white')
    plt.close(fig)
def legacy():
    rs=get(OUT/'original_means.csv')
    fig=plt.figure(figsize=(16,9))
    fig.text(.067,.884,'上衣训练题从 100 增至 678，裤装前五命中率提高 1.70 个百分点',fontsize=25,weight='bold',color=ink)
    fig.text(.067,.811,'同一训练池按关联商品分组，逐档增加样本。旧裤装测试集共 394 题，未入围目标按失败计。',fontsize=16,color=gray)
    ax=fig.add_axes([.095,.215,.785,.52])
    rs=sorted([r for r in rs if r['test']=='pants'],key=lambda r:int(r['n']))
    xx=[int(r['n']) for r in rs[1:]];yy=[float(r['R5_mean']) for r in rs[1:]];se=[float(r['R5_sd']) for r in rs[1:]]
    ax.set(xlim=(30,750),ylim=(16,32),yticks=range(16,33,4),xticks=xx)
    ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=15,colors=gray,pad=10)
    ax.grid(axis='y',color='#E1EAEE');ax.set_axisbelow(True)
    ax.set_ylabel('全量 R@5  (%)',fontsize=16,labelpad=18,color=ink)
    ax.set_xlabel('有效训练题数',fontsize=16,labelpad=14,color=ink)
    ax.errorbar(xx,yy,yerr=se,color=blue,fmt='o-',ms=11,mec='white',mew=1.8,lw=3.4,elinewidth=2,capsize=7,capthick=2)
    for x,y,s in zip(xx,yy,se):
        ax.text(x,y+s+.6,f'{y:.2f}%',color=blue,fontsize=19,weight='bold',ha='center')
    for key,color,label in [('R20_mean',green,'召回上限'),('R5_mean',gray,'直接融合')]:
        v=float(rs[0][key]);ax.axhline(v,ls=(0,(5,5)),lw=1.6,c=color)
        ax.text(761,v,label+'\n'+f'{v:.2f}%',color=color,va='center',fontsize=14)
    fig.text(.067,.047,'点为 10 个种子的均值，误差线为 ±1 个样本标准差。三档均使用原 256 参数模型，固定每题 20 个候选。',fontsize=13.5,color=gray)
    write(fig,'original_curve')
if __name__=='__main__':legacy()
