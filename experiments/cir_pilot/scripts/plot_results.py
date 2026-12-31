"""Static scientific figures; can use the pre-existing system Python packages."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    folder=ROOT/'results/pilot'
    metrics=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    diag=json.loads((folder/'diagnostics.json').read_text(encoding='utf-8'))
    ext=json.loads((folder/'extension_diagnostics.json').read_text(encoding='utf-8'))
    out=ROOT/'results/展示'
    out.mkdir(parents=True,exist_ok=True)
    methods=list(metrics)
    labels=['Image only','Text only','Equal fusion','LinCIR','SEARLE-XL']
    colors=['#8998a4','#bd9a6e','#6e9ca5','#097e96','#5366a6']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    fig,axs=plt.subplots(1,2,figsize=(13,4.8),layout='constrained')
    for j,key in enumerate(['R@1','R@100']):
        vals=[metrics[m]['overall'][key] for m in methods]
        axs[j].barh(labels,vals,color=colors,height=.62)
        axs[j].invert_yaxis();axs[j].set_xlim(0,108);axs[j].set_xlabel('Queries with labeled target in top K (%)')
        axs[j].set_title(key+' | 100 fixed development queries',loc='left',weight='bold')
        for i,v in enumerate(vals):axs[j].text(v+1,i,f'{v:.0f}%',va='center')
        axs[j].grid(axis='x',alpha=.15);axs[j].set_axisbelow(True)
    fig.suptitle('MA-CIR pilot: full gallery of 2,298 images (reference excluded)',fontsize=14,weight='bold')
    fig.savefig(out/'retrieval_summary.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    conditions=['add','remove','replace'];x=np.arange(3);width=.15
    for i,m in enumerate(methods):
        vals=[metrics[m]['condition_type'][c]['R@1'] for c in conditions]
        ax.bar(x+(i-2)*width,vals,width=width,label=labels[i],color=colors[i])
    ax.set_xticks(x,[f'{c.title()} (n={metrics[methods[0]]["condition_type"][c]["n"]})' for c in conditions]);ax.set_ylabel('Recall@1 (%)');ax.set_ylim(0,70)
    ax.set_title('Performance by modification type | development pilot',loc='left',weight='bold');ax.legend(ncol=3,frameon=False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(out/'modification_types.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.6),layout='constrained')
    left=np.zeros(len(methods))
    for key,label,color in [('top1_correct','Target at rank 1','#169575'),('rank_2_to_100','Target at ranks 2-100','#dcad54'),('outside_top100','Target outside top 100','#be6d64')]:
        vals=[diag[m].get(key,0) for m in methods]
        ax.barh(labels,vals,left=left,label=label,color=color,height=.62)
        for i,(v,l) in enumerate(zip(vals,left)):
            if v>=5:ax.text(l+v/2,i,str(v),ha='center',va='center',color='white' if key=='top1_correct' else '#182c3c')
        left+=vals
    ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Number of queries (n=100)');ax.set_title('Where does the labeled target fall?',loc='left',weight='bold');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,frameon=False)
    fig.savefig(out/'failure_location.png',dpi=170);plt.close(fig)
    print('CREATED three scientific figures',flush=True)


if __name__=='__main__':main()
