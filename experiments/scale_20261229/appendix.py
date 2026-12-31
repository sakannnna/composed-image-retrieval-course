"""Render all five model families and cross-check diagnostics from the frozen CSVs."""
from pathlib import Path
import csv
import math
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
G=OUT/'general'
def read(name):
    with (G/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
DOMAIN={'cirrval':'CIRR 官方验证集','mitval':'MIT-States 留出名词','macir':'MA-CIR 编辑图',"whatsup":"What'sUp 实拍物体与位置",
        'zapval':'UT-Zappos 鞋类','pants':'历史裤装','skirts':'半身裙','shirt':'衬衫'}
ARM={'direct':'直接融合','old678':'原 678','mix3808':'人工服装 3,808','human_balanced':'人工跨域 21,944','all_sources':'最大混合 24,617'}
def render():
    comp={(r['test'],r['arm']):r for r in read('comparison')}
    guard={(r['test'],r['stratum']):r for r in read('guard_test')}
    strata={(r['test'],r['stratum'],r['arm']):r for r in read('by_instruction')}
    counts={(r['pool'],r['indicator']):r for r in read('cirr_retention')}
    assert len(comp)==40
    o=['# 五组模型在八个评测集上的完整结果','',
       'R@K 与条件前五均用百分数，± 后为五个相同种子间的样本标准差。直接融合为单次确定性排序。条件前五只在入围题中计算。新增和丢失分别统计与同种子原 678 模型相比跨过第五名的题数，再对五个种子取均值。直接融合与五份原模型逐一比较。差值使用未取整的原始分数。','',
       '[回到报告](实验报告.md) · [中文总表](results/跨域结果总表.csv) · [逐种子增减](results/general/matched_seeds.csv) · [逐题排名](results/general/ranks/)','']
    for name,txt in DOMAIN.items():
        a=comp[name,'old678']
        o.extend([f"## {txt}（{a['in20']} / {a['total']} 题入围）",'',
          '|方案|R@1|R@5|R@20|条件前五|新增|丢失|R@5 差值（百分点）|','|---|---:|---:|---:|---:|---:|---:|---:|'])
        for k,v in ARM.items():
            r=comp[name,k]
            def fmt(field):
                b=f'{float(r[field]):.2f}'
                if k!='direct' and field!='R20':b+=f" ± {float(r[field+'_sd']):.2f}"
                return b
            assert int(a['in20'])==int(r['in20']) and int(a['total'])==int(r['total'])
            o.append('|'+v+'|'+'|'.join(fmt(z) for z in ('R1','R5','R20','R5_given_R20'))+
                     f"|{float(r['gain_vs_old']):.1f}|{float(r['loss_vs_old']):.1f}|{float(r['delta_pp_vs_old']):+.2f}|")
        o.append('')
    o.extend(['## 自然场景的指令分布与特征敏感性','',
          '前四列数字看训练池，后五列看官方验证集。线索通过英文词表标记，可重叠。主体项影响为跨域模型原始 R@5 减去在同一模型内把该项置平后的 R@5，单位为百分点。其余比率为百分数。','',
          '|词法线索|训练候选|有效题|保留率|有效题占比|验证题|直接 R@5|原 678|人工跨域|主体项影响|',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    names={'color':'颜色','position':'空间位置','count':'数量','action':'动作','environment':'环境与背景','view':'视角','add_remove':'增删或否定','size_shape':'大小形状',
           'compound':'多类线索','compound_not_color':'多类且无颜色词','state_wording':'状态措辞','replace_wording':'替换措辞','all':'全部'}
    for key,label in names.items():
        kk='no_color_compound' if key=='compound_not_color' else key
        r=counts['train',key];b=counts['val',key];g=guard['cirrval',kk]
        def res(arm):return float((comp['cirrval',arm] if kk=='all' else strata['cirrval',kk,arm])['R5'])
        assert (g['total'],g['in20'])==(b['all_queries'],b['effective'])
        assert math.isclose(res('human_balanced'),float(g['full_R5']),abs_tol=1e-7)
        o.append(f"|{label}|{r['all_queries']}|{r['effective']}|{float(r['retention_pct']):.2f}|{float(r['in20_share_pct']):.2f}|{g['total']}|{res('direct'):.2f}|{res('old678'):.2f}|{res('human_balanced'):.2f}|{float(g['full_minus_flat_pp']):+.2f}|")
    o.extend(['','多类表示八类基础词表中至少两类有匹配。状态与替换是补充诊断，未计入该定义。提到状态、数量或替换并不保证要求编辑这些内容。所有规则仅用于分组分析。','',
              '[词表](cirr/lexical.py) · [补充词表与置平计算](diagnostics.py) · [全部指令分层](results/general/by_instruction.csv) · [主体项逐题记录](results/general/guard_rows.csv)',''])
    (HERE/'评测明细.md').write_text('\n'.join(o),encoding='utf-8')
if __name__=='__main__':render()
