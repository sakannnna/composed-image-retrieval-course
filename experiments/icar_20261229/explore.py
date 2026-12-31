"""Build the offline What'sUp pair viewer from the saved CPU scores."""
import json
import os
from base import ROOT, D, O, SEEDS, data, load, read, rows, wu_pairs, torch

OUT = ROOT / '实拍逐对核验.html'


def collect():
    dataset = data('whatsup')
    pred = load(O / 'scores/whatsup.pt')
    post = load(O / 'scores/whatsup_post.pt')
    names = dataset['ids']
    ids = {n: k for k, n in enumerate(names)}
    assert pred['ids'] == names and pred['seeds'] == SEEDS
    assert torch.equal(pred['j'], dataset['j'])
    photos = read(D / 'manifest.json')['images']
    files = []
    for n in names:
        path = D / 'images' / n
        assert path.is_file() and path.stat().st_size > 0
        files.append([os.path.relpath(path, ROOT).replace(chr(92), '/'), photos[n]['caption']])
    methods = ['base', 'learned', 'local']
    scores = torch.stack([pred['scores']['base'], pred['scores']['learned'], post['local']])
    assert scores.shape == (3, 5, 1200, 20) and torch.isfinite(scores).all()
    order = scores.argsort(dim=-1, descending=True, stable=True)
    ranks = (order.argsort(dim=-1) + 1).tolist()
    top = dataset['j'].expand_as(order).gather(-1, order[..., :1]).squeeze(-1).tolist()
    values = scores.tolist()
    pairs = []
    for p in wu_pairs(dataset):
        if p['pair'] != 'object_both':
            continue
        i, j = p['i'], p['j']
        a, b = [dataset['rows'][q] for q in (i, j)]
        assert a['a'] == b['a'] and (a['kind'], b['kind']) == ('object', 'both')
        def cell(m, s, q, own, other):
            r, v = ranks[m][s][q], values[m][s][q]
            gap = v[own] - v[other] if min(own, other) >= 0 else None
            return [top[m][s][q], r[own] if own >= 0 else None,
                    r[other] if other >= 0 else None, gap]
        aa, ab, bb, ba = p['slots']
        pair = dict(ref=ids[a['a']], group=a['group_id'], full=min(p['slots']) >= 0,
                    qs=[[r['qid'], r['text'], ids[r['target']]] for r in (a, b)],
                    metrics=[[[cell(m, s, i, aa, ab), cell(m, s, j, bb, ba)]
                              for m in range(3)] for s in range(5)])
        pairs.append(pair)
    assert len(pairs) == len(files) == len(set(p['ref'] for p in pairs)) == 400
    assert sum(p['full'] for p in pairs) == 268
    # Independently recompute all per-seed counts shown in the viewer.
    raw = rows(O / 'pairs_seeds.csv') + rows(O / 'post_pairs_seeds.csv')
    totals = {(r['method'], int(r['seed'])): r for r in raw
              if r['gallery'] == 'whatsup' and r['pair'] == 'object_both'}
    for m, method in enumerate(methods):
        for s, seed in enumerate(SEEDS):
            gold = totals[method, seed]
            cases = [p['metrics'][s][m] for p in pairs]
            ok = sum(all(c[3] is not None and c[3] > 0 for c in case) for case in cases)
            win = sum(all(c[1] == 1 for c in case) for case in cases)
            assert [400, 268, ok, win] == [int(gold[k]) for k in ('n', 'eligible', 'ok', 'both1')]
            for p, case in zip(pairs, cases):
                for q, c in zip(p['qs'], case):
                    assert (c[0] == q[2]) == (c[1] == 1)
    return dict(files=files, pairs=pairs, seeds=SEEDS)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>实拍逐对核验 · What'sUp</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#173849;font:15px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1370px;margin:auto;padding:20px 3vw}header,.bar,nav,.head{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.head{justify-content:space-between}h1,h2,h3,p,figure{margin:0}h1{font-size:26px;letter-spacing:.02em}h2{font-size:18px}h3{font-size:16px}
small,.dim,footer{color:#4c6571;font-size:13px}button,select,input{font:inherit;color:inherit;background:white;border:1px solid #9eb6c0;border-radius:5px;padding:5px 8px}
button,select{cursor:pointer}button:hover{background:#e1f3f3}:focus-visible{outline:3px solid #287bca;outline-offset:2px}input{width:75px}
.bar{background:#163e51;color:white;margin:13px 0;padding:10px 13px;border-radius:7px}.bar :is(select,button,input){color:#153a4a;border-color:#fff}
label{display:flex;align-items:center;gap:6px}nav{margin-left:auto;gap:6px}form{display:flex;gap:4px}summary{cursor:pointer}details{margin:8px 0;color:#405d6e}
#count{min-width:75px;text-align:center}#overview{display:flex;flex-wrap:wrap;align-items:center;gap:10px 26px;margin:8px 0}
#overview span{display:inline-block}#overview b{font-size:17px}#overview small{display:block}strong{font-weight:600}
.good{color:#006b54}.bad{color:#a23b18}.later{color:#874719}.head{padding:10px 0}
.grid{display:grid;grid-template-columns:1.04fr 1.35fr repeat(3,1fr);gap:1px;background:#d6e2e6;border:1px solid #d6e2e6;border-radius:7px;overflow:hidden}
section,aside{background:white;padding:11px;min-width:0}aside{grid-row:1/3;background:#e6eff2}.gold{background:#fafdff}
a{color:#1b5872}figure a{display:block;cursor:zoom-in}img{width:100%;display:block;object-fit:contain;aspect-ratio:4/3;background:#e9edef}
h3{margin-bottom:7px}figcaption{font-size:13px;margin-top:6px;line-height:1.45}section p,aside p{margin-top:6px;font-size:14px;line-height:1.4}
aside hr{border:none;border-top:1px solid #bbd0d7;margin:16px 0}footer{padding:12px 0}.metric{display:flex;flex-wrap:wrap;gap:4px 12px;justify-content:space-between}
@media(max-width:980px){.grid{grid-template-columns:repeat(3,1fr)}aside{grid-row:auto;grid-column:1/-1;display:grid;grid-template-columns:minmax(120px,25%) auto;gap:15px}.gold{grid-column:1/-1;display:flex;gap:15px;align-items:center}.gold figure{width:25%;flex-shrink:0}nav{margin-left:0}}
@media(max-width:620px){main{padding:12px}h1{font-size:21px}section,aside{padding:7px}h3{font-size:14px}section p,.metric{font-size:12px}.gold figure{width:36%}.bar{padding:8px}#overview{gap:10px}#overview b{font-size:15px}.metric{display:grid;gap:2px}aside hr{margin:7px 0}}
</style>
<main>
<header><h1>同一张实拍，换一句要求</h1><span>What'sUp　400 对历史题 · 每问前 20 张</span></header>
<div id="overview"></div>
<details><summary>双入围、双首位和补测怎么读？</summary>
<p>双入围要求两张目标图在两问各自的前 20 中都出现。268 对满足条件，只有两问的本题目标分数都严格高于另一目标才算“双序正确”。其余 132 对不参加双序比较。</p>
<p>双首位按全部 400 对计算，要求两问的第一张都命中各自目标。检索同分保留原候选顺序。上方统计随种子变动，不受筛选影响。</p>
<p>基线是 human_balanced，锁定版为 learned。补测 local 在查看主结果后改用候选内标准化，沿用旧题和候选。纠正、退化和仍错以基线为起点，只统计双入围的双序变化。</p>
</details>
<div class="bar">
<label>种子<select id="seed"></select></label>
<label>对比基线<select id="method"><option value="1">锁定版</option><option value="2">补测</option></select></label>
<label>筛选<select id="filter"></select></label>
<nav><button id="prev">上一对</button><span id="count"></span><button id="next">下一对</button>
<form id="go"><input aria-label="原始对号" id="num" type="number" min="1" max="400" required><button>跳转</button></form></nav>
</div>
<div id="panel" aria-live="polite"></div>
<footer>分差 = 本题目标分 − 另一目标分。缺席表示未入该问前 20，分差无法计算。点击照片打开原图。方向键 ← → 切换，按原始对号跳转至筛选之外时会恢复全部。</footer>
</main>
<script>
const data=__DATA__;
const $=id=>document.getElementById(id), {pairs,files,seeds}=data
const names=['基线','锁定版','补测'], methods=['base','learned','local']
const tests=['全部','双入围','未双入围','纠正','仍错','退化','保持正确','双首位','本题目标缺席']
let seed=0, method=1, filter=0, cur=0, shown=[]
const ok=(p,m)=>p.full && p.metrics[seed][m].every(c=>c[3]>0)
const win=(p,m)=>p.metrics[seed][m].every(c=>c[1]===1)
function state(p){return !p.full?2:ok(p,0)?(ok(p,method)?6:5):(ok(p,method)?3:4)}
function match(p,k){return k===0 || (k===1&&p.full) || k===state(p) || (k===7&&win(p,method)) || (k===8&&p.metrics[seed][0].some(c=>c[1]===null))}
function photo(n,label){
 const [path,alt]=files[n]
 return '<figure><a target="_blank" rel="noopener" href="'+path+'"><img src="'+path+'" alt="'+alt+'" title="'+alt+'"></a><figcaption>'+label+'</figcaption></figure>'
}
function rank(n){return n===null?'缺席':'第 '+n+' 名'}
function gap(x){return x===null?'—':(x>0?'+':'')+(Math.abs(x)<.0005&&x!==0?x.toExponential(2):x.toFixed(3))}
function row(p,t){
 const [id,text,n]=p.qs[t], title=t?'B　换物并移动':'A　只换物'
 let out='<section class="gold">'+photo(n,'目标 '+(t?'B':'A')+'　'+id)+'<div><h3>'+title+'</h3><p lang="en">'+text+'</p></div></section>'
 p.metrics[seed].forEach((pair,m)=>{
   const [pic,r,o,d]=pair[t], label=pic===n?'命中本题目标':pic===p.qs[1-t][2]?'选了另一目标':'选了其他图'
   out+='<section><h3 class="'+(m===2?'later':'')+'">'+names[m]+'首位</h3>'+photo(pic,'<b class="'+(pic===n?'good':'bad')+'">'+label+'</b>')+
   '<p class="metric"><span>本题 '+rank(r)+'</span><span>另题 '+rank(o)+'</span></p><p class="'+(d===null?'dim':d>0?'good':'bad')+'">分差 '+gap(d)+'</p></section>'
 })
 return out
}
function render(){
 const pos=shown.indexOf(cur)
 $('count').textContent=(pos+1)+' / '+shown.length
 $('prev').disabled=$('next').disabled=shown.length<2
 if(pos<0){$('panel').textContent='没有符合条件的题对，请切换筛选。';return}
 const p=pairs[cur]
 $('num').value=cur+1
 const verdict=names.map((name,m)=>'<p><b>'+name+'</b><br>'+(p.full?(ok(p,m)?'<span class="good">双序正确</span>':'<span class="bad">双序未通过</span>'):'不计双序')+' · '+(win(p,m)?'双首位':'未达双首位')+'</p>').join('')
 $('panel').innerHTML='<div class="head"><h2>第 '+(cur+1)+' 对　'+p.group+'</h2><span>'+ (p.full?'双入围　基线 → '+names[method]+'　'+tests[state(p)]:'未双入围')+'</span></div><div class="grid"><aside>'+photo(p.ref,'两问共用的参考图')+'<div><h3>本对结果</h3>'+verdict+'<hr><small>补测在查看锁定版结果后调整了分数尺度。</small></div></aside>'+row(p,0)+row(p,1)+'</div>'
}
function reset(){
 seed=Number($('seed').value);method=Number($('method').value)
 $('overview').innerHTML='<span>当前种子 · 全部题对<small>双序正确 / 268　双首位 / 400</small></span>'+names.map((name,m)=>'<span><strong class="'+(m===2?'later':'')+'">'+name+'</strong>　<b>'+pairs.filter(p=>ok(p,m)).length+'</b> / 268　<b>'+pairs.filter(p=>win(p,m)).length+'</b> / 400<small>'+methods[m]+(m===2?'　看过主结果后补测':'')+'</small></span>').join('')
 $('filter').innerHTML=tests.map((test,k)=>'<option value="'+k+'">'+test+' · '+pairs.filter(p=>match(p,k)).length+'</option>').join('')
 $('filter').value=filter
 shown=pairs.map((_,i)=>i).filter(i=>match(pairs[i],filter))
 if(!shown.includes(cur))cur=shown[0]??-1
 render()
}
function step(direction){if(shown.length){cur=shown[(shown.indexOf(cur)+direction+shown.length)%shown.length];render()}}
$('seed').innerHTML=seeds.map((n,k)=>'<option value="'+k+'">'+n+'</option>').join('')
$('seed').onchange=$('method').onchange=reset
$('filter').onchange=()=>{filter=Number($('filter').value);cur=-1;reset()}
$('prev').onclick=()=>step(-1)
$('next').onclick=()=>step(1)
$('go').onsubmit=e=>{e.preventDefault();cur=Number($('num').value)-1;if(!shown.includes(cur))filter=0;reset()}
document.onkeydown=e=>{if(!['INPUT','SELECT'].includes(e.target.tagName)&&!e.altKey&&!e.ctrlKey&&!e.metaKey){if(e.key==='ArrowLeft')step(-1);if(e.key==='ArrowRight')step(1)}}
reset()
</script></html>"""


if __name__ == '__main__':
    obj = collect()
    payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    page = PAGE.replace('__DATA__', payload.replace('</', r'<\/'))
    OUT.write_text(page, encoding='utf-8')
    print(len(obj['pairs']), 'pairs verified, 400 photo links, 15 per-seed results.')

