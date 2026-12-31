"""Fixed alternatives, crossed references and instructions. Run each backend separately."""
import base64, hashlib, importlib, json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/paired_preservation_20261126'
OUT = ROOT / 'results/交叉四问_20261209'
ZH = """折叠凳 凳面颜色 凳腿
雨衣 衣服颜色 门襟
水果 水果种类 容器
毛巾 底色 图案
提灯 灯身颜色 提手
滑板 板面颜色 轮子颜色
书桌 左侧物品 右侧物品
脚凳 坐垫颜色 底座
背包 包身颜色 前袋
蛋糕 糖霜颜色 顶部装饰
阅读桌 左侧物品 右侧物品
茶壶 壶身颜色 壶盖提钮形状
上衣 颜色 袖长
留声机 喇叭颜色 底座颜色
园艺工具 左侧物品 右侧物品
沙发 面料颜色 靠枕
运动鞋 鞋面颜色 固定方式
台灯 灯罩颜色 底座形状
沙滩玩具 左侧物品 右侧物品
行李箱 箱体颜色 表面纹理""".splitlines()

def read(p):
    return json.loads(p.read_bytes())

def save(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')

def design():
    manifest = read(DATA/'manifest.json')
    wording = read(DATA/'visual_audit.json')['wording']
    specs = [s for b in read(DATA/'design.json') for s in b['rows']]
    rng = random.Random(20261209)
    groups = []
    for s, zh in zip(specs, ZH, strict=True):
        scene = s['id']
        files = {m['state']:f for f,m in manifest.items() if m['scene']==scene}
        assert set(files)==set(range(4))
        axes = s['axes']
        values = [a or b for a,b in zip(wording.get(scene,[None,None]),s['values'])]
        texts = [f'Keep the {axes[k]} the same and change the {axes[1-k]}.' for k in range(2)]
        for refs, opts in [([0,3],[1,2]),([1,2],[0,3])]:
            rng.shuffle(refs)
            rng.shuffle(opts)
            gold = [opts.index(r ^ (1 << k)) for r in refs for k in range(2)]
            assert gold in ([0,1,1,0],[1,0,0,1])
            groups.append(dict(scene=scene,zh=zh.split(),texts=texts,values=values,
                               refs=[files[r] for r in refs],opts=[files[o] for o in opts],gold=gold))
    return groups

def held_out(g, t, refs, choices, scene_ids, labels):
    """Pairwise kernel ridge on image changes and whole-sentence embeddings.

    The image kernel compares directions up to sign. Its product with the
    text kernel permits an instruction to reverse a visual preference.
    """
    import torch
    from torch.nn.functional import normalize
    a,b = (normalize(g[c]-g[refs],dim=-1) for c in torch.tensor(choices).T)
    visual = (a@a.T).square()+(b@b.T).square()-(a@b.T).square()-(b@a.T).square()
    scores = {}
    for key in ('learned','visual'):
        pred = torch.empty(len(refs),dtype=torch.float64)
        for scene in sorted(set(scene_ids)):
            test = torch.tensor([x==scene for x in scene_ids])
            train = ~test
            x = normalize(t-t[train].mean(0),dim=-1)
            kernel = visual*(x@x.T) if key=='learned' else visual
            y = torch.tensor([1.-2.*labels[i] for i in train.nonzero().flatten().tolist()],dtype=g.dtype)
            mat = kernel[train][:,train]
            w = torch.linalg.solve(mat + torch.eye(len(y),dtype=g.dtype), y)
            pred[test] = kernel[test][:,train]@w
        scores[key] = torch.stack([pred/2,-pred/2],dim=1).tolist()
    return scores

def score(mode, paths, refs, texts, choices, vocab, scene_ids, labels):
    if mode in ('clip4cir','magiclens'):
        runner = importlib.import_module(mode+'_fashion_run')
        import paired_edits_model_scores as other
    import torch
    from torch.nn.functional import normalize
    torch.set_num_threads(3)
    def take(mat):
        return mat.cpu().gather(1,torch.tensor(choices)).tolist()
    with torch.inference_mode():
        if mode!='clip':
            mat,_,meta = getattr(other,'score_'+mode)(runner,paths,refs,texts)
            meta.pop('control',None)
            return {mode:take(mat)},meta
        from train_synthetic_transfer import encode_photos
        from train_candidate_ranker import encode_captions
        from train_lincir_adapter import Retriever
        raw = encode_photos(paths)
        g = normalize(raw,dim=-1)
        t = encode_captions(texts)
        result = {'sum':take((g[refs].double() @ g.double().T + t.double() @ g.double().T)/2)}
        result.update(held_out(g.double(),t.double(),refs,choices,scene_ids,labels))
        model = Retriever()
        result['lincir'] = take(model.predict(*model.prefix(raw[refs],texts)).cpu() @ g.T)
        # The structured branch sees the two value phrases per axis, without image labels.
        pairs = sorted({tuple(v) for vs in vocab for v in vs})
        enc = encode_captions(['a photo of '+w for pair in pairs for w in pair]).double()
        proj = g.double() @ normalize(enc[1::2]-enc[::2],dim=-1).T
        result['axis'] = []
        result['static'] = []
        for r,cs,vs in zip(refs,choices,vocab):
            p = proj[:,[pairs.index(tuple(v)) for v in vs]]
            keep,change = (p[cs]-p[r]).abs().T
            result['axis'].append((change-keep).tolist())
            result['static'].append((-change-keep).tolist())
        return result,dict(device=torch.cuda.get_device_name(),encoder='CLIP ViT-L/14',adapter='zero')

def main(mode):
    OUT.mkdir(exist_ok=True,parents=True)
    groups = design()
    names = sorted(read(DATA/'manifest.json'))
    paths = [DATA/'images'/n for n in names]
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    sig = hashlib.sha256(json.dumps([groups,hashes],sort_keys=True).encode()).hexdigest()
    if mode!='build':
        start = time.perf_counter()
        rows = [(g,r,k) for g in groups for r in g['refs'] for k in range(2)]
        scores,meta = score(mode,paths,[names.index(r) for g,r,k in rows],
            [g['texts'][k] for g,r,k in rows],[[names.index(c) for c in g['opts']] for g,r,k in rows],
            [[g['values'][k],g['values'][1-k]] for g,r,k in rows],
            [g['scene'] for g,r,k in rows], [y for g in groups for y in g['gold']])
        save(OUT/(mode+'.json'),dict(signature=sig,meta=meta,scores=scores,seconds=time.perf_counter()-start))
        print(mode, time.perf_counter()-start)
        return
    summary = {}
    for mode in ['clip','clip4cir','magiclens']:
        run = read(OUT/(mode+'.json'))
        assert run['signature']==sig
        for m,arr in run['scores'].items():
            assert len(arr)==4*len(groups)
            counts = []
            for i,g in enumerate(groups):
                pred = [-1 if abs(a-b)<=1e-8 else int(b>a) for a,b in arr[4*i:4*i+4]]
                g.setdefault('pred',{})[m] = pred
                counts.append(sum(a==b for a,b in zip(pred,g['gold'])))
            summary[m]=dict(correct=sum(counts),passed=counts.count(4),hist=[counts.count(i) for i in range(5)],
                            both=sum(counts[i:i+2]==[4,4] for i in range(0,len(counts),2)))
    assert summary['sum']['passed']==summary['static']['passed']==0
    print(summary)
    payload = dict(groups=groups,summary=summary,signature=sig,hashes=hashes)
    save(OUT/'results.json',payload)
    payload['images']={p.name:'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode() for p in paths}
    html = Path(__file__).with_name('crossed_template.html').read_text(encoding='utf8')
    (OUT/'index.html').write_text(html.replace('__DATA__',json.dumps(payload,ensure_ascii=False)),encoding='utf8')

if __name__=='__main__':
    main(sys.argv[1])
