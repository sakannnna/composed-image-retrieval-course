"""Offline adapters for locked six-way candidate sets. No label file is read."""
from anti_set import *
import importlib,time
def run(mode):
    rows,names,paths=inputs()
    idx={n:i for i,n in enumerate(names)}
    refs=[idx[r['reference']] for r in rows]
    choices=[[idx[n] for n in r['candidates']] for r in rows]
    texts=[r['instruction'] for r in rows]
    if mode in ['clip4cir','magiclens']:
        runner=importlib.import_module(mode+'_fashion_run')
    import torch
    import torch.nn.functional as F
    from PIL import Image
    torch.set_num_threads(4)
    results={}
    def take(mat):return mat.cpu().gather(1,torch.tensor(choices))
    def record(k,v):
        assert v.shape==(len(rows),6) and torch.isfinite(v).all(),k
        results[k]=v.cpu().tolist()
    def weights(p):return torch.load(p,map_location='cpu',weights_only=True)
    with torch.inference_mode():
        if mode in ('clip4cir','magiclens'):
            import paired_edits_model_scores as pm
            mat,control,meta=getattr(pm,'score_'+mode)(runner,paths,refs,texts)
            record(mode,take(mat));record(mode+'_add',take(control))
        elif mode=='editclip':
            from transformers import CLIPModel,CLIPTokenizerFast,CLIPImageProcessor
            p=ROOT/'weights/clip-vit-large-patch14'
            device='cuda' if torch.cuda.is_available() else 'cpu'
            model=CLIPModel.from_pretrained(ROOT/'weights/EditCLIP',local_files_only=True).eval().to(device)
            proc=CLIPImageProcessor.from_pretrained(p,local_files_only=True)
            tok=CLIPTokenizerFast.from_pretrained(p,local_files_only=True)
            px=[]
            for path in paths:
                with Image.open(path) as im:px.append(proc(images=im.convert('RGB'),return_tensors='pt').pixel_values[0])
            px=torch.stack(px)
            pairs=sorted({(r,c) for r,cs in zip(refs,choices) for c in cs})
            pairidx={x:i for i,x in enumerate(pairs)}
            feats=[]
            for i in range(0,len(pairs),8):
                a,b=zip(*pairs[i:i+8])
                v=torch.cat([px[list(a)],px[list(b)]],1).to(device)
                feats.append(F.normalize(model.get_image_features(pixel_values=v),dim=-1).cpu())
            t=torch.cat([F.normalize(model.get_text_features(**tok(texts[i:i+16],padding=True,return_tensors='pt').to(device)),dim=-1).cpu() for i in range(0,len(texts),16)])
            record(mode,(torch.cat(feats)[[[pairidx[r,c] for c in cs] for r,cs in zip(refs,choices)]]*t[:,None]).sum(-1))
        elif mode=='clip':
            from train_synthetic_transfer import encode_photos
            from train_candidate_ranker import encode_captions,make_features,Ranker,OUT as old
            from train_paired_preservation import ClauseRanker,OUT as paired
            from train_lincir_adapter import Retriever,OUT as tuned
            g=encode_photos(paths);gn=F.normalize(g,dim=1)
            t=encode_captions(texts)
            record('image',take(gn[refs]@gn.T));record('text',take(t@gn.T))
            record('clip_add',take((gn[refs]+t)@gn.T))
            model=Retriever()
            def prefix():
                return [model.prefix(g[refs[i:i+16]],texts[i:i+16]) for i in range(0,len(refs),16)]
            def encoded(xs):return torch.cat([model.predict(x,eos).cpu() for x,eos in xs])
            xs=prefix()
            lin=encoded(xs)
            record('lincir',take(lin@gn.T))
            for key in ['ordinary','sibling','A','B']:
                runs=[]
                for seed in [20261124,20261125,20261126]:
                    if key in ('A','B'):
                        p=ROOT/'results/合成训练对照_20261125'/str(seed)/(key+'.pt')
                    else:p=(tuned if seed==20261124 else tuned/f'seed_{seed}')/f'lincir_{key}.pt'
                    model.restore(weights(p)['weights'])
                    runs.append(take(encoded(xs)@gn.T))
                record('tuned_'+key,torch.stack(runs).mean(0))
            model.reset()
            model.phi.load_state_dict(weights(ROOT/'weights/searle/SEARLE_ViT-L14.pt')['Phi'])
            record('searle',take(encoded(prefix())@gn.T))
            raw=make_features(dict(lincir=lin,text_only=t),g[choices],g[refs])
            edits=[next(s for s in x.rstrip('.').split('. ') if not s.startswith('Keep ')) for x in texts]
            et=encode_captions(['a photo of '+s for s in edits])
            sem=torch.stack([take(et@gn.T),raw[:,:,2]],-1)
            rel=(sem-sem.mean(1,keepdim=True))/sem.std(1,keepdim=True,unbiased=False).clamp_min(.02)
            ext=torch.cat([raw,sem,rel,torch.ones_like(raw[:,:,:1])],-1)
            record('clauses_fixed',rel.mean(-1))
            for key in ('linear','mlp','paired','clauses'):
                runs=[]
                for seed in (41,42,43):
                    m=ClauseRanker() if key=='clauses' else Ranker('linear' if key=='linear' else 'mlp')
                    m.load_state_dict(weights((old if key in ('linear','mlp') else paired)/f'{key}_{seed}.pt'))
                    runs.append(m.eval()(ext if key=='clauses' else raw))
                record(key,torch.stack(runs).mean(0))
            # Refit old interaction kernel only on the 20 archived synthetic scenes.
            from crossed_retrieval import design,DATA
            train=design()
            files=sorted(read(DATA/'manifest.json'))
            z=F.normalize(encode_photos([DATA/'images'/f for f in files]),dim=1).double()
            tr=[(files.index(r),[files.index(c) for c in h['opts']],h['texts'][k],h['gold'][2*j+k]) for h in train for j,r in enumerate(h['refs']) for k in range(2)]
            a,b=[F.normalize(z[[x[1][c] for x in tr]]-z[[x[0] for x in tr]],dim=-1) for c in (0,1)]
            tx=encode_captions([x[2] for x in tr]).double()
            mu=tx.mean(0);tx=F.normalize(tx-mu,dim=1)
            ker=((a@a.T).square()+(b@b.T).square()-(a@b.T).square()-(b@a.T).square())*(tx@tx.T)
            w=torch.linalg.solve(ker+torch.eye(len(tr)),torch.tensor([1-2*x[3] for x in tr]).double())
            delta=F.normalize(gn[choices].double()-gn[refs,None].double(),dim=-1)
            record('kernel',(((delta@a.T).square()-(delta@b.T).square())*((F.normalize(t.double()-mu,dim=1)@tx.T)*w)[:,None]).sum(-1))
        else:raise ValueError(mode)
    save(OUT/(mode+'.json'),dict(queries=sha(BENCH/'queries.json'),scores=results))
    print(mode,list(results))
if __name__=='__main__':run(sys.argv[1])
