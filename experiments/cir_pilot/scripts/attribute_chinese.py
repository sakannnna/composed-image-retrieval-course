"""Post-hoc robustness check. Use raw Chinese instructions, not the English fields."""
from open_attribute import TEST,OUT,read,save,Probe,ASK,DIRECT
from attribute_live import parse
from attribute_eval import pred
from PIL import Image
import itertools
REQUESTS="""鞋面颜色别动，把鞋带换个颜色。|鞋带还是原来的颜色，鞋面换个色。
我想换一下有没有黄油，莓果种类照旧。|黄油有无保持原样，换一种莓果。
把小旗的位置变一变，邮箱门开关状态别动。|换一下邮箱门的开关状态，旁边的小旗位置照旧。
换个天气，塔身条纹的颜色保持原样。|天气别变，给灯塔的条纹换种颜色。
盘子换个颜色，寿司还是这么多。|寿司的数量改一改，盘子的颜色别动。
把柠檬挪到壶的另一侧，壶的种类不变。|换一种壶，柠檬相对于壶的左右位置别变。
毛巾换个色，洗衣机的门保持原来的开关状态。|改变洗衣机门的开关状态，毛巾还是那个颜色。
图形不变，换个颜色。|保持图形的颜色，换个形状。
白棋的种类照旧，改变黑卒的有无。|换一种白棋，黑卒有没有都照旧。
帐篷入口的开合保持原状，换个昼夜时段。|还是同一个昼夜时段，把帐篷门的开合改一下。
车头朝向别动，桥换种材料。|桥的材料照旧，车头换个朝向。
肥皂形状不变，把毛巾换一种折卷方式。|毛巾的折卷方式不动，肥皂换个形状。""".splitlines()

def run():
    model=Probe()
    source=read(OUT/'test.json')['groups']
    result=[]
    for (scene,s),pair in zip(read(TEST/'manifest.json')['scenes'].items(),REQUESTS,strict=True):
        photos={n:Image.open(TEST/'images'/n).convert('RGB') for n in sorted(s['state_files'])}
        for k,request in enumerate(pair.split('|')):
            fields=[];scores={};error=None
            try:
                fields=parse(model,request)
            except (ValueError,TypeError) as e:
                error=str(e)
            if fields:
                v=[{n:model.run([x],ASK.format(field))[0] for n,x in photos.items()} for field in fields]
                for a,b in itertools.permutations(photos,2):
                    scores[a,b]=float(v[0][a]@v[0][b]-v[1][a]@v[1][b])
            jobs=[((a,b),[photos[a],photos[b]],DIRECT.format(request)) for a,b in itertools.permutations(photos,2)]
            direct=dict(model.batch(jobs))
            rows=[]
            for g in source:
                if g['scene']!=scene:continue
                for row in g['rows'][k::2]:
                    a=row['ref'];bs=row['options']
                    rows.append(dict(ref=a,options=bs,gold=row['gold'],direct=[direct[a,b] for b in bs],
                                     single=[scores.get((a,b),0.) for b in bs]))
            assert len(rows)==4
            result.append(dict(scene=scene,request=request,fields=fields,error=error,rows=rows))
            print(scene,fields,flush=True)
    summary={m:{str(n):sum(pred(r[m][:n])==r['gold'] for z in result for r in z['rows']) for n in [2,3]} for m in ['single','direct']}
    save(OUT/'chinese.json',dict(summary=summary,requests=result))
    print(summary)
if __name__=='__main__':run()
