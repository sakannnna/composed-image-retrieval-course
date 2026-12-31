"""Sequential GPU queue. Re-run with same arguments to resume; no service required."""
from pathlib import Path
import os, sys, time, json, subprocess, datetime, ctypes
ROOT=Path(__file__).resolve().parent
LOG=ROOT/'logs';LOG.mkdir(exist_ok=True)
CACHE=ROOT/'cache'
PY=ROOT.parent/'cir_pilot/.venv/Scripts/python.exe'
VL=ROOT.parent/'cir_pilot/.vlm-venv/Scripts/python.exe'
EXT={'shirt','skirts','macir','whatsup','cirrval','mitval','zapval'}
os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',HF_HUB_OFFLINE='1',USE_FLAX='0')

def event(**obj):
    obj['time']=datetime.datetime.now().isoformat(timespec='seconds')
    with (LOG/'queue.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(obj)+'\n')
    print(obj,flush=True)
def step(name,key,args,done,vl=False):
    if done.exists():
        event(name=name,step=key,state='cached');return
    for attempt in range(1,4):
        event(name=name,step=key,state='start',attempt=attempt)
        before=time.perf_counter()
        with (LOG/f'{name}_{key}.log').open('a',encoding='utf8') as log:
            run=subprocess.run([str(VL if vl else PY),'-B','-X','utf8','-u',*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        event(name=name,step=key,state='end',code=run.returncode,wall_s=round(time.perf_counter()-before,2))
        if run.returncode==0 and done.exists():return
        if attempt<3:time.sleep(10*attempt)
    raise RuntimeError(name+' '+key+' failed, see logs')
def process(name,pilot):
    d=CACHE/name
    if name=='auto':
        step('pants4','encode',['encode.py','pants4'],CACHE/'pants4/tasks.json')
        step(name,'clean',['filter_auto.py'],d/'tasks.json')
    else:
        step(name,'encode',['encode.py',name]+(['--external'] if name in EXT else []),d/'tasks.json')
    if pilot:
        step(name,'pilot',['attributes.py',name,'--pilot'],d/'pilot.json',True);return
    step(name,'qwen',['attributes.py',name],d/'features.pt',True)
    if name not in EXT or '--score' in sys.argv:
        step(name,'assemble',['attributes.py',name,'--assemble'],CACHE/(name+'.pt'))
def main():
    names=[s for s in sys.argv[1:] if not s.startswith('--')] or ['auto','dress','top1','top2','top3','skirts','shirt']
    failed=[]
    for name in names:
        try:process(name,'--pilot' in sys.argv)
        except Exception as e:
            event(name=name,state='failed',error=str(e));failed.append(name)
    event(state='finished',failed=failed)
    if failed:sys.exit(1)
if __name__=='__main__':
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:main()
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
