"""Single-GPU progress runner, with optional independent CPU training workers."""
from pipeline import *
RESULTS=ROOT/'results'
def wait_for(p,timeout=14400):
    start=time.monotonic()
    if not p.exists():event(state='waiting',path=str(p.relative_to(ROOT)))
    while not p.exists():
        if time.monotonic()-start>timeout:raise TimeoutError(str(p))
        time.sleep(15)
def command(logname,args,timeout=10800):
    path=LOG/(logname+'.log');t=time.monotonic()
    event(step=logname,state='start')
    with path.open('a',encoding='utf8') as f:
        subprocess.run([str(PY),'-B','-u','-X','utf8',*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                       check=True,timeout=timeout)
    event(step=logname,state='end',wall_s=round(time.monotonic()-t,2))
def scenes():
    wait_for(CACHE/'shirt/features.pt')
    # These datasets can be encoded independently of the CIRR download.
    sources=['mit1','cirrval','whatsup','macir','mit2','mit3','mit4','mit5','mitval','zapval',
             'cirrdev','cirr1','cirr2','cirr3']
    problems=[]
    for name in sources:
        folder='mit' if name.startswith('mit') else 'zap' if name=='zapval' else 'cirr' if name.startswith('cirr') else 'scenes'
        wait_for(ROOT/folder/name/'labels.json')
        try:process(name,False)
        except Exception as err:
            problems.append(name);event(state='failed',name=name,error=str(err))
    event(state='scene_features_done',failed=problems)
    if problems:raise RuntimeError(str(problems))
def fashion():
    wait_for(CACHE/'top3.pt')
    command('expanded',['experiment.py'])
    for n in ['skirts','shirt']:
        wait_for(CACHE/n/'features.pt')
        step(n,'assemble',['attributes.py',n,'--assemble'],CACHE/(n+'.pt'))
    for log,args in [('fashion_stats',['fiq/quality.py','--complete']),('inventory',['inventory.py']),('fashion_scores',['score.py'])]:
        command(log,args)
def general():
    for n in ['cirr1','cirr2','cirr3','cirrdev']+['mit'+str(i) for i in range(1,6)]:
        wait_for(CACHE/(n+'.pt'))
    wait_for(RESULTS/'expanded_lock.json')
    command('audit_full',['audit/scenes_scan.py','--strict','--require','cirrdev','cirr1','cirr2','cirr3','cirrval','mitval','macir','whatsup','zapval'])
    command('train_general',['general.py'])
    for name in ['cirrval','mitval','macir','whatsup','zapval']:
        wait_for(CACHE/name/'features.pt')
        step(name,'assemble',['attributes.py',name,'--assemble'],CACHE/(name+'.pt'))
    command('lexical',['cirr/lexical.py','--coverage'])
    command('score_general',['general_score.py'])
if __name__=='__main__':
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for name in sys.argv[1:]:
            {'fashion':fashion,'scenes':scenes,'general':general}[name]()
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
