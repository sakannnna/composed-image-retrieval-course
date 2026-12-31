"""Measure a full cached replay and check that rankings and metrics are stable."""
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/circo'


def rank_hash(method):
    rows = json.loads((OUT/f'{method}_rankings.json').read_text(encoding='utf-8'))
    return hashlib.sha256(json.dumps([r['top100'] for r in rows]).encode()).hexdigest()


def main():
    before = json.loads((OUT/'metrics.json').read_text())
    run_before = json.loads((OUT/'run.json').read_text())
    assert run_before['gallery_encoding']['completed'] == 123403
    hashes = {k:rank_hash(k) for k in before}
    if not (OUT/'first_run.json').exists():
        shutil.copyfile(OUT/'run.json',OUT/'first_run.json')
    command = [str(ROOT/'.venv/Scripts/python.exe'),str(ROOT/'scripts/run_circo.py')]
    start = time.perf_counter()
    with (ROOT/'logs/circo_cached_rerun.log').open('w',encoding='utf-8') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    elapsed = time.perf_counter()-start
    after = json.loads((OUT/'metrics.json').read_text())
    run_after = json.loads((OUT/'run.json').read_text())
    assert before == after, 'Cached replay changed metrics'
    assert hashes == {k:rank_hash(k) for k in after}, 'Cached replay changed top-100 rankings'
    assert run_before['gallery_encoding'] == run_after['gallery_encoding'], 'Gallery unexpectedly re-encoded'
    result = {'wall_seconds':elapsed,'scope':'five methods, all 220 queries, full 123403 gallery; includes model loading and official scoring',
              'metrics_exactly_equal':True,'top100_rankings_exactly_equal':True,'gallery_reencoded':False,
              'command':command,'ranking_hashes':hashes}
    (OUT/'cached_rerun_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':main()
