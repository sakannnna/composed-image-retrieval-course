"""Continue the authorized CIRCO run after the currently active download."""
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    start = time.monotonic()
    paths = [ROOT/'data/circo'/n for n in ('unlabeled2017.zip','image_info_unlabeled2017.zip')]
    while not all(p.exists() for p in paths):
        if time.monotonic()-start > 10800:
            raise TimeoutError('Download did not complete within 3 hours; no GPU run started')
        time.sleep(10)
    for script in ('prepare_circo.py','run_circo.py','build_circo_gallery.py','report_circo.py'):
        print('START',script,flush=True)
        subprocess.run([sys.executable,str(ROOT/'scripts'/script)],check=True)
    print('ALL CIRCO STAGES COMPLETE',flush=True)


if __name__ == '__main__':
    if os.name == 'nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:main()
    finally:
        if os.name == 'nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
