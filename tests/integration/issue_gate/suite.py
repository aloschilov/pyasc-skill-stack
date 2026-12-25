"""Run in the pinned container. Keep imports, caches and launches isolated."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

probe = Path(__file__).with_name('probe.py')
variants = {'controls': ['negative', 'compile', 'camodel'], 'candidates': ['compile', 'camodel']}
if sys.argv[1:] == ['history']:
    variants = {'before-0': ['negative'], 'before-1': ['negative']}
elif sys.argv[1:] == ['current']:
    variants = {'after': ['compile', 'camodel']}
elif sys.argv[1:]:
    raise SystemExit('unknown suite')
for case in ('clamp', 'helper', 'dtype', 'loop'):
    for variant, stages in variants.items():
        for stage in stages:
            print('START', case, variant, stage, flush=True)
            with tempfile.TemporaryDirectory() as work:
                env = dict(os.environ, HOME=work, PYASC_CACHE_DIR=work + '/cache',
                           PYASC_DUMP_PATH=work + '/dumps', OMP_NUM_THREADS='1')
                env.pop('PYASC_DRY_RUN', None)
                if stage != 'camodel':
                    env['PYASC_DRY_RUN'] = '1'
                subprocess.run([sys.executable, '-B', str(probe), case, variant, stage],
                               cwd=work, env=env, timeout=150, check=True)
