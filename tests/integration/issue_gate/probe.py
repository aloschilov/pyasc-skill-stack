"""One process, one specialization. Only the harness owns the oracle."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import torch
from asc.experimental import asctile as a
from asc.lib import runtime as rt
from asc.runtime.launcher import Launcher

root = Path(__file__).resolve().parent
case, variant, stage = sys.argv[1:]
profile = a.Platform.Ascend950PR_9599
a.set_platform(a.Backend.Model, profile)
if not rt.is_model() or rt.get_soc_version() != profile:
    raise RuntimeError('CaModel profile mismatch')
dry = stage != 'camodel'
if dry != (os.environ.get('PYASC_DRY_RUN') == '1'):
    raise RuntimeError('unexpected dry run state')

memory = []
check = Launcher.check_memory_overflow


def record(sizes):
    memory.append(dict(sizes))
    check(sizes)


Launcher.check_memory_overflow = staticmethod(record)
generated = variant in ('before-0', 'before-1', 'after')
path = Path('/generated') / f'{case}-{variant}.py' if generated else root / variant / (case + '.py')
module = runpy.run_path(str(path))
receipt = dict(case=case, variant=variant, stage=stage, profile=profile.value, memory=memory,
               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
if variant == 'controls':
    y, expected, launch = module['exercise'](stage == 'negative')
else:
    # Nonzero data on both sides of the panel boundary. No reference from the MR example.
    size = dict(clamp=97, helper=64, dtype=64, loop=128)[case]
    x = torch.arange(size, dtype=torch.float32) * 0.5 + 7
    y = torch.full_like(x, -99)
    expected = dict(clamp=x + 3, helper=x * 2, dtype=x + 5, loop=x.clone())[case]
    original = x.clone()

    def launch():
        module['invoke'](x, y)

    if case == 'dtype' and stage != 'negative':
        invalid = x.int()
        untouched = torch.full_like(invalid, -1)
        try:
            module['invoke'](invalid, untouched)
        except TypeError as error:
            if 'int32' not in str(error) or memory or not torch.all(untouched == -1):
                raise
            receipt['unsupported'] = str(error)
        else:
            raise AssertionError('unsupported dtype accepted')

before = y.clone()
if torch.equal(before, expected):
    raise AssertionError('a no-op would pass')
if stage == 'negative':
    if generated:
        from generation_check import ERRORS
        kind, message = ERRORS[case]
    else:
        kind, message = json.loads((root / 'cases.json').read_text())[case]
    try:
        launch()
    except Exception as error:
        if type(error).__name__ != kind or message not in str(error) or memory:
            raise
        receipt.update(rejected=kind, diagnostic=str(error))
    else:
        raise AssertionError('negative control unexpectedly compiled')
else:
    launch()
    if not memory or not all(item.get('UB', 0) > 0 for item in memory):
        raise AssertionError('missing compiler UB metadata')
if dry:
    if not torch.equal(before, y):
        raise AssertionError('dry run changed output')
    receipt['unchanged'] = True
else:
    rt.synchronize()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    receipt.update(exact=True, ticks=int(rt.current_tick()))
if variant != 'controls' and not torch.equal(x, original):
    raise AssertionError('input modified')
receipt.update(elements=y.numel(), dtype=str(y.dtype))
print('PROBE ' + json.dumps(receipt), flush=True)
