"""Run inside each clean native CPython 3.13 environment."""
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

import asc
from asc._C.libpyasc import asctile as native
from asc.experimental import asctile
import numpy as np


def main():
    report = json.loads(Path(sys.argv[1]).read_text())
    assert platform.machine() == report['arch'] and sys.version_info[:2] == (3, 13)
    assert sys.prefix != sys.base_prefix
    assert metadata.version('pyasc-cannbench') == report['version']
    assert np.__version__ == '2.5.1'
    for m in (asc, asctile, np):
        assert Path(m.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert not {'pyasc', 'pyasc-dev'} & {d.name for d in metadata.distributions()}
    assert callable(asc.jit) and callable(asctile.jit) and callable(native.ir.load_dialects)
    so, = (Path(asc.__file__).parent / '_C').glob('libpyasc*.so')
    assert hashlib.sha256(so.read_bytes()).hexdigest() == report['native_sha256']
    np.testing.assert_array_equal(np.arange(4) + 1, [1, 2, 3, 4])
    print(f"PASS {report['name']} {report['sha256']}")


if __name__ == '__main__':
    main()
