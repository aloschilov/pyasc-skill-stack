"""Run one installed example per fresh process in the CANN VM."""
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import runpy
import sys
import numpy as np
import torch
from asc.runtime import config


root = Path(sys.argv[2])
sys.path.insert(0, str(root / "src"))
from kernel_eval.data.package_manager import PackageManager
from kernel_eval.eval.op_runner import OpRunner


class ModelDevice:
    """CaModel uses host buffers and performs its own copies at launch."""

    def get_device(self):
        return "cpu"

    def to_device_batch(self, inputs):
        return inputs

    def synchronize(self):
        pass


interface, = PackageManager().scan_interfaces()
assert interface.name == "exp"

config.set_platform("Model", "Ascend950PR_9599", check=True)
assert version("numpy") == "2.5.1"
x = torch.from_numpy(np.random.default_rng(42).uniform(-1, 1, (1024, 1024)).astype(np.float16))
args = dict(x=x, base=-1., scale=1., shift=0.)
golden = runpy.run_path(str(root / "tasks/level1/exp/golden.py"))["exp"](**args)
run = OpRunner(ModelDevice()).run_ai_op(interface.callable, args, "exp_1", [x], enable_perf=False)
assert run.success, run.traceback
result = run.outputs
assert result.shape == x.shape and result.dtype == x.dtype
torch.testing.assert_close(result, golden, rtol=1e-3, atol=1e-3)
print(json.dumps(dict(interface=sys.argv[1], case="exp_1", python=sys.version.split()[0],
    wheel=version("pyasc-cannbench"), numpy=np.__version__, torch=torch.__version__,
    max_abs_error=(golden-result).abs().max().item(),
    sha256=hashlib.sha256(result.numpy().tobytes()).hexdigest(), status="pass")))
