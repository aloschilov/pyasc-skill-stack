"""TopK-style reference to a module-level helper inside JIT."""
import torch
from asc.experimental import asctile as a

def plain(v):
    return v + 1.0

@a.jit
def device(v):
    return v + 1.0

@a.jit
def init_plain(x: a.GlobalAddress, y: a.GlobalAddress):
    v = a.copy_in(a.global_tensor(x, [64]), [0], [64])
    a.copy_out(plain(v), a.global_tensor(y, [64]), [0])

@a.jit
def init_device(x: a.GlobalAddress, y: a.GlobalAddress):
    v = a.copy_in(a.global_tensor(x, [64]), [0], [64])
    a.copy_out(device(v), a.global_tensor(y, [64]), [0])

def exercise(bad):
    x = torch.arange(64, dtype=torch.float32)
    y = torch.zeros_like(x)
    fn = init_plain if bad else init_device
    return y, x + 1, lambda: fn[1](x, y)
