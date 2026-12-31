"""TopK host dispatch must handle real torch.dtype keys."""
import torch
from asc.experimental import asctile as a

@a.jit
def run(x: a.GlobalAddress, y: a.GlobalAddress):
    v = a.copy_in(a.global_tensor(x, [64]), [0], [64])
    a.copy_out(v + 1.0, a.global_tensor(y, [64]), [0])

def exercise(bad):
    x = torch.arange(64, dtype=torch.float32)
    y = torch.zeros_like(x)
    routes = {torch.float32: run}
    def invoke():
        fn = routes[x.dtype.name] if bad else routes[x.dtype]
        fn[1](x, y)
    return y, x + 1, invoke
