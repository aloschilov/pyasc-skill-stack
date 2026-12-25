import torch
from asc.experimental import asctile as a

@a.jit
def kernel(x: a.GlobalAddress, y: a.GlobalAddress, n: int):
    for i in a.range(n, unroll_factor=1):
        offset = i * 64
        src = a.global_tensor(x, [128])
        dst = a.global_tensor(y, [128])
        v = a.copy_in(src, [offset], [64])
        a.copy_out(v, dst, [offset])

def invoke(x, y):
    kernel[1](x, y, 2)
