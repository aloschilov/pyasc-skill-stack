import torch
from asc.experimental import asctile as a

@a.jit
def twice(v):
    return v * 2.0

@a.jit
def kernel(x: a.GlobalAddress, y: a.GlobalAddress):
    src = a.global_tensor(x, [64])
    dst = a.global_tensor(y, [64])
    v = a.copy_in(src, [0], [64])
    a.copy_out(twice(v), dst, [0])

def invoke(x, y):
    kernel[1](x, y)
