import torch
from asc.experimental import asctile as a

@a.jit
def kernel(x: a.GlobalAddress, y: a.GlobalAddress, n: int, tile: a.ConstExpr[int]):
    src = a.global_tensor(x, [n])
    dst = a.global_tensor(y, [n])
    for i in a.range(2, unroll_factor=1):
        offset = i * tile
        width = min(n - offset, tile)
        v = a.copy_in(src, [offset], [tile], real_shape=[width], pad_value=0)
        v = v + 3.0
        a.copy_out(v, dst, [offset], real_shape=[width])

def invoke(x, y):
    kernel[1](x, y, x.numel(), 64)
