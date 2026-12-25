import torch
from asc.experimental import asctile as a

@a.jit
def kernel(x: a.GlobalAddress, y: a.GlobalAddress, length: int, offset: int):
    src = a.global_tensor(x, [length])
    dst = a.global_tensor(y, [length])
    v = a.copy_in(src, [offset], [64])
    w = v + 5.0
    a.copy_out(w, dst, [offset])

def invoke(x, y):
    if x.dtype != torch.float32:
        raise TypeError(f"Unsupported dtype: {x.dtype}")
    kernel[1](x, y, 64, 0)
