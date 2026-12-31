"""KDA-style tail panel with a runtime length and compile-time width."""
import torch
from asc.experimental import asctile as a

@a.jit
def panel(x: a.GlobalAddress, y: a.GlobalAddress, n: int,
          tile: a.ConstExpr[int], rebind: a.ConstExpr[int]):
    src = a.global_tensor(x, [n])
    dst = a.global_tensor(y, [n])
    for i in a.range(2, unroll_factor=1):
        col = i * tile
        if rebind:
            rw = n - col
            if rw > tile:
                rw = tile
        else:
            rw = min(n - col, tile)
        v = a.copy_in(src, [col], [tile], real_shape=[rw], pad_value=0)
        a.copy_out(v + 1.0, dst, [col], real_shape=[rw])

def exercise(bad):
    x = torch.arange(97, dtype=torch.float32)
    y = torch.zeros_like(x)
    return y, x + 1, lambda: panel[1](x, y, len(x), 64, int(bad))
