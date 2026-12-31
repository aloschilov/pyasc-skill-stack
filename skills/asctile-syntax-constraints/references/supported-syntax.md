# Supported selected-runtime JIT syntax

AscTile supports ordinary assignments, annotated assignments,
`if`/`elif`/`else`, ternary expressions, compile-time Python `range`,
device `asctile.range`, arithmetic/comparison/bitwise/boolean operators,
module-level JIT helper calls, tuple/list construction and indexing when types
are resolvable, slicing, assertions, and top-level returns from device helpers.

The pinned compiler rejects runtime `while` in a JIT body. For two panels
starting at zero use `for i in asctile.range(2, unroll_factor=1):`. For a
runtime length divisible by 64, iterate over the panel count with
`for i in a.range(n // 64, unroll_factor=1):` and compute the offset as
`i * 64` when AscTile is imported as `a`. For an early exit, derive an
equivalent bound and guard the work. Ordinary Python host loops are unaffected.

```python
@asctile.jit
def helper(x):
    y = x * 2.0
    return y

@asctile.jit
def kernel(x_ptr: asc.GlobalAddress, n: asc.ConstExpr[int]):
    x_gm = asctile.global_tensor(x_ptr, [n])
    for i in asctile.range(asctile.block_idx(), n, asctile.block_num()):
        x = asctile.copy_in(x_gm, [i])
        y = helper(x)
```

`asctile.block_idx` and `asctile.block_num` are functions and must be
called. Bare names materialize as function objects and the loop fails to
lower with `TypeError: Unsupported value type for materialization:
function`. This exact signature was measured on the pinned runtime in
multiple CANNBench candidates; always write `asctile.block_idx()` /
`asctile.block_num()`.

Chains of three or more boolean operators are rejected: `if a >= 0 and a < D
and b >= 0` fails with `UnsupportedSyntaxError: ... Chained boolean
operators are not supported, group pairs with parentheses`. Group pairwise:
`if (a >= 0 and a < D) and (b >= 0 and b < H):`. The same rule applies
inside ternary conditions (measured on pinned-runtime candidates for
conv_3d_backprop_filter and dilation_2d).

A name may not be re-bound to a value of a *different type* within a JIT
function. This bites hardest when clamping a partial-tile tail, where the
obvious `if` form rebinds a traced value to a plain Python `int`:

<!-- skill-code: counter-example -->
```python
# Rejected: UnsupportedSyntaxError: 'valid' was re-assigned to an object
# with different type: initial type is PlainValue, new type is int
valid = size - tile_offset      # PlainValue (traced)
if valid > tile_size:
    valid = tile_size           # int (compile-time constant)
```

```python
# Correct: one binding, one type
valid = min(size - tile_offset, tile_size)
```

`min()` and `max()` lower correctly over a traced value and a `ConstExpr`
bound, so they are the idiomatic way to clamp. Measured on the pinned
pyasc-sim-dev image: the `if` form fails codegen before any launch, the
`min()` form compiles and executes.

Check optional loop and JIT keywords against the exact selected source.
