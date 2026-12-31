"""Generate reviewable examples only on a developer's local Ollama instance."""
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SYNTAX = 'skills/asctile-syntax-constraints/'
ENTRY = 'skills/asctile-cannbench-kernel/SKILL.md'
MODEL = 'qwen3-coder:30b'
TASKS = {
    'clamp': """97 elements. Use a kernel with n: int, tile: a.ConstExpr[int].
Process two panels using a.range(2, unroll_factor=1), runtime width, real_shape
and pad_value=0 for copy_in. Launch with positional arguments kernel[1](x, y, x.numel(), 64).
Both panels are nonempty. No if, no break and no dtype checks in this task.
You MUST add 3.0 to v and pass real_shape=[width] to copy_out as well.
Fill the two blanks in this kernel body exactly. Include imports and invoke:
    src = a.global_tensor(x, [n])
    dst = a.global_tensor(y, [n])
    for i in a.range(2, unroll_factor=1):
        offset = i * tile
        width = ___
        v = a.copy_in(src, [offset], [tile], real_shape=[width], pad_value=0)
        a.copy_out(___, dst, [offset], real_shape=[width])""",
    'helper': """64 elements. Define a module-level @a.jit helper taking a tile
and doubling it (multiply by 2.0). Use this structure, filling both blanks. Include imports and invoke:
@a.jit
def twice(v):
    return ___

@a.jit
def kernel(x: a.GlobalAddress, y: a.GlobalAddress):
    src = a.global_tensor(x, [64])
    dst = a.global_tensor(y, [64])
    v = a.copy_in(src, [0], [64])
    a.copy_out(___, dst, [0])
The second blank must call twice(v).""",
    'dtype': """64 elements. In invoke check x.dtype against torch.float32,
raise TypeError mentioning the actual unsupported dtype otherwise.
Launch a kernel that adds 5.0 for supported input. Use v + 5.0, no a.add.""",
    'loop': """128 elements. Kernel takes n: int as panel count. Copy exactly
n panels of 64 elements unchanged with a.range(n, unroll_factor=1).
Launch with n=2. Use offset i * 64.""",
}


def prompt(case):
    entry = (ROOT / ENTRY).read_text().split('## Validate the generated entry point\n')[1].split('\n## ')[0]
    syntax = (ROOT / SYNTAX / 'SKILL.md').read_text().split('## Supported core constructs')[1].split('\n## ')[0]
    reference = (ROOT / SYNTAX / 'references/supported-syntax.md').read_text().split('```python')[0]
    sections = entry.strip().split('\n\n')
    guidance = dict(clamp=sections[2], helper=sections[1], dtype=sections[0],
                    loop=syntax + reference)[case]
    return f"""Return Python source only. Apply this guidance:
{guidance}
Write a new small PyAsc module. Import torch and from asc.experimental import asctile as a.
Define a module-level @a.jit kernel with x: a.GlobalAddress, y: a.GlobalAddress.
Use src = a.global_tensor(x, [length]) and dst likewise, using the actual
length or literal. v = a.copy_in(src, [offset], [64]) then
a.copy_out(v, dst, [offset]) with required arithmetic and optional real_shape.
Use literal [tile] as shape for the variable tile case. No future annotations.
The public host function def invoke(x, y): launches kernel[1](x, y, ...) into y.
No other host work, no allocation, no tests. Task: {TASKS[case]}"""


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def generate(case):
    request = dict(model=MODEL, prompt=prompt(case), stream=False,
                   options=dict(temperature=0, num_ctx=4096, num_predict=1100))
    port = int(os.environ.get('OLLAMA_PORT', '11434'))
    url = f'http://127.0.0.1:{port}/api/generate'
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with client.open(url, json.dumps(request).encode(), timeout=240) as response:
        result = json.load(response)
    if result['model'] != MODEL or result['done_reason'] != 'stop':
        raise ValueError('incomplete local generation')
    source = result['response'].strip().removeprefix('```python').removesuffix('```').strip() + '\n'
    source = '\n'.join(line.rstrip() for line in source.splitlines()) + '\n'
    compile(source, case, 'exec')
    out = HERE / 'candidates' / case
    out.with_suffix('.py').write_text(source)
    receipt = dict(model=MODEL, prompt=digest(request['prompt']), source=digest(source),
                   generated=result['created_at'])
    out.with_suffix('.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(case, receipt, flush=True)


if __name__ == '__main__':
    for name in sys.argv[1:] or TASKS:
        generate(name)
