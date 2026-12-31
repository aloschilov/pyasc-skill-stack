"""Offline preflight and independent checks of Docker receipts."""
import ast
import json
from pathlib import Path
import subprocess
import sys

from generate_issue_examples import HERE, MODEL, ROOT, digest, prompt

SIZES = dict(clamp=97, helper=64, dtype=64, loop=128)
IMAGE = json.loads((ROOT / 'reference/images/ENV.json').read_text())['dev_image']['ref']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_source(case, source, receipt, previous=None):
    require(receipt['model'] == MODEL and receipt['source'] == digest(source)
            and receipt['prompt'] == digest(prompt(case)) and receipt['generated'],
            f'{case}: stale generation, rerun generate_issue_examples.py')
    tree = ast.parse(source)
    if previous:
        old_source, old_receipt = previous
        if receipt['prompt'] != old_receipt['prompt']:
            require(ast.dump(tree) != ast.dump(ast.parse(old_source)),
                    f'{case}: guidance changed but example was reused')
    functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    require('invoke' in functions and 'exercise' not in functions, f'{case}: expected public invoke')
    kernels = {name: fn for name, fn in functions.items()
               if any(ast.unparse(d) == 'a.jit' for d in fn.decorator_list)}
    require(kernels, f'{case}: missing JIT kernel')
    calls = [node for fn in kernels.values() for node in ast.walk(fn) if isinstance(node, ast.Call)]
    names = [ast.unparse(c.func) for c in calls]
    require('a.copy_in' in names and 'a.copy_out' in names, f'{case}: missing transfers')
    if case == 'clamp':
        require('min' in names and all(any(k.arg == 'real_shape' for k in c.keywords)
                for c in calls if ast.unparse(c.func) in ('a.copy_in', 'a.copy_out')),
                'clamp: exercise the partial panel on both transfers')
    if case == 'helper':
        require(any(ast.unparse(c.func) in kernels and ast.unparse(c.func) != name
                    for name, fn in kernels.items() for c in ast.walk(fn) if isinstance(c, ast.Call)),
                'helper: missing device helper call')
    if case == 'loop':
        require('a.range' in names, 'loop: missing bounded loop')


def preflight(base):
    require(set(json.loads((HERE / 'cases.json').read_text())) == set(SIZES), 'bad inventory')
    for case in SIZES:
        path = HERE / 'candidates' / case
        previous = None
        if base:
            def at_base(ext):
                rel = path.with_suffix(ext).relative_to(ROOT)
                return subprocess.check_output(['git', 'show', f'{base}:{rel}'], cwd=ROOT, text=True)
            # The first PR introduces this directory. Subsequent bases must be complete.
            if subprocess.check_output(['git', 'ls-tree', base, str(path.parent.relative_to(ROOT))],
                                       cwd=ROOT):
                previous = at_base('.py'), json.loads(at_base('.json'))
        receipt = json.loads(path.with_suffix('.json').read_text())
        verify_source(case, path.with_suffix('.py').read_text(), receipt, previous)
        print(case, receipt['source'], receipt['prompt'])


def verify_outputs(mode, out):
    """Match the submitted modules to independent provider responses."""
    from generation_check import PIN, baseline, current_prompt, regression, source
    for case in SIZES:
        if mode == 'current':
            request = json.loads((out / f'{case}-request.json').read_text())
            data = json.loads((out / f'{case}.json').read_text())
            code = (out / f'{case}-after.py').read_text()
            require(request['prompt'] == current_prompt(case) and request['model'] == MODEL
                    and data['model'] == MODEL and data['digest'] == PIN and data['generated']
                    and data['stop'] == 'stop' and code == source(data['response']),
                    f'{case}: unbound current generation')
            require(not regression(case, code), f'{case}: current skill repeats the defect')
            continue
        require(mode == 'history', 'invalid mode')
        record = baseline(case)
        require((out / f'{case}-prompt.txt').read_text() == record['prompt'], 'wrong baseline')
        matches = []
        ids = set()
        for seed in (19, 23, 41, 73, 101, 137):
            data = json.loads((out / f'{case}-trial-{seed}.json').read_text())
            require(data['prompt'] == digest(record['prompt']), 'wrong trial prompt')
            if case == 'clamp':
                require(data['model'] == 'gateway/glm-5.3' and data['variant'] == 'low'
                        and data['session'] and (out / 'opencode-version.txt').read_text().strip() == '1.19.0',
                        'wrong GLM session')
                identity = data['session']
            else:
                require(data['model'] == MODEL and data['digest'] == PIN and data['generated']
                        and data['options'] == dict(record['attempts'][0]['options'], seed=seed),
                        'wrong Qwen trial')
                identity = seed
            if data['done_reason'] != 'stop':
                continue
            code = source(data['response'])
            try:
                matched = regression(case, code)
            except (SyntaxError, KeyError):
                continue
            if matched:
                ids.add(identity)
                matches.append(code)
            if len(matches) == 2:
                break
        require(len(ids) == 2 and matches == [(out / f'{case}-before-{i}.py').read_text()
                                             for i in range(2)], f'{case}: unbound history')


def verify_log(lines, generated=None, mode=None):
    expected = json.loads((HERE / 'cases.json').read_text())
    rows = [json.loads(s[6:]) for s in lines if s.startswith('PROBE ')]
    stages = [(c, v, s) for c in SIZES for v in ('controls', 'candidates')
              for s in ('negative', 'compile', 'camodel') if v == 'controls' or s != 'negative']
    if generated is not None:
        from generation_check import ERRORS
        expected = ERRORS
        verify_outputs(mode, generated)
        pairs = {'history': [('before-0', 'negative'), ('before-1', 'negative')],
                 'current': [('after', 'compile'), ('after', 'camodel')]}
        stages = [(c, v, s) for c in SIZES for v, s in pairs[mode]]
    require(len(rows) == len(stages), 'missing or duplicated receipts')
    for row, key in zip(rows, stages):
        case, variant, stage = key
        require((row['case'], row['variant'], row['stage']) == key, f'wrong stage: {key}')
        require(row['elements'] == SIZES[case] and row['dtype'] == 'torch.float32'
                and row['profile'] == 'Ascend950PR_9599', f'wrong contract: {key}')
        path = (generated / f'{case}-{variant}.py' if generated is not None
                else HERE / variant / f'{case}.py')
        require(row['sha256'] == digest(path.read_text()), f'unbound source: {key}')
        if stage == 'negative':
            kind, message = expected[case]
            require(row['rejected'] == kind and message in row['diagnostic']
                    and row['memory'] == [], f'wrong diagnostic: {case}')
        else:
            require(row['memory'] and all(m['UB'] > 0 for m in row['memory']), f'no compile: {key}')
        if stage == 'camodel':
            require(row['exact'] is True and row['ticks'] > 0, f'no simulation: {key}')
        else:
            require(row['unchanged'] is True, f'dry run wrote output: {key}')
        if case == 'dtype' and variant in ('candidates', 'after'):
            require('int32' in row['unsupported'], 'missing unsupported dtype')
    return rows


if __name__ == '__main__':
    mode, arg = sys.argv[1:]
    if mode == 'preflight':
        preflight(arg)
    elif mode == 'audit':
        print(json.dumps(verify_log(Path(arg).read_text().splitlines()), indent=2))
    elif mode in ('current', 'history'):
        out = Path(arg)
        print(json.dumps(verify_log((out / 'generation.log').read_text().splitlines(), out, mode), indent=2))
    else:
        raise SystemExit('unknown mode')
