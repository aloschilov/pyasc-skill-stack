"""Two independent live requests: frozen historical reproduction and current skill."""
import argparse
import ast
import http.client
import json
import os
from pathlib import Path
import subprocess
import tempfile

from generate_issue_examples import ENTRY, HERE, MODEL, ROOT, SYNTAX, digest

PIN = '06c1097efce0431c2045fe7b2e5108366e43bee1b4603a7aded8f21689e90bca'
CASES = ('clamp', 'helper', 'dtype', 'loop')
ERRORS = {
    'clamp': ('UnsupportedSyntaxError', 'initial type is PlainValue, new type is int'),
    'helper': ('RuntimeError', 'Unsupported function referenced: <function twice '),
    'dtype': ('AttributeError', "'torch.dtype' object has no attribute 'name'"),
    'loop': ('UnsupportedSyntaxError', "'while' statement is not supported in JIT function"),
}


def source(reply):
    body = reply.strip().removeprefix('```python').removesuffix('```').strip()
    return '\n'.join(line.rstrip() for line in body.splitlines()) + '\n'


def regression(case, code):
    """Recognize the four patterns within these small, fixed interfaces."""
    tree = ast.parse(code)
    functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    kernel = functions['kernel']
    body = list(ast.walk(kernel))
    if case == 'helper':
        return any(isinstance(c, ast.Call) and ast.unparse(c.func) == 'twice' for c in body) and not any(
            ast.unparse(d) == 'a.jit' for d in functions['twice'].decorator_list)
    if case == 'loop':
        return any(isinstance(n, ast.While) for n in body)
    if case == 'dtype':
        return any(isinstance(n, ast.Attribute) and ast.unparse(n).endswith('.dtype.name')
                   for n in ast.walk(functions['invoke']))
    widths = {t.id for n in body if isinstance(n, ast.Assign) and isinstance(n.value, ast.BinOp)
              and isinstance(n.value.op, ast.Sub) for t in n.targets if isinstance(t, ast.Name)}
    return any(isinstance(n, ast.Assign) and ast.unparse(n.value) == 'tile'
               and any(isinstance(t, ast.Name) and t.id in widths for t in n.targets) for n in body)


def baseline(case):
    record = json.loads((HERE / 'reproductions' / (case + '.json')).read_text())
    attempts = record['attempts']
    if len(attempts) != 2 or record['base'] != '795cfdef543f0b288bd65d2fa4372abe84e9e724':
        raise ValueError(f'{case}: two independent baseline attempts required')
    identities = set()
    for item in attempts:
        if item['prompt'] != digest(record['prompt']) or not regression(case, source(item['response'])):
            raise ValueError(f'{case}: wrong prompt or failure')
        if case == 'clamp':
            if item['model'] != 'gateway/glm-5.3' or item['variant'] != 'low':
                raise ValueError('wrong OpenCode model')
            identities.add(item['session'])
        else:
            if item['digest'] != PIN or item['model'] != MODEL or item['stop'] != 'stop':
                raise ValueError('wrong Qwen model or incomplete reply')
            identities.add(item['options']['seed'])
    if len(identities) != 2:
        raise ValueError('reused generation')
    return record


def api(path, body=None):
    host = os.environ.get('ISSUE_OLLAMA_HOST', '127.0.0.1')
    if host not in ('127.0.0.1', 'host.docker.internal'):
        raise ValueError('local Ollama required')
    conn = http.client.HTTPConnection(host, int(os.environ.get('OLLAMA_PORT', '11434')), timeout=180)
    try:
        conn.request('POST' if body else 'GET', '/api/' + path,
                     json.dumps(body) if body else None, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f'Ollama {path}: HTTP {response.status}')
        return json.load(response)
    finally:
        conn.close()


def guidance(case):
    paragraphs = (ROOT / ENTRY).read_text().split('## Validate the generated entry point')[1]
    if case == 'loop':
        return (ROOT / SYNTAX / 'references/supported-syntax.md').read_text().split('```python')[0]
    return paragraphs.split('## AscTile snapshot')[0].strip().split('\n\n')[
        {'clamp': 2, 'helper': 1, 'dtype': 0}[case]]


def opencode(prompt):
    config = dict(model='gateway/glm-5.3', small_model='gateway/glm-5.3',
                  permission={'*': 'deny'}, share='disabled', autoupdate=False,
                  agent={'build': {'permission': {'*': 'deny'}}})
    # Use the CI model settings on both hosts. Keep the workstation's
    # configured connection and never copy auth into the checkout.
    profile = ROOT / 'integrations/opencode/profiles/cloud-glm-5.3-low.json'
    config['provider'] = json.loads(profile.read_text())['provider']
    gateway = config['provider']['gateway']
    gateway['models']['glm-5.3']['options']['reasoning_effort'] = 'low'
    if os.environ.get('GITHUB_ACTIONS') == 'true':
        if not os.environ.get('OPENCODE_BASE_URL') or not os.environ.get('OPENCODE_API_KEY'):
            raise RuntimeError('OpenCode gateway unavailable')
    else:
        gateway.pop('options')
    env = dict(os.environ, OPENCODE_CONFIG_CONTENT=json.dumps(config),
               OPENCODE_DISABLE_CLAUDE_CODE='1', OPENCODE_DISABLE_AUTOUPDATE='1',
               OPENCODE_DISABLE_PROJECT_CONFIG='1', OPENCODE_DISABLE_EXTERNAL_SKILLS='1')
    with tempfile.TemporaryDirectory() as work:
        raw = subprocess.check_output(['opencode', 'run', '--pure', '--format', 'json',
                '--model', 'gateway/glm-5.3', '--variant', 'low', '--dir', work, prompt],
                cwd=work, env=env, text=True, timeout=240)
    events = [json.loads(s) for s in raw.splitlines() if s.startswith('{')]
    if (not events or events[-1]['type'] != 'step_finish'
            or any(e['type'] in ('tool_use', 'error') for e in events)):
        raise ValueError('incomplete OpenCode session or unexpected tool call')
    return dict(model='gateway/glm-5.3', variant='low', session=digest(events[0]['sessionID']),
                response='\n'.join(e['part']['text'] for e in events if e['type'] == 'text'),
                done_reason=events[-1]['part'].get('reason'))


def attempts(case, record, out):
    matched = []
    for seed in (19, 23, 41, 73, 101, 137):
        prompt = record['prompt']
        if case == 'clamp':
            reply = opencode(prompt)
            if any(item['session'] == reply['session'] for item in matched):
                raise ValueError('reused OpenCode session')
        else:
            options = dict(record['attempts'][0]['options'], seed=seed)
            reply = api('generate', dict(model=MODEL, stream=False, prompt=prompt, options=options))
            if reply['model'] != MODEL:
                raise RuntimeError('wrong model')
            reply = dict(model=MODEL, digest=PIN, options=options, response=reply['response'],
                         done_reason=reply['done_reason'], generated=reply['created_at'])
        reply['prompt'] = digest(prompt)
        (out / f'{case}-trial-{seed}.json').write_text(json.dumps(reply, indent=2))
        if reply['done_reason'] != 'stop':
            continue
        try:
            if regression(case, source(reply['response'])):
                matched.append(reply)
        except (SyntaxError, KeyError):
            continue
        if len(matched) == 2:
            return matched
    raise RuntimeError(f'{case}: only {len(matched)} matching generations in six attempts')


def current_prompt(case):
    # Only the task and starter program are shared. Never pass a trial,
    # expected diagnostic or historical skill paragraph to this invocation.
    task = json.loads((HERE / 'reproductions' / (case + '.json')).read_text())['prompt']
    task = task.split('CANN 9.2, PyAsc.')[1]
    return f"""CANN 9.2, PyAsc.{task}
Apply the following skill guidance to this task:
{guidance(case)}
Keep the signatures, input shapes, arithmetic and launch. Output raw Python starting with import torch. No prose or tests."""


def current(case, out):
    prompt = current_prompt(case)
    options = dict(seed=19, temperature=0, num_ctx=8192, num_predict=1100)
    request = dict(model=MODEL, prompt=prompt, stream=False, options=options)
    (out / f'{case}-request.json').write_text(json.dumps(request, indent=2))
    reply = api('generate', request)
    data = dict(model=reply['model'], digest=PIN, response=reply['response'],
                stop=reply['done_reason'], generated=reply['created_at'])
    (out / f'{case}.json').write_text(json.dumps(data, indent=2))
    if data['model'] != MODEL or data['stop'] != 'stop':
        raise RuntimeError(f'{case}: incomplete generation')
    code = source(data['response'])
    (out / f'{case}-after.py').write_text(code)
    print(case, digest(code), flush=True)


def generate(out, mode):
    out.mkdir()
    if mode == 'history':
        version = subprocess.check_output(['opencode', '--version'], text=True, timeout=30).strip()
        if version != '1.19.0':
            raise ValueError('expected OpenCode 1.19.0')
        (out / 'opencode-version.txt').write_text(version + '\n')
    elif mode != 'current':
        raise ValueError('unknown generation mode')
    if not any(m['name'] == MODEL and m['digest'] == PIN for m in api('tags')['models']):
        raise RuntimeError('missing pinned local Qwen model')
    for case in CASES:
        if mode == 'current':
            current(case, out)
            continue
        record = baseline(case)
        (out / f'{case}-prompt.txt').write_text(record['prompt'])
        samples = attempts(case, record, out)
        for i, item in enumerate(samples):
            (out / f'{case}-before-{i}.py').write_text(source(item['response']))
        print(case, 'two historical candidates', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['history', 'current'])
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    generate(args.out, args.mode)
