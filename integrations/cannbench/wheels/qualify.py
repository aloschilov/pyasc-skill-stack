"""Qualify retained wheels on a CANN simulator host in a disposable virtualenv."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tomllib

from candidate import ARCHES, require, sha


def run(cmd, cwd, log):
    with log.open('xb') as f:
        subprocess.run(cmd, check=True, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=600)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('artifacts', type=Path, help='parent of cannbench-{aarch64,x86_64}')
    parser.add_argument('evaluator', type=Path, help='patched CANNBench root')
    parser.add_argument('output', type=Path, help='new evidence directory')
    args = parser.parse_args()
    require(sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 13), 'use a CPython 3.13 venv')
    out = args.output.resolve()
    out.mkdir()
    evaluator = args.evaluator.resolve()
    lock = (evaluator / 'docker/eval/uv.lock').read_bytes()
    pins = {item['name']: item['version'] for item in tomllib.loads(lock.decode())['package']}
    require(pins['numpy'] == '2.5.1' and pins['typing-extensions'] == '4.16.0'
            and pins['torch'].split('+')[0] == '2.10.0', 'incompatible evaluator lock')
    (out / 'evaluator.log').write_text('docker/eval/uv.lock sha256 ' + sha(lock) + '\n')
    host = platform.machine()
    hashes = {}
    identity = set()
    for arch in ARCHES:
        folder = args.artifacts.resolve() / ('cannbench-' + arch)
        report = json.loads((folder / 'candidate.json').read_text())
        path, = folder.glob('*.whl')
        require(report['arch'] == arch and path.name == report['name']
                and sha(path.read_bytes()) == report['sha256'], 'artifact mismatch')
        hashes[arch] = report['sha256']
        identity.add((report.get('run_id', 'local'), report['version'], report['source_sha'],
                      report.get('attempt'), report.get('commit'), report['manifest_sha256']))
        if arch == host:
            wheel = path
    require(len(identity) == 1 and host in ARCHES, 'mixed runs or unsupported host')
    (run_id, version, *_), = identity
    python = sys.executable
    pip = [python, '-I', '-m', 'pip']
    run(pip + ['install', '--force-reinstall', '--no-deps', str(wheel)], out, out / 'install.log')
    run(pip + ['check'], out, out / 'pip-check.log')
    run(pip + ['list', '--format=freeze'], out, out / 'packages.log')
    run([python, '-I', str(Path(__file__).with_name('verify.py').resolve()),
         str(wheel.parent / 'candidate.json')], out, out / 'imports.log')
    passed = []
    for api in ('pyasc', 'asctile'):
        project = out / (api + '_cann_example')
        shutil.copytree(evaluator / 'examples' / project.name, project,
                        ignore=shutil.ignore_patterns('dist', 'build', '*.egg-info', '__pycache__'))
        run(['bash', 'build.sh'], project, out / (api + '-build.log'))
        package, = (project / 'dist').glob('cann_bench-*.whl')
        run(pip + ['install', '--force-reinstall', '--no-deps', str(package)],
            out, out / (api + '-install.log'))
        os.environ['PYASC_CACHE_DIR'] = str(out / (api + '-cache'))
        os.environ['PYASC_DUMP_PATH'] = str(out / (api + '-dump'))
        os.environ['PYASC_DRY_RUN'] = '0'
        log = out / (api + '-model.log')
        run([python, '-I', str(Path(__file__).with_name('model.py').resolve()), api, str(evaluator)], out, log)
        rows = [json.loads(s) for s in log.read_text().splitlines() if s.startswith('{"interface":')]
        result, = rows
        require(result['wheel'] == version and result['status'] == 'pass'
                and result['torch'].split('+')[0] == '2.10.0'
                and result['interface'] == api and result['case'] == 'exp_1', 'invalid result')
        passed.append(api + ':exp_1')
        print(result)
    logs = {p.name: sha(p.read_bytes()) for p in sorted(out.glob('*.log'))}
    data = json.dumps(logs, indent=2).encode()
    (out / 'logs.json').write_bytes(data)
    evidence = dict(run_id=run_id, version=version, wheels=hashes, model_arch=host,
                    numpy='2.5.1', passed=passed, logs_sha256=sha(data))
    (out / 'evidence.json').write_text(json.dumps(evidence) + '\n')
    print(json.dumps(evidence))


if __name__ == '__main__':
    main()
