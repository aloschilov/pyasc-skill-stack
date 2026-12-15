"""Verify retained candidate bytes, manual simulator evidence and PyPI publication."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError

from candidate import ARCHES, LOCK, fetch, require, sha, source

REPO = 'compiler-team-ru/asctile'


def check_run(run, run_id):
    require(str(run['id']) == run_id and run['conclusion'] == 'success'
            and run['head_branch'] == 'main' and run['head_repository']['full_name'] == REPO
            and run['path'] == '.github/workflows/cannbench-wheels.yml'
            and run['event'] in {'workflow_run', 'workflow_dispatch'}, 'untrusted build run')


def collect(directory, evidence, run, manifest):
    check_run(run, evidence['run_id'])
    version = evidence['version']
    require(evidence['passed'] == ['pyasc:exp_1', 'asctile:exp_1']
            and evidence['model_arch'] in ARCHES and evidence['numpy'] == '2.5.1'
            and re.fullmatch('[a-f0-9]{64}', evidence['logs_sha256']), 'missing model evidence')
    wheels = {}
    for arch in ARCHES:
        folder = directory / ('cannbench-' + arch)
        report = json.loads((folder / 'candidate.json').read_text())
        target, entry = source(version, arch, manifest)
        name = entry['filename'].replace('pyasc_dev-', 'pyasc_cannbench-')
        require(report['version'] == version and report['source_sha'] == manifest['source_sha']
                and report['source_wheel'] == entry['sha256'] and report['arch'] == arch
                and report['requirements'] == LOCK and report['name'] == name
                and report['run_id'] == str(run['id']) and report['commit'] == run['head_sha']
                and report['attempt'] == str(run['run_attempt'])
                and report['imports'] == 2, 'mixed or incomplete candidate')
        require(sha((folder / name).read_bytes()) == report['sha256'] == evidence['wheels'][arch],
                'wheel differs from approved bytes')
        wheels[arch] = report
    require(len({x['manifest_sha256'] for x in wheels.values()}) == 1, 'mixed manifests')
    return {'version': version, 'wheels': wheels, 'model': evidence}


def reconcile(report, items, complete):
    expected = {w['name']: w['sha256'] for w in report['wheels'].values()}
    require(set(items) <= set(expected), 'unexpected published files')
    for name, info in items.items():
        require(not info['yanked'] and info['digests']['sha256'] == expected[name],
                'conflicting PyPI artifact: ' + name)
    if complete:
        require(set(items) == set(expected), 'incomplete publication')
        for name, info in items.items():
            require(sha(fetch(info['url'])) == expected[name], 'PyPI byte mismatch')


def pypi(version):
    try:
        data = fetch(f'https://pypi.org/pypi/pyasc-cannbench/{version}/json?verify={time.time_ns()}')
    except HTTPError as exc:
        if exc.code == 404:
            return {}
        raise
    return {f['filename']: f for f in json.loads(data)['urls']}


def prepare():
    evidence = json.loads(os.environ['MODEL_EVIDENCE'])
    run_id = evidence['run_id']
    require(run_id.isdigit() and run_id == os.environ['BUILD_RUN'], 'wrong run')
    run = json.loads(subprocess.check_output(['gh', 'api', f'repos/{REPO}/actions/runs/{run_id}']))
    version = evidence['version']
    require(re.fullmatch(r'\d+\.\d+\.\d+\.dev\d{14}', version), 'bad version')
    raw = fetch(f'https://github.com/{REPO}/releases/download/wheel-{version}/wheel-manifest.json')
    report = collect(Path('retained'), evidence, run, json.loads(raw))
    require(all(w['manifest_sha256'] == sha(raw) for w in report['wheels'].values()), 'manifest drift')
    existing = pypi(version)
    reconcile(report, existing, False)
    Path('dist').mkdir()
    for arch, w in report['wheels'].items():
        if w['name'] not in existing:
            shutil.copyfile(Path('retained') / ('cannbench-' + arch) / w['name'], Path('dist') / w['name'])
    Path('cannbench-manifest.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
        print('upload=' + ('yes' if any(Path('dist').iterdir()) else 'no'), file=f)


def finish():
    path = Path('cannbench-manifest.json')
    report = json.loads(path.read_text())
    version = report['version']
    for attempt in range(12):
        items = pypi(version)
        reconcile(report, items, False)
        if len(items) == len(ARCHES):
            break
        time.sleep(10)
    reconcile(report, items, True)
    tag = 'cannbench-wheel-' + version
    try:
        existing = fetch(f'https://github.com/{REPO}/releases/download/{tag}/{path.name}')
    except HTTPError as exc:
        if exc.code != 404:
            raise
        subprocess.run(['gh', 'release', 'create', tag, str(path), '--repo', REPO,
                        '--target', os.environ['GITHUB_SHA'], '--prerelease',
                        '--title', 'PyAsc for CANNBench ' + version,
                        '--notes', 'Verified CPython 3.13 wheels. See manifest for simulator scope.'],
                       check=True)
    else:
        require(json.loads(existing) == report, 'release manifest conflict')


if __name__ == '__main__':
    {'prepare': prepare, 'finish': finish}[sys.argv[1]]()
