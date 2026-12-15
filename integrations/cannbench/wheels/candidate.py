"""Build the evaluator distribution from an immutable, qualified compiler release."""
import argparse
import base64
import csv
from email.parser import BytesParser
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re
import runpy
import sys
import urllib.request
import zipfile

EXTRAS = {'asc/experimental/te', 'asc/experimental/te/runtime',
          'asc/experimental/asctile/runtime/ooo_scheduler'}
ARCHES = ('aarch64', 'x86_64')
LOCK = Path(__file__).with_name('requirements.lock').read_text().splitlines()


@lru_cache(maxsize=1)
def wheel_checks():
    """Use the AscTile checkout's pins and payload policy only when packaging."""
    ci = Path(os.environ['ASCTILE_ROOT']).resolve() / 'ci'
    sys.path.insert(0, str(ci))
    try:
        return runpy.run_path(str(ci / 'check-wheel.py'))
    finally:
        sys.path.pop(0)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def source(version, arch, manifest):
    require(re.fullmatch(r'\d+\.\d+\.\d+\.dev\d{14}', version), 'unexpected version')
    require(manifest['status'] == 'complete' and manifest['version'] == version
            and manifest['source_repository'] == 'compiler-team-ru/pyasc'
            and re.fullmatch('[a-f0-9]{40}', manifest['source_sha']), 'incomplete release')
    checks = wheel_checks()
    target = checks['get_target']('cp313-' + arch)
    entry = manifest['wheels'][target['id']]
    name = f"pyasc_dev-{version}-{checks['wheel_tag'](target)}.whl"
    require(entry['filename'] == name and entry['llvm'] == target
            and entry['sha256'] == manifest['targets'][target['id']], 'target mismatch')
    return target, entry


def record(files, path):
    buf = io.StringIO()
    writer = csv.writer(buf)
    for name, data in sorted(files.items()):
        h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
        writer.writerow([name, 'sha256=' + h, len(data)])
    writer.writerow([path, '', ''])
    return buf.getvalue().encode()


def metadata(data, version, manifest):
    msg = BytesParser().parsebytes(data)
    require(msg['Name'] == 'pyasc-dev' and msg['Version'] == version, 'distribution mismatch')
    deps = sorted(d for d in msg.get_all('Requires-Dist') if ';' not in d)
    require(deps == ['numpy<2', 'pybind11==2.10.3', 'typing_extensions'],
            'upstream dependencies changed, review before packaging')
    lines = ['Metadata-Version: 2.4', 'Name: pyasc-cannbench', 'Version: ' + version,
             'Summary: PyAsc and AscTile for the CANNBench evaluator',
             'Home-page: https://github.com/compiler-team-ru/asctile',
             'Requires-Python: ==3.13.*', 'Description-Content-Type: text/markdown',
             'License: ' + msg['License']]
    lines.extend('License-File: ' + x for x in msg.get_all('License-File'))
    lines.extend('Requires-Dist: ' + dep for dep in LOCK)
    lines += ['', '# PyAsc for CANNBench', '',
              'Use a dedicated evaluator environment. This distribution provides both '
              '`asc` and `asc.experimental.asctile`. Install only one provider of `asc`.',
              'CANN and a C++ compiler are required for JIT execution.', '',
              f"Compiler commit `{manifest['source_sha']}`, pyasc-dev release `{version}`.",
              'The compiler payload is unchanged. The evaluator package targets NumPy 2.', '']
    return '\n'.join(lines).encode()


def build(version, arch, raw, manifest, output):
    target, entry = source(version, arch, manifest)
    require(sha(raw) == entry['sha256'], 'source wheel checksum mismatch')
    checks = wheel_checks()
    old = f'pyasc_dev-{version}.dist-info'
    new = f'pyasc_cannbench-{version}.dist-info'
    files = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        require(len(archive.namelist()) == len(set(archive.namelist())), 'duplicate member')
        for member in archive.infolist():
            if member.is_dir():
                continue
            name = member.filename
            path = Path(name)
            require(name == path.as_posix() and not path.is_absolute() and '..' not in path.parts
                    and (checks['allowed'](name, old, target)
                         or (path.suffix == '.py' and path.parent.as_posix() in EXTRAS)
                         or name in {'asc/experimental/te/README.md', 'asc/experimental/te/py.typed'}),
                    'unexpected member: ' + name)
            files[name] = archive.read(member)
    require({target['native'], 'asc/__init__.py', 'asc/experimental/asctile/__init__.py',
             *(old + '/' + n for n in checks['dist_files'](target))} <= files.keys(), 'missing member')
    require(('Tag: ' + checks['wheel_tag'](target)) in files[old + '/WHEEL'].decode().splitlines(), 'bad tag')
    original = files.pop(old + '/RECORD')
    expected = record(files, old + '/RECORD')
    require(sorted(csv.reader(io.StringIO(original.decode()))) ==
            sorted(csv.reader(io.StringIO(expected.decode()))), 'invalid input RECORD')
    files = {name.replace(old + '/', new + '/', 1): data for name, data in files.items()}
    files[new + '/METADATA'] = metadata(files[new + '/METADATA'], version, manifest)
    files[new + '/RECORD'] = record(files, new + '/RECORD')
    output.mkdir(parents=True, exist_ok=True)
    wheel = output / entry['filename'].replace('pyasc_dev-', 'pyasc_cannbench-')
    with zipfile.ZipFile(wheel, 'x') as out:
        for name, data in sorted(files.items()):
            # Fixed timestamps prevent clocks from changing the approved artifact.
            out.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    return dict(name=wheel.name, sha256=sha(wheel.read_bytes()), version=version,
                source_sha=manifest['source_sha'], source_wheel=entry['sha256'],
                native_sha256=sha(files[target['native']]), arch=arch, requirements=LOCK)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('version')
    parser.add_argument('arch', choices=ARCHES)
    parser.add_argument('--inputs', type=Path, help='local release manifest and original wheel')
    parser.add_argument('--output', type=Path, default=Path('candidate'))
    args = parser.parse_args()
    version = args.version
    require(re.fullmatch(r'\d+\.\d+\.\d+\.dev\d{14}', version), 'unexpected version')
    if args.inputs:
        data = (args.inputs / 'manifest.json').read_bytes()
    else:
        data = fetch('https://github.com/compiler-team-ru/asctile/releases/download/'
                     f'wheel-{version}/wheel-manifest.json')
    manifest = json.loads(data)
    _, entry = source(version, args.arch, manifest)
    if args.inputs:
        raw = (args.inputs / entry['filename']).read_bytes()
    else:
        release = json.loads(fetch(f'https://pypi.org/pypi/pyasc-dev/{version}/json'))
        item, = [x for x in release['urls'] if x['filename'] == entry['filename']]
        require(not item['yanked'] and item['digests']['sha256'] == entry['sha256'], 'PyPI mismatch')
        raw = fetch(item['url'])
    report = build(version, args.arch, raw, manifest, args.output)
    report['manifest_sha256'] = sha(data)
    (args.output / 'candidate.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
