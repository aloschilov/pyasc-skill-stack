#!/usr/bin/env python3
"""Verify a local official case or prepare, submit and collect a hardware smoke.

No generation campaign, remote shell, automatic resubmission or in-repo evidence.
The runtime bundle is supplied separately; never download it implicitly.
"""
import argparse
import base64
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import zipfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / 'workers'), str(HERE / 'ci')]
from hardware_gate import evaluate
from submission import save, reconcile, TERMINAL


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def external(path):
    path = Path(path).expanduser().resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError('Keep results/state outside checkout')
    return path


def client(credentials):
    if credentials:
        from evalqueue import load_credentials
        load_credentials(credentials)
    from evalqueue import EvalQueue
    return EvalQueue()


def task_snapshot(queue, operator='SwiGlu', function='swi_glu'):
    before = next(b for b in queue._client.list_benchmarks()['benchmarks']
                  if b['slug'] == queue.benchmark_slug)
    version = before['submission_version']
    if not re.fullmatch(r'\d+\.\d+\.\d+', version) or version not in before['accepted_submission_versions']:
        raise ValueError('Unsupported submission version')
    spec = next(o for o in before['multi_operators'] if o['operator'] == operator)
    task = queue._client.get_benchmark_task(queue.benchmark_slug, operator)
    if (task['benchmark_slug'] != queue.benchmark_slug or task['operator'] != operator
            or task['function_name'] != function or spec['function_name'] != function):
        raise ValueError('Unexpected task identity')
    ids = [spec['rel_path'] + '_' + str(c['case_id']) for c in task['cases_yaml']]
    if len(ids) != spec['case_count'] or len(ids) != len(set(ids)) or not ids:
        raise ValueError('Invalid official case inventory')
    after = next(b for b in queue._client.list_benchmarks()['benchmarks']
                 if b['slug'] == queue.benchmark_slug)
    if before != after:
        raise ValueError('Catalog changed during capture')
    return {'benchmark_slug': queue.benchmark_slug, 'benchmark_version': version,
            'required_operators': 1, 'required_cases': len(ids),
            'operators': [dict(spec, case_ids=ids)]}, task


def make_bundle(runtime, expected_hash, sources, version, destination, function='swi_glu'):
    """Keep only runtime, licenses and the selected kernel; rebuild wheel RECORD."""
    if not re.fullmatch(r'[a-z][a-z0-9_]*', function):
        raise ValueError('Invalid operator function')
    if sha(runtime) != expected_hash:
        raise ValueError('Runtime bundle hash mismatch')
    if not runtime.name.endswith('-cp312-cp312-linux_x86_64.whl'):
        raise ValueError('This smoke supports CPython 3.12 / Linux x86_64 runtime wheels')
    contents = {}
    metadata = f'cann_bench-{version}.dist-info/'
    with zipfile.ZipFile(runtime) as archive:
        for n in archive.namelist():
            if n.endswith('/'):
                continue
            if '..' in Path(n).parts or n.startswith('/'):
                raise ValueError('Unsafe wheel member')
            if n.startswith(('asc/', 'asctile/', 'pybind11/', 'numpy/', 'numpy.libs/')) or n == 'typing_extensions.py':
                contents[n] = archive.read(n)
            elif '.dist-info/licenses/' in n:
                contents[metadata + 'licenses/' + n.split('.dist-info/licenses/', 1)[1]] = archive.read(n)
    modern = 'asc/experimental/asctile/__init__.py' in contents
    legacy = 'asctile/__init__.py' in contents
    if (not all(n in contents for n in ('asc/__init__.py', 'pybind11/__init__.py'))
            or not (modern or legacy)
            or not any(n.startswith('asc/_C/libpyasc') and n.endswith('.so') for n in contents)
            or not any('PYASC-LICENSE' in n or '/licenses/pyasc_dev/' in n for n in contents)):
        raise ValueError('Expected self-contained PyASC runtime, pybind11 and licenses')
    if modern and not legacy:
        # Source-built bundles have full dependency payload and verified RECORDs.
        import runtime_bundle
        files = runtime_bundle.read_wheel(runtime, expected_hash)
        manifests = [n for n in files if n.endswith('.dist-info/runtime-manifest.json')]
        if len(manifests) != 1:
            raise ValueError('Missing source-runtime manifest')
        declared = json.loads(files[manifests[0]])['payload_sha256']
        actual = {n: hashlib.sha256(b).hexdigest() for n, b in files.items() if runtime_bundle.payload_name(n)}
        if (declared != actual or 'numpy/__init__.py' not in actual
                or 'typing_extensions.py' not in actual or runtime_bundle.NATIVE not in actual):
            raise ValueError('Source-runtime manifest/payload mismatch')
    for name in (function+'.py', '_pyasc_runtime.py'):
        data = (sources / name).read_bytes()
        compile(data, name, 'exec')
        contents['cann_bench/' + name] = data
    contents['cann_bench/__init__.py'] = f'from .{function} import {function}\n__all__ = ["{function}"]\n'.encode()
    contents[metadata + 'METADATA'] = (f'Metadata-Version: 2.1\nName: cann_bench\nVersion: {version}\n'
                                      'Requires-Python: >=3.12,<3.13\n\n').encode()
    contents[metadata + 'WHEEL'] = b'Wheel-Version: 1.0\nGenerator: pyasc-cannbench-smoke\nRoot-Is-Purelib: false\nTag: cp312-cp312-linux_x86_64\n'
    record = io.StringIO(); writer = csv.writer(record, lineterminator='\n')
    for name, data in sorted(contents.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
        writer.writerow((name, 'sha256=' + digest, len(data)))
    writer.writerow((metadata + 'RECORD', '', ''))
    contents[metadata + 'RECORD'] = record.getvalue().encode()
    wheel_name = f'cann_bench-{version}-cp312-cp312-linux_x86_64.whl'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as wheel:
        for name, data in sorted(contents.items()):
            wheel.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data, compress_type=zipfile.ZIP_DEFLATED)
    wheel_bytes = buf.getvalue()
    digest = hashlib.sha256(wheel_bytes).hexdigest()
    setup_source = f'''from pathlib import Path
import hashlib
import shutil
from setuptools import Command, setup

WHEEL = "{wheel_name}"
SHA256 = "{digest}"

class VerifiedWheel(Command):
    description = "stage the exact prebuilt, self-contained PyASC wheel"
    user_options = [("dist-dir=", "d", "output directory")]
    def initialize_options(self):
        self.dist_dir = "dist"
    def finalize_options(self):
        pass
    def run(self):
        source = Path(__file__).parent / "vendor" / WHEEL
        if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
            raise RuntimeError("Vendored wheel hash mismatch")
        destination = Path(self.dist_dir)
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination / WHEEL)

setup(name="cann_bench", version="{version}", packages=["cann_bench"],
      cmdclass={{"bdist_wheel": VerifiedWheel}})
'''
    build = '#!/usr/bin/env bash\nset -euo pipefail\ncd "$(dirname "$0")"\npython3 setup.py bdist_wheel\n'
    entries = [('build.sh', build.encode()), ('setup.py', setup_source.encode()),
               ('vendor/' + wheel_name, wheel_bytes)]
    entries += [(name, data) for name, data in contents.items() if name.startswith('cann_bench/')]
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for name, data in entries:
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.external_attr = (0o100755 if name == 'build.sh' else 0o100644) << 16
            bundle.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    return digest


def prepare(args, queue):
    args.run_dir.mkdir(parents=True, exist_ok=False)
    operator, function = getattr(args, 'operator', 'SwiGlu'), getattr(args, 'function', 'swi_glu')
    catalog, task = task_snapshot(queue, operator, function)
    schemes = queue._client._get_json('/api/workspace/aggregation-schemes/options')['schemes']
    if not any(item['code'] == args.aggregation_token for item in schemes):
        raise ValueError('Select an aggregation scheme owned by or shared with this account')
    save(args.run_dir / 'catalog.json', catalog)
    save(args.run_dir / 'task.json', task)
    sources = args.run_dir / 'candidate'; sources.mkdir()
    for name in (function+'.py', '_pyasc_runtime.py'):
        (sources / name).write_bytes((args.kernel_dir / name).read_bytes())
    wheel_hash = make_bundle(args.runtime_bundle, args.runtime_sha256, sources,
                             catalog['benchmark_version'], args.run_dir / 'submission.zip', function)
    manifest = {'prepared_at': now(), 'scope': 'one-operator hardware smoke; generation provenance recorded separately',
                'target_hardware': queue.target_hardware, 'catalog': catalog,
                'aggregation_token': args.aggregation_token,
                'runtime_bundle_sha256': args.runtime_sha256, 'wheel_sha256': wheel_hash,
                'files': {name: sha(args.run_dir / name) for name in
                          ('submission.zip', 'catalog.json', 'task.json', 'candidate/'+function+'.py', 'candidate/_pyasc_runtime.py')},
                'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in
                                 (Path(__file__), HERE/'workers/evalqueue.py', HERE/'ci/hardware_gate.py')},
                'command': sys.argv}
    save(args.run_dir / 'manifest.json', manifest)
    return manifest


def verify(run):
    run = run.resolve()
    manifest = json.loads((run / 'manifest.json').read_text())
    for name, digest in manifest['files'].items():
        path = (run / name).resolve()
        if not path.is_relative_to(run) or sha(path) != digest:
            raise ValueError('Prepared input changed: ' + name)
    return manifest


def group_snapshot(queue, selections):
    """Capture each selected operator under one accepted benchmark version."""
    snapshots = [task_snapshot(queue, op, fn) for op, fn in selections]
    slug, version = queue.benchmark_slug, snapshots[0][0]['benchmark_version']
    if any((c['benchmark_slug'], c['benchmark_version']) != (slug, version) for c, _ in snapshots):
        raise ValueError('Benchmark changed during capture')
    operators = [c['operators'][0] for c, _ in snapshots]
    catalog = {'benchmark_slug': slug, 'benchmark_version': version, 'operators': operators,
               'required_operators': len(operators), 'required_cases': sum(op['case_count'] for op in operators)}
    tasks = {spec['operators'][0]['function_name']: task for spec, task in snapshots}
    return catalog, tasks


def check_submission_slot(client, ledger, *, allow_confirmed_jobs=False, incomplete_record=None):
    """Return other submitted jobs that still need their own collection."""
    outstanding = set()
    active = set()
    for path in sorted(ledger.glob('*.json')):
        if path == incomplete_record:
            continue
        state = json.loads(path.read_text())
        if state.get('phase') in ('finished', 'rejected'):
            continue
        job_id = state.get('job_id')
        from version_assessment import record_matches
        ordinary_record = (path.stem == state.get('archive_sha256')
                           and state.get('job_tag') == 'pyasc-smoke-' + path.stem[:24])
        if (not allow_confirmed_jobs or state.get('phase') != 'submitted'
                or not job_id or not state.get('submission_id')
                or not (ordinary_record or record_matches(path, state))):
            raise ValueError('Reconcile existing intent before another submission: ' + str(path))
        # Account list summaries can omit the submission ID. Verify the full job.
        job = client.get_job(job_id)['job']
        if (job.get('id') != job_id or job.get('submission_id') != state['submission_id']
                or job.get('job_tag') != state['job_tag']):
            raise ValueError('Active job identity differs from submission intent: ' + str(path))
        if job.get('status') not in TERMINAL:
            if job.get('status') not in ('queued', 'running'):
                raise ValueError('Unknown active job status: ' + str(job_id))
            active.add(job_id)
        outstanding.add(job_id)
    for job in client.list_jobs(limit=100)['jobs']:
        if job.get('status') not in TERMINAL:
            if job.get('id') not in outstanding:
                raise ValueError('An account job is active or unknown; collect it first')
            active.add(job['id'])
    if len(active) >= 3:
        raise ValueError('CANNBench already has three active jobs')
    return sorted(outstanding)


def verify_partial_upload(run, record, state):
    """Bind the runner's independent byte-count evidence to this exact failed attempt."""
    error = json.loads((run/'upload-error.json').read_bytes())
    if (error.get('type') != 'RemoteError'
            or not re.match(r'CANNBench upload failed \(HTTP (?:000|100), curl rc=28\b', error.get('detail', ''))):
        raise ValueError('Expected a completed, timed-out transfer')
    size = (run/'submission.zip').stat().st_size
    native = re.match(r'CANNBench upload failed \(HTTP (?:000|100), curl rc=28, (\d+) multipart bytes in ', error['detail'])
    if native:
        if (error.get('intent_created_at') != state['created_at'] or error.get('archive_sha256') != state['archive_sha256']
                or int(native[1]) >= size):
            raise ValueError('Transfer counters do not prove an incomplete ZIP')
        return {'multipart_bytes': int(native[1]), 'zip_bytes': size, 'error': error}
    # Older uploaders did not record curl's multipart byte count.
    proof = json.loads((run/'partial-upload.json').read_bytes())
    if (proof['intent_sha256'] != sha(record)
            or proof['error_sha256'] != sha(run/'upload-error.json')
            or proof['trace_sha256'] != sha(run/'transfer-trace.jsonl')):
        raise ValueError('Partial-upload evidence differs from the original attempt')
    trace = [json.loads(line) for line in (run/'transfer-trace.jsonl').read_text().splitlines()]
    first, last = trace[0], trace[-1]
    # Linux accounts all of a reaped child's reads to its waiting parent.
    # Reads of other files can only increase this upper bound on ZIP bytes.
    timestamp = datetime.fromisoformat
    if (first['event'] != 'before' or last['event'] != 'parent_after_wait'
            or not timestamp(state['created_at']) <= timestamp(first['at']) < timestamp(last['at']) <= timestamp(error['at'])
            or size != first['expected_zip_bytes'] or size != last['expected_zip_bytes']
            or not 0 <= first['zip_offset'] <= first['child_rchar']
            <= last['parent_rchar'] - first['parent_rchar'] < size
            or last['upper_bound_child_read_bytes'] != last['parent_rchar'] - first['parent_rchar']):
        raise ValueError('Transfer trace does not establish an incomplete ZIP')
    return dict(proof, error=error, zip_bytes=size, maximum_read_bytes=last['upper_bound_child_read_bytes'])


def submit_once(queue, run, ledger, *, retry_maintenance=False, selections=None, public=False,
                allow_confirmed_jobs=False, retry_partial=False, version_assessment=False):
    manifest = verify(run)
    digest = manifest['files']['submission.zip']
    record = ledger / (digest + '.json')
    tag = 'pyasc-smoke-' + digest[:24]
    assessment = None
    if bool(manifest.get('version_assessment')) != version_assessment:
        raise ValueError('Version assessment requires its explicit submission action')
    if version_assessment:
        if retry_partial or retry_maintenance or not public:
            raise ValueError('Version assessment is not an upload retry')
        from version_assessment import validate
        record, tag, assessment = validate(run, ledger)
        if record.exists():
            state = json.loads(record.read_text())
            if (state.get('manifest_sha256') != sha(run/'manifest.json')
                    or state.get('archive_sha256') != digest or state.get('job_tag') != tag
                    or state.get('version_assessment') != assessment):
                raise ValueError('Assessment already has an intent; collect its original run')
            save(run/'state.json', state)
            return state  # Includes rejection/UNKNOWN; never a second POST.
        validate(run, ledger, queue)
    previous = []
    incomplete_record = None
    if retry_partial and not record.exists():
        raise ValueError('No original submission intent for this ZIP')
    if record.exists():
        state = json.loads(record.read_text())
        if retry_partial and state.get('phase') == 'ambiguous':
            if (state.get('manifest_sha256') != sha(run/'manifest.json') or state.get('archive_sha256') != digest
                    or state.get('job_tag') != 'pyasc-smoke-' + digest[:24] or state.get('job_id')
                    or state.get('submission_id') or state.get('run_dir') != str(run)):
                raise ValueError('Partial upload does not match this package and destination')
            jobs = queue._client.list_jobs(limit=100, benchmark_slug=state['benchmark_slug'])['jobs']
            if any(j.get('job_tag') == state['job_tag'] for j in jobs):
                return state  # The collector reconciles the known tag without another POST.
            proof = verify_partial_upload(run, record, state)
            previous = state.get('previous_intents', []) + [dict(state, partial_upload=proof)]
            incomplete_record = record
        elif retry_partial and state.get('phase') not in ('submitted', 'finished'):
            raise ValueError('Expected an interrupted upload or an existing job for collection')
        elif state.get('phase') == 'rejected':
            if state['manifest_sha256'] == sha(run/'manifest.json'):
                detail = json.loads((run/'upload-error.json').read_text()) if retry_maintenance else {}
                retry_allowed = (detail.get('type')=='SubmissionRejected' and 'HTTP 403' in detail.get('detail','')
                                 and 'submission is paused during maintenance' in detail['detail']
                                 and queue._client._get_json('/api/public/service-status')['maintenance']['enabled'] is False)
                if not retry_allowed:
                    raise ValueError('Rejected request: prepare corrected inputs before submitting again')
            previous = state.get('previous_intents', []) + [state]
        else:
            if state['manifest_sha256'] != sha(run/'manifest.json'):
                raise ValueError('Archive already has an intent; collect from ' + state['run_dir'])
            save(run/'state.json', state)
            return state  # Never repeat a POST, including unknown delivery.
    if queue.target_hardware != manifest['target_hardware'] or queue.benchmark_slug != manifest['catalog']['benchmark_slug']:
        raise ValueError('Submission destination changed')
    other_jobs = check_submission_slot(queue._client, ledger, allow_confirmed_jobs=allow_confirmed_jobs,
                                       incomplete_record=incomplete_record)
    queue._check_credit(len(selections) if selections else 1)
    operators = manifest['catalog'].get('operators', [])
    if selections is None:
        if len(operators) != 1 or public:
            raise ValueError('Private smoke must select exactly one operator')
        selected = operators[0]
        current, task = task_snapshot(queue, selected['operator'], selected['function_name'])
    else:
        if [(op['operator'], op['function_name']) for op in operators] != list(selections):
            raise ValueError('Prepared operators differ from requested selection')
        if manifest.get('visibility') != ('public' if public else 'private'):
            raise ValueError('Prepared submission visibility changed')
        current, task = group_snapshot(queue, selections)
    if current != manifest['catalog'] or task != json.loads((run/'task.json').read_text()):
        raise ValueError('Task/version changed since prepare; prepare a new run')
    state = {'phase': 'upload-intent', 'created_at': now(), 'run_dir': str(run),
             'manifest_sha256': sha(run/'manifest.json'), 'archive_sha256': digest,
             'benchmark_slug': queue.benchmark_slug, 'job_tag': tag,
             'job_id': None, 'previous_intents': previous}
    if assessment is not None:
        state['version_assessment'] = assessment
        state['parent'] = manifest['version_assessment']
    receipts = external(run) / 'upload-responses'
    receipts.mkdir(mode=0o700, exist_ok=True)
    state['http_response_receipt'] = str(receipts / (uuid4().hex + '.json'))
    if other_jobs:
        state['other_submitted_jobs'] = other_jobs
    save(record, state); save(run/'state.json', state)
    # Intent is durable before POST. Exceptions leave it unresolved; collect uses GET only.
    try:
        posted = queue._submit_streaming(str(run/'submission.zip'), [op['function_name'] for op in operators], state['job_tag'],
                                         aggregation_token=manifest['aggregation_token'],
                                         benchmark_version=current['benchmark_version'], public=public,
                                         receipt_path=Path(state['http_response_receipt']))
    except Exception as exc:
        from evalqueue import SubmissionRejected, redact_response
        state['phase'] = 'rejected' if isinstance(exc, SubmissionRejected) else 'ambiguous'
        save(record, state); save(run/'state.json', state)
        # Retain diagnostics privately, redacting the credential even if an SDK echoes it.
        detail = redact_response(str(exc), queue._client.token, manifest['aggregation_token'])
        save(run/'upload-error.json', {'at': now(), 'type': type(exc).__name__, 'detail': detail,
                                      'intent_created_at': state['created_at'], 'archive_sha256': digest})
        raise
    state['job_id'] = posted.get('job_id') or (posted.get('job') or {}).get('id')
    state['submission_id'] = posted.get('submission_id') or (posted.get('submission') or {}).get('id')
    if not state['job_id']:
        raise ValueError('Unknown submission delivery; collect, do not resubmit')
    state['phase'] = 'submitted'
    state['submitted_at'] = now()
    save(record, state); save(run/'state.json', state)
    return state


def get_job_after_acceptance(client, run, state, job_id):
    """Allow brief first-read visibility lag for a durably accepted job only."""
    first_read = (state.get('phase') == 'submitted' and state.get('job_id') == job_id
                  and state.get('submission_id') and not state.get('checked_at')
                  and not (run/'job.json').exists())
    # Acceptance time, not intent time: uploading the ZIP can take hours.
    for delay in (15, 30, 60, 60, None):
        try:
            return client.get_job(job_id)
        except Exception as exc:
            status = getattr(exc, 'status', getattr(exc, 'code', None))
            if status != 404 or not first_read or delay is None:
                raise
            try:
                age = (datetime.fromisoformat(now())
                       - datetime.fromisoformat(state['submitted_at'])).total_seconds()
            except (KeyError, TypeError, ValueError):
                age = -1  # Legacy, invalid or timezone-naive records are not fresh acceptance.
            if not 0 <= age <= 300 - delay:
                raise
            print(f'Accepted job {job_id} not visible yet; GET retry in {delay}s', flush=True)
            time.sleep(delay)


def collect(queue, run, ledger):
    manifest = verify(run)
    record = ledger / (manifest['files']['submission.zip'] + '.json')
    if manifest.get('version_assessment'):
        from version_assessment import validate
        record, _, _ = validate(run, ledger)
    state = json.loads(record.read_text())
    if state['manifest_sha256'] != sha(run/'manifest.json'):
        raise ValueError('Manifest differs from submission intent')
    job_id = state.get('job_id') or reconcile(queue._client, state)
    # A previous full read bound this job to its submission and archive tag.
    # CANNBench provides a lightweight status endpoint for unchanged queue polls.
    if (state.get('phase') == 'submitted' and state.get('checked_at') and state.get('submission_id')
            and state.get('status') in ('queued', 'running') and (run/'job.json').is_file()
            and re.fullmatch(r'job_[0-9a-f]+', job_id)):
        status = queue._client._get_json(f'/api/jobs/{job_id}', {'detail': 'status'})['job']
        if status.get('id') != job_id:
            raise ValueError('Polled hardware job identity differs from submission intent')
        if status.get('status') == state['status']:
            state['checked_at'] = now()
            save(record, state); save(run/'state.json', state)
            return 2, state
    payload = get_job_after_acceptance(queue._client, run, state, job_id)
    job = payload.get('job', payload)
    if job.get('id') != job_id or job.get('job_tag') != state['job_tag']:
        raise ValueError('Hardware job identity differs from submission intent')
    if state.get('submission_id') and job.get('submission_id') != state['submission_id']:
        raise ValueError('Hardware submission identity mismatch')
    if manifest.get('version_assessment'):
        from version_assessment import validate_job
        validate_job(job)
    state.update(job_id=job_id, submission_id=job.get('submission_id'), status=job.get('status'), checked_at=now())
    state['phase'] = 'finished' if state['status'] in TERMINAL else 'submitted'
    save(record, state); save(run/'state.json', state)
    # Newer summaries link the detailed results from this same verified job.
    if state['phase']=='finished' and job.get('has_results') and job.get('results') is None:
        if not re.fullmatch(r'job_[0-9a-f]+',job_id):
            raise ValueError('Invalid service results job ID')
        detail = queue._client._get_json(f'/api/jobs/{job_id}/results')
        job['results'] = detail['results']
    # Keep service response private and outside Git; emit only the gate summary.
    save(run/'job.json', payload)
    if state['phase'] != 'finished':
        return 2, state
    report = evaluate(manifest['catalog'], [payload], manifest['target_hardware'])
    report.update(scope=manifest['scope'], archive_sha256=state['archive_sha256'],
                  job_id=job_id, submission_id=state['submission_id'],
                  queued_at=job.get('queued_at'), claimed_at=job.get('claimed_at'),
                  started_at=job.get('started_at'), finished_at=job.get('finished_at'))
    save(run/'report.json', report)
    return (0 if report['gate_passed'] else 1), report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('verify-case', 'prepare', 'submit', 'collect'))
    ap.add_argument('--run-dir', type=external, required=True)
    ap.add_argument('--state-dir', type=external, default=Path.home()/'.local/state/pyasc-cannbench-smoke')
    ap.add_argument('--credentials-file', type=Path)
    ap.add_argument('--runtime-bundle', type=Path)
    ap.add_argument('--runtime-sha256')
    ap.add_argument('--aggregation-token', default=os.environ.get('CANNBENCH_AGGREGATION_TOKEN'))
    ap.add_argument('--kernel-dir', type=Path, default=HERE/'smoke-kernel')
    ap.add_argument('--case', metavar='OP/ID', help='Official simulator pilot case, e.g. exp/1')
    ap.add_argument('--candidate', type=Path, help='Generated Python module for verify-case')
    ap.add_argument('--benchmark', type=Path, help='CANNBench Git checkout for verify-case')
    ap.add_argument('--phase-timeout-seconds', type=int, help='Wall-clock limit per verify-case simulator phase')
    args = ap.parse_args()
    if args.phase_timeout_seconds is not None and args.action != 'verify-case':
        ap.error('--phase-timeout-seconds applies only to verify-case')
    if args.action == 'verify-case':
        if not (args.case and args.candidate and args.benchmark):
            ap.error('verify-case requires --case, --candidate and --benchmark')
        from official_case import verify
        try:
            return verify(args.case, args.candidate, args.benchmark, args.run_dir, args.phase_timeout_seconds)
        except (OSError, ValueError) as exc:
            print(f'CaModel check stopped: {exc}', file=sys.stderr)
            return 1
    if args.action == 'prepare' and (not args.runtime_bundle or not args.runtime_sha256 or not args.aggregation_token):
        ap.error('prepare requires --runtime-bundle, --runtime-sha256 and --aggregation-token')
    queue = client(args.credentials_file)
    if args.action == 'prepare':
        result = prepare(args, queue); code = 0
    else:
        args.state_dir.mkdir(parents=True, exist_ok=True)
        with (args.state_dir/'lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == 'submit':
                result = submit_once(queue, args.run_dir, args.state_dir); code = 0
            else:
                code, result = collect(queue, args.run_dir, args.state_dir)
    print(json.dumps(result, indent=2)); return code


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        # SDK errors can include response bodies; do not print credentials/URLs.
        detail = str(exc) if isinstance(exc, (ValueError, FileNotFoundError)) else type(exc).__name__
        print('CANNBench smoke stopped: ' + detail + '. Inspect retained state; never blindly repeat submit.', file=sys.stderr)
        sys.exit(1)
