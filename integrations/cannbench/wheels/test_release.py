"""Offline publication boundary tests with synthetic retained artifacts."""
from pathlib import Path
import tempfile
import unittest
import json

from candidate import ARCHES, LOCK, metadata, sha, source, wheel_checks
from release import collect, reconcile

VERSION = '1.1.1.dev20261214205151'


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = dict(id=45, run_attempt=1, head_branch='main', event='workflow_run',
                        head_sha='b' * 40, conclusion='success',
                        path='.github/workflows/cannbench-wheels.yml',
                        head_repository=dict(full_name='compiler-team-ru/asctile'))
        self.manifest = dict(wheels={}, targets={}, version=VERSION, status='complete',
                             source_repository='compiler-team-ru/pyasc', source_sha='a' * 40)
        self.evidence = dict(run_id='45', passed=['pyasc:exp_1', 'asctile:exp_1'],
                             model_arch='aarch64', numpy='2.5.1', version=VERSION,
                             logs_sha256='0' * 64, wheels={})
        checks = wheel_checks()
        for arch in ARCHES:
            target = checks['get_target']('cp313-' + arch)
            original = f"pyasc_dev-{VERSION}-{checks['wheel_tag'](target)}.whl"
            digest = sha(arch.encode())
            self.manifest['wheels'][target['id']] = dict(filename=original, sha256=digest, llvm=target)
            self.manifest['targets'][target['id']] = digest
            folder = self.root / ('cannbench-' + arch)
            folder.mkdir()
            name = original.replace('pyasc_dev-', 'pyasc_cannbench-')
            (folder / name).write_bytes(arch.encode())
            self.evidence['wheels'][arch] = digest
            report = dict(arch=arch, name=name, version=VERSION, requirements=LOCK, imports=2,
                          run_id='45', attempt='1', commit='b' * 40, source_sha='a' * 40,
                          source_wheel=digest, sha256=digest, manifest_sha256='d' * 64)
            (folder / 'candidate.json').write_text(json.dumps(report))

    def gather(self):
        return collect(self.root, self.evidence, self.run, self.manifest)

    def test_pair(self):
        self.assertEqual(set(self.gather()['wheels']), set(ARCHES))

    def test_mutated_wheel(self):
        next(self.root.rglob('*.whl')).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.gather()

    def test_run_mismatch(self):
        for key, wrong in [('run_attempt', 2), ('head_branch', 'feature'), ('conclusion', 'failure'),
                           ('head_sha', 'x'), ('id', 48), ('path', 'other'), ('event', 'pull_request')]:
            with self.subTest(key), self.assertRaises(ValueError):
                collect(self.root, self.evidence, {**self.run, key: wrong}, self.manifest)

    def test_missing_model_check(self):
        self.evidence['passed'].pop()
        with self.assertRaisesRegex(ValueError, 'model'):
            self.gather()

    def test_bad_upstream(self):
        self.manifest['targets']['cp313-x86_64'] = 'mismatch'
        with self.assertRaisesRegex(ValueError, 'target'):
            source(VERSION, 'x86_64', self.manifest)

    def test_conflicting_release(self):
        report = self.gather()
        name = report['wheels']['aarch64']['name']
        reconcile(report, {}, False)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            reconcile(report, {}, True)
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            reconcile(report, {name: dict(yanked=False, digests=dict(sha256='x'))}, False)

    def test_metadata(self):
        data = (f'Name: pyasc-dev\nVersion: {VERSION}\nLicense: example\nLicense-File: LICENSE\n'
                'Requires-Dist: numpy<2\nRequires-Dist: typing_extensions\n'
                'Requires-Dist: pybind11==2.10.3\n\nbody').encode()
        out = metadata(data, VERSION, self.manifest)
        self.assertIn(b'Name: pyasc-cannbench', out)
        self.assertIn(b'Requires-Dist: numpy==2.5.1', out)
        self.assertNotIn(b'numpy<2', out)
        with self.assertRaisesRegex(ValueError, 'dependencies'):
            metadata(data.replace(b'numpy<2', b'numpy>=2'), VERSION, self.manifest)
