"""Offline gate regressions. Real compilation and numerical checks run in examples-gate."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[3]
GATE = ROOT / 'tests/integration/issue_gate'
sys.path.insert(0, str(GATE))
import verify_issue_gate as gate
import generation_check as gen
sys.path.pop(0)


class IssueGate(unittest.TestCase):
    def test_generation_requires_independent_matching_failures(self):
        for case in gen.CASES:
            record = gen.baseline(case)
            for attempt in record['attempts']:
                self.assertTrue(gen.regression(case, gen.source(attempt['response'])))
            accepted = (GATE / 'candidates' / (case + '.py')).read_text()
            self.assertFalse(gen.regression(case, accepted))
            record['attempts'][1] = record['attempts'][0]
            with patch.object(gen.json, 'loads', return_value=record):
                with self.assertRaisesRegex(ValueError, 'reused generation'):
                    gen.baseline(case)

    def test_unrelated_errors_do_not_count_against_generation_budget(self):
        record = gen.baseline('helper')
        with tempfile.TemporaryDirectory() as work:
            failure = dict(model=gen.MODEL, response='syntax error!', done_reason='stop',
                           created_at='mock')
            with patch.object(gen, 'api', return_value=failure) as call:
                with self.assertRaisesRegex(RuntimeError, 'only 0'):
                    gen.attempts('helper', record, Path(work))
                self.assertEqual(call.call_count, 6)
            with patch.object(gen.subprocess, 'check_output', return_value='1.19.0'), \
                    patch.object(gen, 'api', return_value={'models': []}):
                with self.assertRaisesRegex(RuntimeError, 'missing pinned'):
                    gen.generate(Path(work) / 'new', 'history')

    def test_glm_is_live_and_requires_independent_sessions(self):
        record = gen.baseline('clamp')
        with tempfile.TemporaryDirectory() as work:
            sample = dict(record['attempts'][0], done_reason='stop')
            with patch.object(gen, 'opencode', return_value=sample) as call:
                with self.assertRaisesRegex(ValueError, 'reused OpenCode'):
                    gen.attempts('clamp', record, Path(work))
                self.assertEqual(call.call_count, 2)
            with patch.object(gen, 'opencode', side_effect=[
                    dict(sample, done_reason='length'), sample, dict(sample, session='other')]) as call:
                self.assertEqual(len(gen.attempts('clamp', record, Path(work))), 2)
                self.assertEqual(call.call_count, 3)
        with patch.dict(os.environ, GITHUB_ACTIONS='true', OPENCODE_API_KEY=''):
            with self.assertRaisesRegex(RuntimeError, 'gateway unavailable'):
                gen.opencode(record['prompt'])

    def test_examples_bound_to_generation(self):
        gate.preflight('')
        for case in ('clamp', 'helper', 'dtype', 'loop'):
            path = GATE / 'candidates' / case
            source = path.with_suffix('.py').read_text()
            receipt = json.loads(path.with_suffix('.json').read_text())
            with self.subTest(case=case):
                for key in ('model', 'source', 'prompt', 'generated'):
                    with self.assertRaises(ValueError):
                        gate.verify_source(case, source, dict(receipt, **{key: ''}))
                old = dict(receipt, prompt='earlier guidance')
                with self.assertRaisesRegex(ValueError, 'reused'):
                    gate.verify_source(case, source, receipt, ('# same AST\n' + source, old))
                with self.assertRaises(ValueError):
                    control = (GATE / 'controls' / (case + '.py')).read_text()
                    gate.verify_source(case, control, dict(receipt, source=gate.digest(control)))

    def test_incomplete_or_false_receipts(self):
        cases = json.loads((GATE / 'cases.json').read_text())
        rows = []
        for case, size in [('clamp', 97), ('helper', 64), ('dtype', 64), ('loop', 128)]:
            for variant in ('controls', 'candidates'):
                for stage in ('negative', 'compile', 'camodel'):
                    if variant == 'candidates' and stage == 'negative':
                        continue
                    rows.append(dict(case=case, variant=variant, stage=stage, elements=size,
                                     sha256=gate.digest((GATE / variant / (case + '.py')).read_text()),
                                     profile='Ascend950PR_9599', dtype='torch.float32',
                                     memory=[] if stage == 'negative' else [{'UB': 256}],
                                     rejected=cases[case][0], diagnostic=cases[case][1],
                                     unsupported='bad torch.int32', unchanged=True, exact=True, ticks=1))

        def audit(records):
            return gate.verify_log(['PROBE ' + json.dumps(row) for row in records])

        self.assertEqual(len(audit(rows)), 20)
        for i in range(len(rows)):
            with self.assertRaises(ValueError):
                audit(rows[:i] + rows[i + 1:])
        for index, key, value in [(0, 'diagnostic', 'timeout'), (0, 'rejected', 'ImportError'),
                                  (1, 'memory', []), (1, 'unchanged', False), (2, 'ticks', 0),
                                  (4, 'elements', 64), (9, 'exact', False), (13, 'unsupported', ''),
                                  (19, 'profile', 'other'), (19, 'variant', 'controls')]:
            with self.subTest(index=index, key=key), self.assertRaises(ValueError):
                audit(rows[:index] + [dict(rows[index], **{key: value})] + rows[index + 1:])
        with self.assertRaises(ValueError):
            audit(rows + rows[:1])

    def test_container_failure_or_empty_success_is_fatal(self):
        with tempfile.TemporaryDirectory() as work:
            binary = Path(work) / 'docker'
            binary.write_text('#!/bin/sh\necho PASS\nexit "$CODE"\n')
            binary.chmod(0o755)
            for code in ('0', '1', '124', '125'):
                env = dict(os.environ, PATH=work + ':' + os.environ['PATH'],
                           ISSUE_RESULTS=str(Path(work) / code), ISSUE_BASE='', CODE=code,
                           PYASC_SIM_IMAGE=gate.IMAGE)
                result = subprocess.run(['bash', str(GATE / 'run.sh')], env=env, capture_output=True)
                self.assertIn(b'PASS', result.stdout, result.stderr)
                self.assertNotEqual(result.returncode, 0)

    def test_required_check_is_fail_closed(self):
        workflow = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())
        for event in ('pull_request', 'merge_group'):
            self.assertIn(event, workflow[True])
        job = workflow['jobs']['required-camodel']
        self.assertEqual(job['if'], 'always()')
        self.assertEqual(job['needs'], ['pr-gate', 'examples-gate', 'issue-history', 'issue-current'])
        self.assertEqual(job['permissions'], {})
        self.assertEqual(job['steps'][0]['if'], 'cancelled()')
        self.assertEqual(job['steps'][0]['run'], 'exit 1')
        self.assertEqual(job['steps'][1]['if'], 'always()')
        step = next(s for s in workflow['jobs']['examples-gate']['steps'] if s.get('id') == 'issue-gate')
        self.assertNotIn('if', step)
        self.assertIn('bash tests/integration/issue_gate/run.sh', step['run'])
        policy = json.loads((ROOT / '.github/rulesets/required-camodel.json').read_text())
        checks = next(r for r in policy['rules'] if r['type'] == 'required_status_checks')['parameters']
        self.assertTrue(checks['strict_required_status_checks_policy'])
        self.assertIn({'context': 'required-camodel', 'integration_id': 15368},
                      checks['required_status_checks'])
        jobs = workflow['jobs']
        for name in job['needs']:
            self.assertIn('head.repo.full_name == github.repository', jobs[name]['if'])
        for mode in ('history', 'current'):
            branch = jobs['issue-' + mode]
            self.assertEqual(branch['needs'], 'pr-gate')
            self.assertEqual(branch['runs-on'], ['self-hosted', 'Linux', 'ARM64'])
            self.assertFalse(branch['steps'][0]['with']['persist-credentials'])
            upload = branch['steps'][-1]
            self.assertEqual(upload['if'], 'always()')
            self.assertEqual(upload['with']['if-no-files-found'], 'error')
            self.assertIn('issue-' + mode, upload['with']['name'])
            check = next(s for s in branch['steps'] if s.get('id') == 'verify')
            self.assertIn('check-generation.sh ' + mode, check['run'])
            self.assertIn('git rev-parse HEAD', check['run'])
            self.assertNotIn('if', check)
        self.assertNotIn('OPENCODE_API_KEY', str(jobs['issue-current']))
        provider, = [s for s in jobs['issue-history']['steps'] if 'OPENCODE_API_KEY' in s.get('env', {})]
        self.assertNotIn('docker run', provider['run'])
        for line in provider['run'].split("<<'HASHES'\n")[1].split('\nHASHES')[0].splitlines():
            sha, filename = line.split()
            self.assertEqual(sha, gate.digest((ROOT / filename).read_text()))
        sha = 'a' * 40
        env = dict(GITHUB_EVENT_NAME='pull_request', GITHUB_SHA=sha, STATIC='success',
                   EXAMPLES='success', VERIFIED=sha, HISTORY='success', HISTORY_SHA=sha,
                   CURRENT='success', CURRENT_SHA=sha)
        changes = [{key: value} for key in ('STATIC', 'EXAMPLES', 'HISTORY', 'CURRENT')
                   for value in ('failure', 'cancelled', 'skipped', '')]
        changes += [{key: value} for key in ('VERIFIED', 'HISTORY_SHA', 'CURRENT_SHA')
                    for value in ('', 'b' * 40)]
        for event in ('pull_request', 'merge_group'):
            env['GITHUB_EVENT_NAME'] = event
            for change in [{}] + changes:
                result = subprocess.run(['bash', '-c', job['steps'][1]['run']], env=dict(env, **change))
                self.assertEqual(result.returncode == 0, not change, change)

    def test_current_generation_is_independent_and_auditable(self):
        def answer(path, request=None):
            if path == 'tags':
                return dict(models=[dict(name=gen.MODEL, digest=gen.PIN)])
            case = next(c for c in gen.CASES if gen.current_prompt(c) == request['prompt'])
            self.assertIn(gen.guidance(case), request['prompt'])
            self.assertNotIn(gen.ERRORS[case][1], request['prompt'])
            return dict(model=gen.MODEL, created_at='mock', done_reason='stop',
                        response=(GATE / 'candidates' / (case + '.py')).read_text())

        with tempfile.TemporaryDirectory() as work, patch.object(gen, 'api', side_effect=answer) as calls, \
                patch.object(gen, 'attempts', side_effect=AssertionError), \
                patch.object(gen, 'opencode', side_effect=AssertionError):
            out = Path(work) / 'new'
            gen.generate(out, 'current')
            self.assertEqual(calls.call_count, 5)
            gate.verify_outputs('current', out)
            path = out / 'helper-after.py'
            path.write_text(path.read_text() + '# replaced\n')
            with self.assertRaisesRegex(ValueError, 'unbound'):
                gate.verify_outputs('current', out)
        with tempfile.TemporaryDirectory() as work, patch.object(gen, 'api', return_value={'models': []}):
            with self.assertRaisesRegex(RuntimeError, 'missing pinned'):
                gen.generate(Path(work) / 'missing', 'current')
