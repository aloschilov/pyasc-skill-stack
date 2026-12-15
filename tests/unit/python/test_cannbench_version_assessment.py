"""Offline lifecycle tests: unchanged ZIP, one explicit assessment, no replay."""
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

import test_prepared_l1 as fixtures

l1 = fixtures.l1
smoke = l1.smoke
import version_assessment as assessment


class VersionAssessment(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.PreparedL1Test(methodName="runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        self.parent, self.ledger, self.q = f.run, f.ledger, f.q
        self.q._client.token = "offline-test-token"
        self.job = f.completed_job()
        f.verify_aot_fixture(*f.aot_fixture())
        self.original = deepcopy(f.manifest)
        digest = self.original["files"]["submission.zip"]
        self.job["job_tag"] = "pyasc-smoke-" + digest[:24]
        self.report = f.retained_report(self.job)
        smoke.save(self.parent / "report.json", self.report)
        self.q._client.get_job.return_value = {"job": self.job}
        self.download = patch.object(l1, "download", return_value=(self.parent / "submission.zip").read_bytes())
        self.download.start(); self.addCleanup(self.download.stop)
        self.anonymous = patch.object(l1.urllib.request, "urlopen", side_effect=lambda *a, **k:
                                     io.BytesIO(json.dumps({"job": self.job}).encode()))
        self.anonymous.start(); self.addCleanup(self.anonymous.stop)
        self.receipt = l1.result_receipt(self.parent, self.original, self.report, self.q)
        smoke.save(self.parent / "service-receipt.json", self.receipt)
        self.parent_state = {
            "phase": "finished", "status": "succeeded", "run_dir": str(self.parent),
            "manifest_sha256": smoke.sha(self.parent / "manifest.json"), "archive_sha256": digest,
            "job_tag": self.job["job_tag"], "job_id": self.job["id"],
            "submission_id": self.job["submission_id"], "benchmark_slug": "official-tasks",
        }
        self.parent_record = self.ledger / (digest + ".json")
        smoke.save(self.parent_record, self.parent_state)
        self.parent_bytes = self.parent_record.read_bytes()
        self.catalog = dict(self.original["catalog"], benchmark_version="2.1.1")
        self.snapshot = patch.object(smoke, "group_snapshot", return_value=(self.catalog, f.tasks))
        self.snapshot.start(); self.addCleanup(self.snapshot.stop)
        self.run = assessment.stage(self.parent, self.parent.parent / "staged", self.ledger, self.q)
        self.record, _, _ = assessment.validate(self.run, self.ledger)

    def submit(self, run=None):
        return smoke.submit_once(self.q, run or self.run, self.ledger,
                                 selections=l1.OPERATORS, public=True,
                                 allow_confirmed_jobs=True, version_assessment=True)

    def test_explicit_child_once_and_ordinary_duplicate_still_original(self):
        self.assertEqual(smoke.sha(self.run / "submission.zip"), smoke.sha(self.parent / "submission.zip"))
        first = self.submit()
        self.assertEqual(self.submit(), first)
        self.q._submit_streaming.assert_called_once()
        self.q._check_credit.assert_called_once_with(2)
        self.assertEqual(self.q._submit_streaming.call_args.kwargs["benchmark_version"], "2.1.1")
        self.assertEqual(self.parent_record.read_bytes(), self.parent_bytes)
        self.assertEqual(smoke.submit_once(self.q, self.parent, self.ledger), self.parent_state)
        self.assertEqual(first["parent"]["parent_job_id"], self.job["id"])
        self.assertTrue(assessment.record_matches(self.record, first))

    def test_separate_run_directory_is_not_a_second_assessment(self):
        self.submit()
        copy = self.run.parent / "copy"
        shutil.copytree(self.run, copy)
        self.submit(copy)
        self.q._submit_streaming.assert_called_once()
        changed = smoke.verify(copy)
        changed["scope"] += " another label"
        smoke.save(copy / "manifest.json", changed)
        with self.assertRaisesRegex(ValueError, "already has an intent"):
            self.submit(copy)
        self.q._submit_streaming.assert_called_once()

    def test_unknown_exception_and_empty_reconciliation_never_replay(self):
        self.q._submit_streaming.side_effect = TimeoutError("delivery unknown")
        with self.assertRaises(TimeoutError):
            self.submit()
        self.assertEqual(self.submit()["phase"], "ambiguous")
        with self.assertRaisesRegex(RuntimeError, "reconciliation"):
            smoke.collect(self.q, self.run, self.ledger)
        self.q._submit_streaming.assert_called_once()
        self.assertEqual(self.parent_record.read_bytes(), self.parent_bytes)

    def test_process_interruption_after_intent_never_replay(self):
        def interrupted(*a, **kw):
            self.assertEqual(assessment.read(self.record)["phase"], "upload-intent")
            raise KeyboardInterrupt()
        self.q._submit_streaming.side_effect = interrupted
        with self.assertRaises(KeyboardInterrupt):
            self.submit()
        self.assertEqual(self.submit()["phase"], "upload-intent")
        self.q._submit_streaming.assert_called_once()

    def recollect_parent(self):
        self.q._client.get_job.return_value = {"job": self.job}
        code, _ = smoke.collect(self.q, self.parent, self.ledger)
        self.assertEqual(code, 0)
        self.assertNotEqual(self.parent_record.read_bytes(), self.parent_bytes)

    def test_parent_recollection_does_not_block_existing_child_collection(self):
        state = self.submit()
        lineage = deepcopy(state["parent"])
        self.recollect_parent()
        self.assertEqual(self.submit(), state)
        job = dict(self.job, id=state["job_id"], submission_id=state["submission_id"],
                   job_tag=state["job_tag"], benchmark_version="2.1.1")
        self.q._client.get_job.return_value = {"job": job}
        code, report = smoke.collect(self.q, self.run, self.ledger)
        self.assertEqual(code, 0)
        self.assertEqual(report["job_id"], state["job_id"])
        self.assertEqual(assessment.read(self.record)["parent"], lineage)
        self.q._submit_streaming.assert_called_once()

    def test_parent_recollection_preserves_unknown_and_allows_original_reconciliation(self):
        self.q._submit_streaming.side_effect = TimeoutError("delivery unknown")
        with self.assertRaises(TimeoutError):
            self.submit()
        state = assessment.read(self.record)
        self.recollect_parent()
        self.assertEqual(self.submit()["phase"], "ambiguous")
        with self.assertRaisesRegex(RuntimeError, "reconciliation"):
            smoke.collect(self.q, self.run, self.ledger)
        self.assertEqual(assessment.read(self.record), state)
        job = dict(self.job, id="job_999", submission_id="sub_999",
                   job_tag=state["job_tag"], benchmark_version="2.1.1")
        self.q._client.list_jobs.return_value = {"jobs": [job]}
        self.q._client.get_job.return_value = {"job": job}
        code, report = smoke.collect(self.q, self.run, self.ledger)
        self.assertEqual(code, 0)
        self.assertEqual(report["job_id"], "job_999")
        self.assertEqual(assessment.read(self.record)["parent"], state["parent"])
        self.q._submit_streaming.assert_called_once()

    def test_existing_child_collection_rejects_changed_identity_or_lineage(self):
        state = self.submit()
        for field, value in (("manifest_sha256", "0" * 64), ("archive_sha256", "0" * 64),
                             ("job_tag", "other"), ("version_assessment", {}), ("parent", {})):
            smoke.save(self.record, dict(state, **{field: value}))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "different manifest or identity"):
                smoke.collect(self.q, self.run, self.ledger)
        smoke.save(self.record, state)
        manifest = smoke.verify(self.run)
        smoke.save(self.run / "manifest.json", dict(manifest, scope="changed after intent"))
        with self.assertRaisesRegex(ValueError, "different manifest or identity"):
            smoke.collect(self.q, self.run, self.ledger)
        self.q._submit_streaming.assert_called_once()

    def test_missing_job_id_is_unknown_even_if_response_returns(self):
        self.q._submit_streaming.return_value = {"submission_id": "sub_123"}
        with self.assertRaisesRegex(ValueError, "Unknown submission delivery"):
            self.submit()
        self.assertEqual(self.submit()["phase"], "upload-intent")
        self.q._submit_streaming.assert_called_once()

    def test_other_unknown_shared_ledger_blocks_before_post(self):
        smoke.save(self.ledger / ("f" * 64 + ".json"), {"phase": "ambiguous", "job_id": None})
        with self.assertRaisesRegex(ValueError, "Reconcile existing intent"):
            self.submit()
        self.q._submit_streaming.assert_not_called()
        self.assertFalse(self.record.exists())

    def test_failed_or_unknown_parent_cannot_stage_an_assessment(self):
        for change in ({"phase": "ambiguous"}, {"status": "correctness_failed"},
                       {"job_id": None}, {"submission_id": None}):
            smoke.save(self.parent_record, dict(self.parent_state, **change))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "terminal successful"):
                assessment.stage(self.parent, self.run.parent, self.ledger, self.q)
        self.q._submit_streaming.assert_not_called()

    def test_live_parent_result_revision_prevents_post(self):
        current = deepcopy(self.job)
        current["results"]["operators"][0]["cases"][0]["accuracy"]["passed"] = False
        self.q._client.get_job.return_value = {"job": current}
        with self.assertRaisesRegex(ValueError, "Live parent results changed"):
            self.submit()
        self.q._submit_streaming.assert_not_called()

    def test_assessment_is_not_an_ordinary_submit_or_upload_retry(self):
        with self.assertRaisesRegex(ValueError, "explicit submission action"):
            smoke.submit_once(self.q, self.run, self.ledger, selections=l1.OPERATORS, public=True)
        for flag in ("retry_partial", "retry_maintenance"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "not an upload retry"):
                smoke.submit_once(self.q, self.run, self.ledger, public=True,
                                  version_assessment=True, **{flag: True})
        self.q._submit_streaming.assert_not_called()

    def test_version_or_case_change_requires_new_qualification_not_migration(self):
        for value in (dict(self.catalog, benchmark_version="2.1.2"),
                      dict(self.catalog, required_cases=41)):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "exact public task"):
                assessment.compatibility(self.parent, self.original, value, self.fixture.tasks)
        with self.assertRaisesRegex(ValueError, "exact public task"):
            assessment.compatibility(self.parent, self.original, self.catalog, {"changed": "golden"})

    def test_changed_parent_or_child_payload_cannot_create_intent(self):
        for path in (self.parent / "service-receipt.json", self.parent / "qualification.json",
                     self.run / "submission.zip", self.run / "version-compatibility.json"):
            content = path.read_bytes()
            path.write_bytes(content + b" ")
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.submit()
            path.write_bytes(content)
        self.q._submit_streaming.assert_not_called()

    def test_live_parent_failure_or_wrong_submission_prevents_new_assessment(self):
        for change in ({"status": "correctness_failed"}, {"submission_id": "sub_999"},
                       {"benchmark_version": "2.1.1"}):
            self.q._client.get_job.return_value = {"job": dict(self.job, **change)}
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Live parent job"):
                self.submit()
        self.q._submit_streaming.assert_not_called()

    def test_forged_receipt_does_not_replace_strict_numerical_check(self):
        self.job["results"]["operators"][0]["cases"][0]["accuracy"]["passed"] = False
        smoke.save(self.parent / "job.json", {"job": self.job})
        self.receipt["job_sha256"] = smoke.sha(self.parent / "job.json")
        smoke.save(self.parent / "service-receipt.json", self.receipt)
        new = assessment.stage(self.parent, self.run.parent, self.ledger, self.q)
        with self.assertRaisesRegex(ValueError, "numerical pass"):
            self.submit(new)
        self.q._submit_streaming.assert_not_called()

    def test_collect_uses_child_identity_and_exact_new_version(self):
        state = self.submit()
        job = deepcopy(self.job)
        job.update(id=state["job_id"], submission_id=state["submission_id"], job_tag=state["job_tag"],
                   benchmark_version="2.1.1")
        self.q._client.get_job.return_value = {"job": job}
        code, report = smoke.collect(self.q, self.run, self.ledger)
        self.assertEqual(code, 0)
        self.assertEqual(report["job_id"], state["job_id"])
        self.assertEqual(self.parent_record.read_bytes(), self.parent_bytes)
        job["benchmark_version"] = "2.1.0"
        with self.assertRaisesRegex(ValueError, "Assessment job differs"):
            smoke.collect(self.q, self.run, self.ledger)

    def test_child_cannot_be_hidden_private_or_different_operator_selection(self):
        for change in ({"case_set": "hidden"}, {"is_private": True},
                       {"is_independent_environment": True}, {"selected_operators": ["swi_glu"]},
                       {"target_hardware": "other"}):
            job = dict(self.job, benchmark_version="2.1.1", **change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Assessment job differs"):
                assessment.validate_job(job)

    def test_cli_account_lock_excludes_another_process_before_post(self):
        # Exercise the production CLI's same ledger lock, not a thread-only mock.
        process = subprocess.Popen([sys.executable, "-c",
            "import fcntl,sys; f=open(sys.argv[1],'a'); fcntl.flock(f,fcntl.LOCK_EX); "
            "print('locked',flush=True); sys.stdin.read()", str(self.ledger / "lock")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(process.stdout.readline().strip(), "locked")
            home = self.parent.parent / "home"
            (home / ".local/state").mkdir(parents=True)
            (home / ".local/state/pyasc-cannbench-l1").symlink_to(self.run.parent)
            (home / ".local/state/pyasc-cannbench-smoke").symlink_to(self.ledger)
            self.q._client._get_json.return_value = {"maintenance": {"enabled": False}}
            with (patch.object(l1.Path, "home", return_value=home),
                  patch.object(l1.sys, "argv", ["prepared_l1", "submit-version-assessment", self.run.name]),
                  patch.object(l1, "ci_client", return_value=self.q),
                  patch.object(l1, "require_target_dispatch"), patch.object(l1, "require_source_aot_full_build"),
                  self.assertRaises(BlockingIOError)):
                l1.main()
            self.q._submit_streaming.assert_not_called()
        finally:
            process.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main()
