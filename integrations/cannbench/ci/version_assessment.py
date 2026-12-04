"""Explicit standard reassessment of unchanged L1 bytes after catalog retirement.

This is not a hidden rerun or a retry. The ordinary ZIP record stays authoritative;
one separately identified child assessment uses the SAME account ledger and lock.
Only the reviewed public Exp + SwiGLU 2.1.0 -> 2.1.1 transition is supported.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

import smoke


def read(path):
    return json.loads(path.read_bytes())


def identity(manifest):
    return {
        "archive_sha256": manifest["files"]["submission.zip"],
        "benchmark_slug": "official-tasks",
        "benchmark_version": "2.1.1",
        "target_hardware": "950pr",
        "visibility": "public",
        "case_set": "standard",
        "selected_operators": ["exp", "swi_glu"],
    }


def key(value):
    return "assessment-" + hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def tag(value):
    # Keep the existing service tag length convention; the ledger uses all 256 bits.
    return "pyasc-assess-" + key(value).removeprefix("assessment-")[:24]


def record_matches(path, state):
    """Recognize a confirmed child in the normal account concurrency guard."""
    value = state.get("version_assessment")
    return (
        isinstance(value, dict)
        and value == identity({"files": {"submission.zip": state.get("archive_sha256")}})
        and isinstance(value.get("archive_sha256"), str)
        and bool(re.fullmatch(r"[0-9a-f]{64}", value.get("archive_sha256", "")))
        and path.stem == key(value)
        and state.get("job_tag") == tag(value)
    )


def validate_job(job):
    expected = {"benchmark_slug": "official-tasks", "benchmark_version": "2.1.1",
                "target_hardware": "950pr", "case_set": "standard"}
    if (any(job.get(k) != v for k, v in expected.items())
            or job.get("is_private") is not False or job.get("is_independent_environment") is not False
            or not isinstance(job.get("selected_operators"), list)
            or sorted(job["selected_operators"]) != ["exp", "swi_glu"]):
        raise ValueError("Assessment job differs from the explicit standard 2.1.1 scope")


def parent_binding(parent, ledger):
    """Bind retained successful qualification to the untouched original record."""
    import prepared_l1 as l1

    parent = smoke.external(parent)
    manifest_sha = smoke.sha(parent / "manifest.json")
    manifest = l1.verify_package(parent, manifest_sha)
    if (manifest.get("version_assessment") or manifest["visibility"] != "public"
            or manifest["catalog"]["benchmark_version"] != "2.1.0"):
        raise ValueError("Assessment requires the original public 2.1.0 parent")
    digest = manifest["files"]["submission.zip"]
    record = ledger / (digest + ".json")
    state, receipt, job = read(record), read(parent / "service-receipt.json"), read(parent / "job.json")["job"]
    if (state.get("phase") != "finished" or state.get("status") != "succeeded"
            or state.get("manifest_sha256") != manifest_sha
            or Path(state.get("run_dir", "")).resolve() != parent
            or state.get("archive_sha256") != digest
            or state.get("job_tag") != "pyasc-smoke-" + digest[:24]
            or not re.fullmatch(r"job_[0-9a-f]+", state.get("job_id") or "")
            or not re.fullmatch(r"sub_[0-9a-f]+", state.get("submission_id") or "")):
        raise ValueError("Parent is not a bound terminal successful original submission")
    expected = {
        "job": state["job_id"], "submission": state["submission_id"],
        "version": "2.1.0", "hardware": "950pr", "visibility": "public",
        "package_sha256": digest, "job_sha256": smoke.sha(parent / "job.json"),
        "qualification_sha256": manifest["files"]["qualification.json"],
    }
    if (any(receipt.get(k) != v for k, v in expected.items())
            or job.get("id") != state["job_id"] or job.get("submission_id") != state["submission_id"]
            or job.get("job_tag") != state["job_tag"] or job.get("status") != "succeeded"):
        raise ValueError("Parent receipt or hardware job identity changed")
    return manifest, {
        "parent_run": str(parent), "parent_manifest_sha256": manifest_sha,
        "parent_record_sha256": smoke.sha(record),
        "parent_receipt_sha256": smoke.sha(parent / "service-receipt.json"),
        "parent_report_sha256": smoke.sha(parent / "report.json"),
        "parent_job_id": state["job_id"], "parent_submission_id": state["submission_id"],
    }


def compatibility(parent, original, catalog, tasks):
    expected = dict(original["catalog"], benchmark_version="2.1.1")
    if catalog != expected or tasks != read(parent / "task.json"):
        raise ValueError("Version assessment requires exact public task/catalog equality except version")
    return {
        "policy": "public-l1-2.1.0-to-2.1.1-v1",
        "old_catalog": original["catalog"], "new_catalog": catalog,
        "unchanged_task_sha256": smoke.sha(parent / "task.json"),
        "unchanged_package_sha256": original["files"]["submission.zip"],
        "unchanged_qualification_sha256": original["files"]["qualification.json"],
        "limits": "Public contract equality only; hidden eligibility and evaluator/scoring equivalence are unverified. "
                  "A new standard result is required; standard cases do not exercise changed fallback paths.",
    }


def validate(run, ledger, queue=None):
    """Return the one child record/tag; live validation is GET-only before intent."""
    import prepared_l1 as l1

    manifest = l1.verify_package(run, smoke.sha(run / "manifest.json"))
    lineage = manifest["version_assessment"]
    value = identity(manifest)
    record = ledger / (key(value) + ".json")
    if record.exists():
        # An existing intent owns this assessment, including UNKNOWN delivery.
        # Parent GET collection may refresh its ledger/report timestamps; retain
        # the original lineage instead of making reconciliation depend on them.
        state = read(record)
        if (state.get("manifest_sha256") != smoke.sha(run / "manifest.json")
                or state.get("archive_sha256") != manifest["files"]["submission.zip"]
                or state.get("version_assessment") != value
                or state.get("job_tag") != tag(value)
                or state.get("parent") != lineage):
            raise ValueError("Assessment already has an intent with different manifest or identity")
        return record, tag(value), value
    parent = Path(lineage["parent_run"])
    original, expected = parent_binding(parent, ledger)
    if lineage != expected:
        raise ValueError("Assessment parent lineage changed")
    if (manifest["visibility"] != "public" or manifest["target_hardware"] != original["target_hardware"]
            or manifest["aggregation_token"] != original["aggregation_token"]
            or any(manifest["files"][name] != original["files"][name]
                   for name in ("submission.zip", "qualification.json", "task.json"))):
        raise ValueError("Assessment must keep the original qualified bytes and destination")
    if "version-compatibility.json" not in manifest["files"]:
        raise ValueError("Missing manifest-bound compatibility receipt")
    checked = compatibility(parent, original, manifest["catalog"], read(run / "task.json"))
    if read(run / "version-compatibility.json") != checked:
        raise ValueError("Assessment compatibility receipt changed")
    if queue is not None:
        current = queue._client.get_job(lineage["parent_job_id"])["job"]
        saved = read(parent / "job.json")["job"]
        for field in ("id", "submission_id", "job_tag", "status", "benchmark_slug", "benchmark_version",
                      "target_hardware", "runner_hardware", "case_set", "is_private", "is_independent_environment",
                      "result_score", "selected_operators"):
            if field not in current or current[field] != saved.get(field):
                raise ValueError("Live parent job changed: " + field)
        results = current.get("results")
        if results is None and current.get("has_results") is True:
            results = queue._client._get_json(f'/api/jobs/{lineage["parent_job_id"]}/results')["results"]
        if results != saved.get("results"):
            raise ValueError("Live parent results changed or are unavailable")
        # Reuse the complete gate, raw accuracy/profiling checks, returned ZIP
        # binding and public visibility check. Never trust a receipt boolean.
        if l1.result_receipt(parent, original, read(parent / "report.json"), queue) != read(parent / "service-receipt.json"):
            raise ValueError("Parent strict receipt no longer verifies")
    return record, tag(value), value


def stage(parent, base, ledger, queue):
    """GET-only preparation; no changes to the parent or its canonical record."""
    import prepared_l1 as l1

    original, lineage = parent_binding(parent, ledger)
    parent = Path(lineage["parent_run"])
    catalog, tasks = smoke.group_snapshot(queue, l1.OPERATORS)
    receipt = compatibility(parent, original, catalog, tasks)
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=base) as temporary:
        run = Path(temporary) / "prepared"
        run.mkdir()
        for name in ("submission.zip", "qualification.json", "task.json"):
            shutil.copyfile(parent / name, run / name)
        smoke.save(run / "version-compatibility.json", receipt)
        manifest = dict(original, catalog=catalog, version_assessment=lineage,
                        files={name: smoke.sha(run / name) for name in
                               ("submission.zip", "qualification.json", "task.json", "version-compatibility.json")})
        smoke.save(run / "manifest.json", manifest)
        validate(run, ledger)
        destination = base / smoke.sha(run / "manifest.json")
        if destination.exists():
            validate(destination, ledger)
        else:
            run.rename(destination)
    return destination
