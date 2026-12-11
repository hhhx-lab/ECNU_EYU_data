"""Retrieve the lightweight evidence for the completed test104 batch."""

import argparse
import base64
import hashlib
import io
import json
import os
import runpy
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from operate import ACCESS, ROOT, c, remote_python


def inventory(plan, snapshot):
    entries = snapshot["evidence"]
    expected = {f"evidence/{name}": entry["sha256"] for name, entry in entries.items()}
    accounting = {tuple(line.split("|")[0:5:3] + line.split("|")[4:5])
                  for line in snapshot["sacct"]["stdout"].splitlines()}
    c.require(snapshot["remote_root_exists"] and all(snapshot["files"].values()) and
              snapshot["squeue"]["returncode"] == snapshot["sacct"]["returncode"] == 0,
              "scheduler or package evidence incomplete")
    identity = c.identity()
    stages = {}
    for stage in plan["jobs"]:
        held = entries[f"HELD_{stage}.json"]["data"]
        complete = entries[f"{stage}_COMPLETE.json"]["data"]
        job = held["job_id"]
        c.require((job, "COMPLETED", "0:0") in accounting and complete["job_id"] == job and
                  complete["status"] == "pass" and all(complete[k] == v for k, v in identity.items()),
                  f"stage completion mismatch: {stage}")
        stages[stage] = complete
        for field in ("StdOut", "StdErr"):
            relative = Path(held["scontrol"][field]).relative_to(plan["remote_root"])
            c.require(relative.parent == Path("logs"), f"unexpected log path: {relative}")
            expected[str(relative)] = None

    aggregate = stages["aggregate"]
    c.require((aggregate["case_count"], aggregate["checkpoint_count"], aggregate["metrics_per_checkpoint"])
              == (104, 27, 72) and aggregate["route_job_ids"] == {s: stages[s]["job_id"] for s in c.ROUTES},
              "aggregate coverage mismatch")
    for name, digest in aggregate["comparison_files"].items():
        expected[f"comparison/{name}"] = digest
    for cohort, digest in stages["prepare"]["cohort_sha256"].items():
        expected[f"cohort/{cohort}/SOURCE_FILES.json"] = digest
    models = {model["run"]: model for model in plan["models"]}
    runs = {}
    for stage in ("smoke", *c.ROUTES):
        smoke = stage == "smoke"
        cohort = "smoke" if smoke else "test104"
        ids = {case["source_case_id"] for case in c.cases(plan, smoke)}
        checkpoints = stages[stage]["checkpoints"]
        names = {"B0_f0", "original_E_f0", "K1_f0"} if smoke else {
            run for run, model in models.items() if model["route"] == stage}
        c.require(set(checkpoints) == names, f"checkpoint coverage mismatch: {stage}")
        for run, record in checkpoints.items():
            c.require(record["case_count"] == len(ids) and record["checkpoint_sha256"] ==
                      models[run]["checkpoint_sha256"], f"checkpoint identity mismatch: {run}")
            folder = f"results/{cohort}/{run}"
            runs[folder] = ids
            expected[f"{folder}/PREDICTIONS.json"] = record["predictions_sha256"]
            expected[f"{folder}/evaluation/leaderboard_metrics.csv"] = record["metrics_sha256"]
            for name in ("INFERENCE_STARTED.json", "met.log", "evaluation/EVALUATION_COMPLETE.ok",
                         "evaluation/EVALUATION_VALIDATION.json", "evaluation/brats_evaluate.log",
                         "evaluation/brats_parse_metrics.log", "evaluation/panoptica_evaluation_summary.json",
                         "evaluation/evaluation_contract.txt", "evaluation/evaluation_environment.txt"):
                expected[f"{folder}/{name}"] = None
    return expected, runs


def fetch(remote, plan, expected):
    code = f"root={plan['remote_root']!r}\nexpected={expected!r}\n" + '''
import base64, hashlib, io, json, tarfile
from datetime import datetime, timezone
from pathlib import Path

root = Path(root).resolve(strict=True)
remote_utc = datetime.now(timezone.utc).isoformat()
archive = io.BytesIO()
manifest, total = {}, 0
with tarfile.open(fileobj=archive, mode='w:gz') as bundle:
    for name, expected_sha in sorted(expected.items()):
        path = root / name
        if not path.is_file() or not path.is_relative_to(root) or path.resolve() != path:
            raise RuntimeError(f'missing file or unexpected link: {name}')
        size = path.stat().st_size
        total += size
        if size > 16 * 2**20 or total > 128 * 2**20:
            raise RuntimeError(f'lightweight transfer size exceeded: {name}')
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if size != len(data) or (expected_sha is not None and digest != expected_sha):
            raise RuntimeError(f'file identity mismatch: {name}')
        manifest[name] = {'bytes': size, 'sha256': digest}
        member = tarfile.TarInfo(name)
        member.size = size
        bundle.addfile(member, io.BytesIO(data))
print('TEST104_RESULT=' + json.dumps({'files': manifest, 'remote_utc': remote_utc, 'total_bytes': total}))
encoded = base64.b64encode(archive.getvalue()).decode('ascii')
for start in range(0, len(encoded), 32768):
    print('TEST104_ARCHIVE=' + encoded[start:start + 32768])
'''
    output = remote_python(remote, plan, code, timeout=360).splitlines()
    metadata, = (line.removeprefix("TEST104_RESULT=") for line in output if line.startswith("TEST104_RESULT="))
    manifest = json.loads(metadata)
    c.require(set(manifest["files"]) == set(expected), "remote file inventory mismatch")
    raw = base64.b64decode("".join(line.removeprefix("TEST104_ARCHIVE=") for line in output
                                  if line.startswith("TEST104_ARCHIVE=")), validate=True)
    records = manifest["files"]
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as bundle:
        for member in bundle:
            name = member.name
            c.require(member.isfile() and name in records and name not in files and
                      member.size == records[name]["bytes"], f"invalid archive member: {name}")
            data = bundle.extractfile(member).read()
            digest = hashlib.sha256(data).hexdigest()
            c.require(digest == records[name]["sha256"] and expected[name] in (None, digest),
                      f"transfer SHA mismatch: {name}")
            files[name] = data
    c.require(set(files) == set(expected) and sum(map(len, files.values())) == manifest["total_bytes"],
              "transfer coverage mismatch")
    return manifest, files


def verify_results(destination, runs):
    columns = None
    for folder, ids in runs.items():
        root = destination / folder
        evaluation = root / "evaluation"
        csv_file = evaluation / "leaderboard_metrics.csv"
        summary_file = evaluation / "panoptica_evaluation_summary.json"
        validation = c.read(evaluation / "EVALUATION_VALIDATION.json")
        summary = c.read(summary_file)
        fields, _, _ = c.validated_metrics(csv_file, ids)
        if columns is None:
            columns = fields
        c.require(fields == columns and validation["status"] == "pass" and
                  validation["case_count"] == len(ids) and validation["metric_column_count"] == 72 and
                  len(summary["metrics"]) == len(ids) and summary["missings"] == [] and
                  all("error" not in row for row in summary["metrics"]) and
                  set(c.read(root / "PREDICTIONS.json")["files"]) == ids,
                  f"result coverage mismatch: {folder}")
        c.check_sha(csv_file, validation["metrics_csv_sha256"])
        c.check_sha(summary_file, validation["summary_json_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    snapshot_path = args.snapshot.resolve(strict=True)
    c.package_files()
    plan = c.read(ROOT / "EXECUTION_PLAN.json")
    dest = ROOT / "comparison/remote_test104"
    c.require(not dest.exists(), "local result directory already exists")
    expected, runs = inventory(plan, c.read(snapshot_path))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    audit = ROOT / "operator" / f"pull_{stamp}"
    audit.mkdir(mode=0o700)
    started = c.utc()
    c.receipt(audit / "EXPECTED_FILES.json", files=expected, **c.identity())
    access = runpy.run_path(str(ACCESS))
    env = dict(os.environ, ECNU_ATRUST_BROWSER="bridge")
    owned, status, cleanup = False, "failed", None
    try:
        credentials = access["load_ssh_env"]()
        start = subprocess.run([access["VPN"], "start"], env=env, text=True, capture_output=True, timeout=180)
        owned = "VPN_SESSION_OWNED=1" in start.stdout
        c.receipt(audit / "VPN_START.json", session_owned=owned, returncode=start.returncode)
        c.require(start.returncode == 0, "aTrust split VPN startup failed")
        check = subprocess.run([access["VPN"], "check"], env=env, text=True, capture_output=True, timeout=90)
        c.receipt(audit / "VPN_CHECK.json", returncode=check.returncode)
        c.require(check.returncode == 0, "aTrust split routing check failed")
        manifest, files = fetch(access["Remote"](credentials), plan, expected)
        pending = audit / "verified_transfer"
        pending.mkdir(mode=0o700)
        for name, data in files.items():
            path = pending / name
            c.require(path.resolve().is_relative_to(pending), f"unexpected local path: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
            c.check_sha(path, manifest["files"][name]["sha256"])
        verify_results(pending, runs)
        dest.parent.mkdir(exist_ok=True)
        c.require(not dest.exists(), "local result directory appeared during transfer")
        pending.rename(dest)
        c.receipt(audit / "PULL_VALIDATION.json", status="pass", **manifest, **c.identity(),
                  file_count=len(files), full_metric_csv_count=27, smoke_metric_csv_count=3,
                  remote_root=plan["remote_root"], snapshot=str(snapshot_path.relative_to(ROOT)),
                  local_result_root=str(dest.relative_to(ROOT)))
        status = "pass"
        print(json.dumps({"audit": str(audit), "destination": str(dest), "files": len(files),
                          "bytes": manifest["total_bytes"], "remote_utc": manifest["remote_utc"]}), flush=True)
    except Exception as error:
        c.receipt(audit / "STOPPED.json", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        try:
            if owned:
                cleanup = subprocess.run([access["VPN"], "stop"], env=env, text=True, capture_output=True,
                                         timeout=60).returncode
        finally:
            c.receipt(audit / "LOCAL_OPERATION.json", status=status, started_utc=started,
                      vpn_session_owned=owned, vpn_stop_returncode=cleanup, **c.identity())


if __name__ == "__main__":
    main()
