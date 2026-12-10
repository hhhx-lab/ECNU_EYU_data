"""Frozen inputs and receipts shared by the test104 jobs."""

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = {"artifact_status": "experimental_unvalidated", "operator_approved": False,
        "formal_gate_status": "not_run_not_passed"}
ROUTES = ("B0", "B0p", "BL", "BU", "BUL", "original_E", "K1")
MODALITIES = ("t1n", "t1c", "t2w", "t2f")
MET_VERSIONS = {"BraTS-evaluation": "0.0.8", "panoptica": "2.1.0", "numpy": "1.26.4"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def receipt(path, **payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump({**META, "utc": utc(), **payload}, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


def evidence(name, **payload):
    receipt(ROOT / "evidence" / f"{name}.json", **payload)


def run(argv, timeout=60):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout)
    return {"argv": argv, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def checked(result):
    require(result["returncode"] == 0, f"command failed: {result}")
    return result["stdout"]


def check_space(plan):
    free = shutil.disk_usage(ROOT).free
    require(free >= plan["minimum_free_bytes"], f"insufficient storage: {free} bytes available")
    return free


def check_sha(path, expected):
    require(re.fullmatch(r"[0-9a-f]{64}", expected) and sha(path) == expected, f"SHA drift: {path}")


def cases(plan, smoke=False):
    ids = plan["smoke_cases"] if smoke else plan["cases"]
    expected = 2 if smoke else 104
    names = [case["source_case_id"] for case in ids]
    require(len(names) == len(set(names)) == expected, "case coverage drift")
    require(all(re.fullmatch(r"BraTS-MET-\d{5}-\d{3}", name) for name in names), "invalid case ID")
    return ids


def identity():
    return {"plan_sha256": sha(ROOT / "EXECUTION_PLAN.json"),
            "package_sha256": sha(ROOT / "STATIC_SHA256.json")}


def package_files():
    manifest = read(ROOT / "STATIC_SHA256.json")["files"]
    require({"PLAN.md", "EXECUTION_PLAN.json", "slurm/test104.slurm"}.issubset(manifest), "incomplete static manifest")
    for name, expected in manifest.items():
        path = ROOT / name
        require(path.resolve().is_relative_to(ROOT) and not path.is_symlink(), f"invalid package member: {name}")
        check_sha(path, expected)
    return manifest


def plan_check():
    package_files()
    plan = read(ROOT / "EXECUTION_PLAN.json")
    require(plan["remote_root"] == str(ROOT) and all(plan[key] == value for key, value in META.items()),
            "package root/status drift")
    models = plan["models"]
    expected_runs = {(route, fold) for route in ROUTES for fold in range(5 if route in ROUTES[:5] else 1)}
    require(len(models) == 27 and {(model["route"], model["fold"]) for model in models} == expected_runs,
            "model coverage drift")
    locked = cases(plan)
    trial = cases(plan, smoke=True)
    require(len({row["patient_group"] for row in locked}) == 61, "locked patient count drift")
    require(not {row["patient_group"] for row in locked} & {row["patient_group"] for row in trial},
            "smoke and test patients overlap")
    return plan


def check_stage(name, job_id=None):
    result = read(ROOT / "evidence" / f"{name}_COMPLETE.json")
    require(result["status"] == "pass" and all(result[key] == val for key, val in identity().items()),
            f"prerequisite identity drift: {name}")
    if job_id is not None:
        require(result["job_id"] == job_id, f"prerequisite job identity drift: {name}")
    return result


def job_binding(stage):
    job = os.environ["SLURM_JOB_ID"]
    binding = read(ROOT / "evidence" / f"HELD_{stage}.json")
    require(binding["job_id"] == job and binding["job_name"] == os.environ["SLURM_JOB_NAME"] and
            all(binding[key] == val for key, val in identity().items()), f"job binding drift: {stage}")
    return job, binding["deps"]


def validated_metrics(path, requested):
    fields, rows = read_csv(path)
    require(fields and len(fields) == len(set(fields)) == 73 and "subject_id" in fields,
            f"invalid MET columns: {path}")
    require(len(rows) == len(requested) + 3 and all(None not in row and None not in row.values() for row in rows),
            f"invalid MET rows: {path}")
    require([row["subject_id"] for row in rows[-3:]] == ["mean", "std", "median"], f"summary order drift: {path}")
    by_case = {row["subject_id"].removesuffix(".nii.gz"): row for row in rows[:-3]}
    require(set(by_case) == set(requested) and len(by_case) == len(rows) - 3, f"MET case IDs drift: {path}")
    return [field for field in fields if field != "subject_id"], by_case, rows[-3]
