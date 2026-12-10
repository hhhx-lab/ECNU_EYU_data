"""Prepare test104 and run the frozen inference and MET stages."""

import gc
import json
import os
import subprocess
import sys
from pathlib import Path

import contract as c
import provenance


def volumes(path, geometry=None, *, labels=False):
    import nibabel as nib
    import numpy as np

    image = nib.load(str(path))
    affine = image.affine
    c.require(len(image.shape) == 3 and bool(np.isfinite(affine).all()) and
              abs(float(np.linalg.det(affine[:3, :3]))) > 1e-8, f"invalid image geometry: {path}")
    if geometry is not None:
        c.require(image.shape == tuple(geometry["shape"]) and np.allclose(affine, geometry["affine"], rtol=0, atol=1e-5),
                  f"image/reference geometry mismatch: {path}")
    data = np.asanyarray(image.dataobj)
    c.require(bool(np.isfinite(data).all()), f"nonfinite voxel values: {path}")
    result = {"shape": list(image.shape), "affine": affine.tolist()}
    if labels:
        c.require(bool(np.isin(data, [0, 1, 2, 3, 4]).all()), f"non-integer or unknown label: {path}")
        result["has_rc"] = bool((data == 4).any())
    return result


def cohort_files(plan, smoke):
    directory = c.ROOT / "cohort" / ("smoke" if smoke else "test104")
    official = Path(plan["canonical_data"])
    old_raw = Path(plan["completion_raw"])
    fixed103 = Path(plan["smoke_case_source"])
    hashes = {}
    refs = {}
    for subset in ("input", "reference"):
        (directory / subset).mkdir(parents=True, exist_ok=False)
    for row in c.cases(plan, smoke):
        case = row["source_case_id"]
        nnunet_id = row["nnunet_case_id"]
        reference_geometry = None
        for mod in ("seg", *c.MODALITIES):
            src = official / case / (mod + ".nii.gz")
            if mod == "seg":
                relative = f"reference/{case}.nii.gz"
                split_link = old_raw / "labelsTs" / f"{nnunet_id}.nii.gz"
            else:
                index = c.MODALITIES.index(mod)
                relative = f"input/{case}_{index:04d}.nii.gz"
                split_link = old_raw / "imagesTs" / f"{nnunet_id}_{index:04d}.nii.gz"
            approved = fixed103 / relative if smoke else split_link
            real = src.resolve(strict=True)
            c.require(real == approved.resolve(strict=True) and real.is_file(), f"source identity drift: {src}")
            digest = c.sha(real)
            if smoke:
                c.require(digest == plan["smoke_input_reference_sha256"][str(approved)], f"smoke source SHA drift: {src}")
            info = volumes(real, geometry=reference_geometry, labels=mod == "seg")
            if mod == "seg":
                refs[case] = reference_geometry = info
            (directory / relative).symlink_to(real)
            hashes[relative] = {"path": str(real), "sha256": digest, "bytes": real.stat().st_size}
    c.receipt(directory / "SOURCE_FILES.json", case_count=len(refs), files=hashes, references=refs)
    return c.sha(directory / "SOURCE_FILES.json")


def check_cohort(name, expected_sha):
    directory = c.ROOT / "cohort" / name
    manifest = directory / "SOURCE_FILES.json"
    c.check_sha(manifest, expected_sha)
    data = c.read(manifest)
    for name, entry in data["files"].items():
        source = directory / name
        c.require(source.is_symlink() and str(source.resolve(strict=True)) == entry["path"] and
                  source.stat().st_size == entry["bytes"], f"source link drift: {source}")
        c.check_sha(source, entry["sha256"])
    return directory, data["references"]


def metric_environment(plan):
    env = Path(plan["met_environment"]) / "bin"
    for name in ("python", "brats-evaluate", "brats-parse-metrics"):
        c.require(os.access(env / name, os.X_OK), f"missing MET executable: {name}")
    code = ("import importlib.metadata as m, json; "
            f"print(json.dumps({{p:m.version(p) for p in {tuple(c.MET_VERSIONS)!r}}}))")
    versions = json.loads(c.checked(c.run([str(env / "python"), "-B", "-c", code])))
    c.require(versions == c.MET_VERSIONS, f"MET environment drift: {versions}")
    return versions


def prepare(plan, job):
    import infer

    free = c.check_space(plan)
    sources = provenance.check_provenance(plan)
    versions = metric_environment(plan)
    model_audit = {}
    for model in plan["models"]:
        model_audit[model["run"]] = infer.strict_cpu_model(model)
        print(f"strict CPU checkpoint load passed {model['run']}", flush=True)
        gc.collect()
    manifests = {name: cohort_files(plan, smoke=(name == "smoke")) for name in ("test104", "smoke")}
    c.evidence("prepare_COMPLETE", status="pass", job_id=job, models=model_audit, cohort_sha256=manifests,
               provenance=sources, available_bytes=free, met_versions=versions, **c.identity())


def evaluate_one(plan, job, prepared, model, cohort, refs, target):
    import infer

    target.mkdir(parents=True, exist_ok=False)
    predictions = target / "predictions"
    ids = sorted(refs)
    infer.predict(model, prepared["models"][model["run"]], cohort, predictions, ids, job)
    paths = {path.name.removesuffix(".nii.gz"): path for path in predictions.glob("*.nii.gz")}
    c.require(set(paths) == set(ids), f"prediction coverage drift: {model['run']}")
    prediction_info = {}
    for case, path in paths.items():
        observed = volumes(path, geometry=refs[case], labels=True)
        prediction_info[case] = {"sha256": c.sha(path), "bytes": path.stat().st_size,
                                 "predicted_rc": observed["has_rc"], "reference_rc": refs[case]["has_rc"]}
    pred_manifest = target / "PREDICTIONS.json"
    c.receipt(pred_manifest, case_count=len(ids), files=prediction_info)
    evaluation = target / "evaluation"
    with (target / "met.log").open("x", encoding="utf-8") as stream:
        subprocess.run(["bash", str(c.ROOT / "runtime/run_official_met_eval.sh"), plan["met_environment"],
                        str(predictions), str(cohort / "reference"), str(evaluation), str(len(ids))],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    csv_path = evaluation / "leaderboard_metrics.csv"
    validation = c.read(evaluation / "EVALUATION_VALIDATION.json")
    c.validated_metrics(csv_path, ids)
    c.require(validation["status"] == "pass" and validation["case_count"] == len(ids) and
              validation["metric_column_count"] == 72 and (evaluation / "EVALUATION_COMPLETE.ok").is_file(),
              f"MET completion drift: {model['run']}")
    c.check_sha(csv_path, validation["metrics_csv_sha256"])
    return {"checkpoint_sha256": model["checkpoint_sha256"], "case_count": len(ids),
            "metrics_sha256": c.sha(csv_path), "predictions_sha256": c.sha(pred_manifest)}


def inference_stage(plan, stage, job, deps):
    is_smoke = stage == "smoke"
    if is_smoke:
        prepare_id = deps["prepare"]
    else:
        smoke = c.check_stage("smoke", deps["smoke"])
        prepare_id = smoke["prepare_job_id"]
    prepared = c.check_stage("prepare", prepare_id)
    cohort_name = "smoke" if is_smoke else "test104"
    cohort, refs = check_cohort(cohort_name, prepared["cohort_sha256"][cohort_name])
    c.require(set(refs) == {case["source_case_id"] for case in c.cases(plan, is_smoke)}, "cohort identity drift")
    models = [m for m in plan["models"] if (m["run"] in {"B0_f0", "original_E_f0", "K1_f0"} if is_smoke else m["route"] == stage)]
    result = {}
    for model in models:
        c.check_space(plan)
        dest = c.ROOT / "results" / cohort_name / model["run"]
        result[model["run"]] = evaluate_one(plan, job, prepared, model, cohort, refs, dest)
        gc.collect()
    c.evidence(f"{stage}_COMPLETE", status="pass", job_id=job, prepare_job_id=prepare_id,
               cases_per_checkpoint=len(refs), checkpoints=result, **c.identity())


def main():
    stage, = sys.argv[1:]
    job = os.environ.get("SLURM_JOB_ID")
    try:
        plan = c.plan_check()
        c.require(stage in plan["jobs"], f"unknown stage {stage}")
        job, deps = c.job_binding(stage)
        c.evidence(f"{stage}_STARTED", status="started", job_id=job, **c.identity())
        if stage == "prepare":
            prepare(plan, job)
        elif stage == "aggregate":
            from aggregate import aggregate
            aggregate(plan, job, deps)
        else:
            inference_stage(plan, stage, job, deps)
    except Exception as error:
        c.evidence(f"{stage}_FAILED", status="failed", job_id=job, error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
