"""Reconstruct MET scores from the archived Panoptica instance records."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics as stat
from collections import Counter, defaultdict
from pathlib import Path


BATCH = Path(__file__).resolve().parents[1]
PROJECT = BATCH.parents[3]
RESULTS = BATCH / "comparison/remote_test104"
REGIONS = ("et", "rc", "tc", "wt")
K1_EXP = BATCH.parent / "12_k1245_rc_aware"
SELECTION = K1_EXP / "s2_met_aug_k1_selected103_official_met_20261008_r1"
G2 = PROJECT / "work_space/G2/02_dataset_release/20260919_archived_local_release"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value):
    value = float(value) if value not in ("", None) else math.nan
    return value if math.isfinite(value) else None


def verify_number(expected, value, location):
    observed = finite(value)
    if expected is None or observed is None:
        require(expected is observed, f"{location}: missing-value mismatch")
        return 0.0
    require(math.isclose(expected, observed, rel_tol=5e-13, abs_tol=5e-13),
            f"{location}: expected {expected!r}, found {observed!r}")
    return abs(expected - observed)


def f1(tp, fp, fn, empty):
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else empty


def region_scores(region):
    lesions = region["reference_instances"]
    total_ref, total_pred = region["n_ref_instances"], region["n_pred_instances"]
    tp = sum(lesion["is_matched"] for lesion in lesions)
    fp, fn = total_pred - tp, len(lesions) - tp
    require(total_ref == len(lesions) and (tp, fp, fn) == tuple(region[key] for key in ("tp", "fp", "fn")),
            "inconsistent reference instances and detection counts")
    all_f1 = f1(tp, fp, fn, None)
    verify_number(all_f1, region["rq"], "Panoptica RQ")
    large = [lesion for lesion in lesions if lesion["volume"] >= 27]
    small = [lesion for lesion in lesions if lesion["volume"] < 27]
    large_tp = sum(lesion.get("sq_dsc", 0) >= 0.2 for lesion in large)
    small_tp = sum(lesion.get("sq_dsc", 0) >= 0.2 for lesion in small)
    values = {
        "all_instance_tp": tp, "all_instance_fp": fp, "all_instance_fn": fn,
        "all_instance_f1": all_f1,
        "large_instance_tp": large_tp, "large_instance_fp": fp, "large_instance_fn": len(large) - large_tp,
        "large_instance_f1": f1(large_tp, fp, len(large) - large_tp, 0),
        "small_instance_tp": small_tp if small else None,
        "small_instance_fp": fp if small else None,
        "small_instance_fn": len(small) - small_tp if small else None,
        "small_instance_f1": f1(small_tp, fp, len(small) - small_tp, 0) if small else None,
    }
    for metric, penalty in (("dsc", 0), ("hd95", 373), ("nsd", 0)):
        samples = [lesion.get(f"sq_{metric}", penalty) for lesion in large] + [penalty] * fp
        require(all(math.isfinite(value) for value in samples), "nonfinite matched lesion metric")
        values[f"lesionwise_{metric}_mean"] = stat.fmean(samples) if large else None
        values[f"lesionwise_{metric}_std"] = stat.pstdev(samples) if large else None
    return values


def exact_cases(entries, field, expected):
    keys = [row[field] for row in entries]
    require(len(keys) == len(expected) and set(keys) == set(expected), f"case identity mismatch in {field}")
    return dict(zip(keys, entries, strict=True))


def reference_volume(affine):
    return abs(sum(affine[0][column] * (affine[1][(column + 1) % 3] * affine[2][(column + 2) % 3] -
                                       affine[1][(column + 2) % 3] * affine[2][(column + 1) % 3])
                   for column in range(3)))


def verify_scoring(plan, cases):
    pulls = sorted((BATCH / "operator").glob("pull_*/PULL_VALIDATION.json"))
    plan_sha = sha(BATCH / "EXECUTION_PLAN.json")
    receipt, = (value for path in pulls if (value := read(path))["plan_sha256"] == plan_sha)
    for name, expected in receipt["files"].items():
        path = RESULTS / name
        require(path.stat().st_size == expected["bytes"] and sha(path) == expected["sha256"],
                f"transfer SHA/size mismatch: {name}")
    manifest = RESULTS / "cohort/test104/SOURCE_FILES.json"
    prepared = read(RESULTS / "evidence/prepare_COMPLETE.json")
    require(sha(manifest) == prepared["cohort_sha256"]["test104"], "cohort marker SHA mismatch")
    cohort = read(manifest)
    references = cohort["references"]
    require(set(references) == set(cases), "reference cohort mismatch")
    voxel_mm3 = {case: reference_volume(ref["affine"]) for case, ref in references.items()}
    filenames = {case + ".nii.gz" for case in cases}
    suffixes = {case: re.search(r"\d{5}(?:-\d{3})?", case)[0] + ".nii.gz" for case in cases}
    for case, suffix in suffixes.items():
        require([name for name in filenames if name.endswith(suffix)] == [case + ".nii.gz"],
                f"ambiguous evaluator filename suffix: {case}")

    reference_signatures, metrics, raw = {}, {}, {}
    summary_counts = Counter()
    baseline_geometry = set()
    largest_roundoff = 0.0
    for model in plan["models"]:
        run = model["run"]
        folder = RESULTS / "results/test104" / run
        marker = read(RESULTS / f"evidence/{model['route']}_COMPLETE.json")["checkpoints"][run]
        started = read(folder / "INFERENCE_STARTED.json")
        require(started["checkpoint_sha256"] == marker["checkpoint_sha256"] == model["checkpoint_sha256"],
                f"checkpoint SHA mismatch: {run}")
        if model["route"] in ("K1", "original_E"):
            baseline_geometry.add((started["dataset_sha256"], started["plans_sha256"]))
        pred_file = folder / "PREDICTIONS.json"
        require(sha(pred_file) == marker["predictions_sha256"], f"prediction manifest SHA mismatch: {run}")
        predictions = read(pred_file)["files"]
        require(set(predictions) == set(cases), f"prediction cases mismatch: {run}")
        eval_dir = folder / "evaluation"
        evaluation = dict(line.split("=", 1) for line in (eval_dir / "evaluation_contract.txt").read_text().splitlines())
        require(all(evaluation[key] == value for key, value in {"config": "mets", "vol_threshold": "27",
                "overlap_threshold": "0.2", "expected_count": "104",
                "reference_root": f"{plan['remote_root']}/cohort/test104/reference",
                "prediction_root": f"{plan['remote_root']}/results/test104/{run}/predictions"}.items()),
                f"evaluation configuration mismatch: {run}")
        validation = read(eval_dir / "EVALUATION_VALIDATION.json")
        json_file = eval_dir / "panoptica_evaluation_summary.json"
        csv_file = eval_dir / "leaderboard_metrics.csv"
        require(sha(json_file) == validation["summary_json_sha256"] and
                sha(csv_file) == validation["metrics_csv_sha256"] == marker["metrics_sha256"],
                f"evaluation identity mismatch: {run}")
        data = read(json_file)
        require(data["missings"] == [], f"evaluator missing inputs: {run}")
        raw[run] = exact_cases(data["metrics"], "subject_name", filenames)
        csv_rows = rows(csv_file)
        scored = exact_cases(csv_rows[:-3], "subject_id", filenames)
        require([row["subject_id"] for row in csv_rows[-3:]] == ["mean", "std", "median"], "summary rows drift")
        computed = defaultdict(list)
        metrics[run] = {}
        for filename, subject in raw[run].items():
            case = filename.removesuffix(".nii.gz")
            pred = predictions[case]
            rc = subject["rc"]
            require(pred["reference_rc"] == references[case]["has_rc"] == bool(rc["global_bin_volume_ref"]) and
                    pred["predicted_rc"] == bool(rc["global_bin_volume_pred"]), f"RC label identity mismatch: {run}/{case}")
            rebuilt = {}
            for region in REGIONS:
                source = subject[region]
                signature = (source["global_bin_volume_ref"], sorted((lesion["voxel_count"], lesion["volume"])
                             for lesion in source["reference_instances"]))
                require(sum(voxels for voxels, _ in signature[1]) == signature[0] and all(
                    math.isclose(volume, voxels * voxel_mm3[case], abs_tol=1e-7, rel_tol=1e-10) and
                    (volume >= 27) == (voxels * voxel_mm3[case] >= 27) for voxels, volume in signature[1]),
                    f"reference lesion volume mismatch: {run}/{case}/{region}")
                prior = reference_signatures.setdefault((case, region), signature)
                require(signature == prior, f"reference lesion mismatch: {run}/{case}/{region}")
                rebuilt.update({f"{key}_{region}": val for key, val in region_scores(source).items()})
            metrics[run][case] = rebuilt
            require(set(rebuilt) == set(scored[filename]) - {"subject_id"}, "unexpected metric columns")
            for key, value in rebuilt.items():
                largest_roundoff = max(largest_roundoff, verify_number(value, scored[filename][key], (run, case, key)))
                summary_counts["case_metric_values"] += 1
                if value is not None:
                    computed[key].append(value)
        for key in next(iter(metrics[run].values())):
            values = computed[key]
            summaries = [stat.fmean(values) if values else None, stat.stdev(values) if len(values) > 1 else None,
                         stat.median(values) if values else None]
            for value, row in zip(summaries, csv_rows[-3:], strict=True):
                largest_roundoff = max(largest_roundoff, verify_number(value, row[key], (run, row["subject_id"], key)))
                summary_counts["summary_metric_values"] += 1
    require(len(baseline_geometry) == 1, "K1 and original E plans/dataset differ")
    fixed103_files = read(SELECTION / "manifests/INPUT_REFERENCE_SHA256.json")["files"]
    duplicates = {}
    for kind in ("input", "reference"):
        test_shas = {record["sha256"] for path, record in cohort["files"].items() if path.startswith(kind + "/")}
        val_shas = {value for path, value in fixed103_files.items() if f"/{kind}/" in path}
        duplicates[kind] = {"test104_distinct_shas": len(test_shas), "fixed103_distinct_shas": len(val_shas),
                            "cross_cohort_exact_sha_matches": len(test_shas & val_shas)}
    return metrics, raw, {**summary_counts, "transfer_files": len(receipt["files"]), "max_absolute_error": largest_roundoff,
                          "reference_case_region_signatures": len(reference_signatures),
                          "fixed103_test104_compressed_file_sha": duplicates}


def verify_membership(plan, cases):
    mapping_file = G2 / "manifests/nnunet_case_mapping_master.csv"
    require(sha(mapping_file) == plan["master_mapping_sha256"], "master mapping SHA mismatch")
    mapping = {row["nnunet_case_id"]: row for row in rows(mapping_file)}
    groups = {row["patient_group"] for row in cases.values()}
    for case, row in cases.items():
        require(all(mapping[row["nnunet_case_id"]][key] == value for key, value in row.items()) and
                mapping[row["nnunet_case_id"]]["label_source"] == "raw" and
                mapping[row["nnunet_case_id"]]["t2w_status"] == "authentic", f"locked mapping drift: {case}")

    def overlaps(source):
        scans = {row["source_case_id"] for row in source}
        patients = {row["patient_group"] for row in source}
        return {"scans": len(scans), "patients": len(patients), "scan_overlap": len(scans & cases.keys()),
                "patient_overlap": len(patients & groups)}

    split_root = PROJECT / "work_space/S2/02_datasets/undated_fixed_split_contracts/completion_warmstart"
    test_file = split_root / "test_locked.txt"
    require(sha(test_file) == plan["locked_manifest_sha256"] and set(test_file.read_text().split()) ==
            {row["nnunet_case_id"] for row in cases.values()}, "locked split SHA or membership mismatch")
    membership = G2 / "splits/splits_final_train_val_test_membership.csv"
    require(sha(membership) == plan["dataset263_membership_sha256"], "Dataset263 membership SHA mismatch")
    real_members = rows(membership)
    result = {}
    for split in ("train", "val"):
        path = split_root / f"{split}_fixed.txt"
        ids = path.read_text().split()
        require(sha(path) == plan["fixed_split_file_sha256"][path.name] and ids == plan["fixed_splits"][split],
                f"fixed {split} records drift")
        real_ids = {row["nnunet_case_id"] for row in real_members if row["split"] == split}
        require(real_ids == set(plan["realonly_splits"][split]), f"Dataset263 {split} records drift")
        result[f"Dataset264_{split}"] = overlaps([mapping[key] for key in ids])
        result[f"Dataset263_{split}"] = overlaps([mapping[key] for key in real_ids])

    selected_plan = read(SELECTION / "EXECUTION_PLAN.json")["routes"]["K1"]
    selected_file = K1_EXP / "s2_met_aug_k1_175_resume_20261002_r1/evidence/TRAINING_VALIDATION.json"
    selected = read(selected_file)
    best = max(selected["candidate_checkpoints"], key=lambda entry: (entry["ema_fg_dice"], -entry["current_epoch"]))
    k1 = next(model for model in plan["models"] if model["route"] == "K1")
    require(sha(selected_file) == selected_plan["training_validation_sha256"] and
            best["sha256"] == selected_plan["checkpoint_sha256"] == k1["checkpoint_sha256"] and
            best["ema_fg_dice"] == selected_plan["selection_ema_fg_dice"] and
            best["current_epoch"] == selected_plan["selected_epoch"] == 175, "selected checkpoint mismatch")
    fixed103 = rows(SELECTION / "manifests/FIXED103_REAL_T2W_CASES.csv")
    require({row["nnunet_case_id"] for row in fixed103} == set(plan["fixed_splits"]["val"]) and
            all(mapping[row["nnunet_case_id"]]["source_case_id"] == row["source_case_id"] for row in fixed103),
            "selection cohort mismatch")
    result["fixed103_selection"] = overlaps([mapping[row["nnunet_case_id"]] for row in fixed103])
    validation, = selected_file.parents[1].glob("results/K1/Dataset264*/*/fold_0/validation/summary.json")
    validation_rows = read(validation)["metric_per_case"]
    val_ids = set(plan["fixed_splits"]["val"])
    for file_field in ("prediction_file", "reference_file"):
        observed = [Path(row[file_field]).name.removesuffix(".nii.gz") for row in validation_rows]
        require(len(observed) == len(val_ids) and set(observed) == val_ids, f"nnU-Net fixed103 validation drift: {file_field}")
    result["K1_executed_validation"] = overlaps([mapping[key] for key in val_ids])
    result["selected_K1"] = {"epoch": best["current_epoch"], "sha256": best["sha256"],
                             "ema_fg_dice": best["ema_fg_dice"], "candidates": len(selected["candidate_checkpoints"])}
    completion = G2 / "manifests/synthetic_accepted_manifest_run_3104668.csv"
    require(sha(completion) == plan["source_sha256"][plan["completion_accepted_csv"]], "T2W acceptance SHA mismatch")
    donors = rows(completion)
    train_ids = set(plan["fixed_splits"]["train"])
    require(len(donors) == 212 and all(row["source_split"] == "train" and
            row["source_case_id"] == row["label_source_case_id"] == mapping[row["nnunet_case_id"]]["source_case_id"] and
            row["nnunet_case_id"] in train_ids for row in donors), "T2W source split mismatch")
    result["T2W_completion"] = overlaps([mapping[row["nnunet_case_id"]] for row in donors])

    source_check = K1_EXP / ("s2_met_aug_k1245_20260923_r3_fallback/operator/"
                             "k1_resume_source_inspection_20261002_20261002T034139Z/pulled")
    resume = read(selected_file.parents[1] / "EXECUTION_PLAN.json")
    config_file = source_check / "config/K1245_ROUTE_K1.json"
    require(sha(config_file) == resume["source_contract_sha256"]["config/K1245_ROUTE_K1.json"], "K1 route config SHA mismatch")
    target_counts = read(config_file)["empirical"]["target_counts"]
    require(set(target_counts) == train_ids, "K1 empirical target membership mismatch")
    result["K1_empirical_target_counts"] = overlaps([mapping[key] for key in target_counts])

    g1 = PROJECT / "work_space/G1/03_experiments/03_diffusion_training/20260720_v3_multiserver/canonical/splits/current"
    for name, key in (("dataset_membership.csv", "source_case_id"), ("lesions.csv", "patient_id")):
        file = g1 / name
        require(sha(file) == plan["g1_diffusion_membership"][name]["sha256"], f"G1 membership SHA mismatch: {name}")
        source = rows(file)
        result[f"G1_{name}"] = overlaps([{**row, "source_case_id": row[key] if row[key].startswith("BraTS-MET-")
                                          else "BraTS-MET-" + row[key]} for row in source])
        result[f"G1_{name}"]["rows"] = len(source)
    history = PROJECT / "work_space/S2/02_datasets/undated_lesion_pool_table/lesion_pool.csv"
    exposed = [row for row in rows(history) if row["patient_id"] in cases]
    result["historical_label_rows"] = {"scans": len({row["patient_id"] for row in exposed}), "rows": len(exposed),
                                       "by_historical_split": dict(Counter(row["split"] for row in exposed))}
    return result


def quantile(values, probability):
    index = (len(values) - 1) * probability
    lower = int(index)
    return values[lower] + (values[math.ceil(index)] - values[lower]) * (index - lower)


def paired_delta(k1, original, cases):
    buckets = defaultdict(list)
    for case in cases:
        buckets[cases[case]["patient_group"]].append(k1[case] - original[case])
    lists = [buckets[group] for group in sorted(buckets)]
    totals = [(math.fsum(group), len(group)) for group in lists]
    total_sum = math.fsum(total for total, _ in totals)
    total_count = sum(count for _, count in totals)
    rng = random.Random(20261211)
    samples = []
    for _ in range(20000):
        selected = rng.choices(totals, k=len(totals))
        samples.append(math.fsum(total for total, _ in selected) / sum(count for _, count in selected))
    samples.sort()
    leave_one_out = [(total_sum - total) / (total_count - count) for total, count in totals]
    top_total, top_count = max(totals)
    return {"paired_scans": total_count, "patient_groups": len(totals), "delta": total_sum / total_count,
            "bootstrap95": [quantile(samples, p) for p in (0.025, 0.975)],
            "patient_equal_delta": stat.fmean(stat.fmean(group) for group in lists),
            "leave_one_patient_out_range": [min(leave_one_out), max(leave_one_out)],
            "wins_ties_losses": [sum(test(value) for group in lists for value in group) for test in
                                 (lambda x: x > 1e-12, lambda x: abs(x) <= 1e-12, lambda x: x < -1e-12)],
            "largest_patient_net_gain_fraction": top_total / total_sum if total_sum else None,
            "largest_patient_scan_count": top_count if total_sum else None}


def rc_analysis(metrics, raw, cases):
    by_model = {}
    summary = {}
    for run, records in raw.items():
        regions = {key.removesuffix(".nii.gz"): row["rc"] for key, row in records.items()}
        by_model[run] = regions
        tp, fp, fn = (sum(row[key] for row in regions.values()) for key in ("tp", "fp", "fn"))
        positives = {case for case, row in regions.items() if row["global_bin_volume_ref"]}
        values = {key: [row[key] for row in metrics[run].values() if row[key] is not None]
                  for key in ("lesionwise_dsc_mean_rc", "all_instance_f1_rc", "large_instance_f1_rc")}
        summary[run] = {"rc_tp_fp_fn": [tp, fp, fn], "rc_pooled_lesion_f1": f1(tp, fp, fn, None),
                        "positive_only_instance_f1": stat.fmean(metrics[run][case]["all_instance_f1_rc"] for case in positives),
                        "positive_scans_detected": sum(regions[case]["tp"] > 0 for case in positives),
                        "negative_scans_with_rc_prediction": sum(bool(regions[case]["global_bin_volume_pred"])
                                                                 for case in cases if case not in positives),
                        **{key: {"mean": stat.fmean(vals), "n": len(vals)} for key, vals in values.items()}}

    k1, original = by_model["K1_f0"], by_model["original_E_f0"]
    pred_k1, pred_e = (read(RESULTS / "results/test104" / run / "PREDICTIONS.json")["files"]
                       for run in ("K1_f0", "original_E_f0"))
    positive = {case for case in cases if k1[case]["n_ref_instances"]}
    matched = [{case for case in positive if model[case]["tp"]} for model in (k1, original)]
    fp_negative = [{case for case in cases.keys() - positive if model[case]["n_pred_instances"]}
                   for model in (k1, original)]
    matched_signatures = [{case: sorted((lesion["voxel_count"], lesion["volume"])
                                        for lesion in item["reference_instances"] if lesion["is_matched"])
                          for case, item in model.items()} for model in (k1, original)]
    disagree = {"only_k1_detected": len(matched[0] - matched[1]), "only_e_detected": len(matched[1] - matched[0]),
                "both_detected": len(matched[0] & matched[1]), "both_flagged_negative": len(fp_negative[0] & fp_negative[1]),
                "only_k1_flagged_negative": len(fp_negative[0] - fp_negative[1]),
                "only_e_flagged_negative": len(fp_negative[1] - fp_negative[0]),
                "byte_identical_k1_e_predictions": sum(pred_k1[case]["sha256"] == pred_e[case]["sha256"] for case in cases),
                "matched_rc_reference_signature_changes": sum(matched_signatures[0][case] != matched_signatures[1][case]
                                                              for case in cases),
                "rc_positive_patient_groups": len({cases[case]["patient_group"] for case in positive}),
                "rc_positive_scans": len(positive)}
    for run in ("K1_f0", "original_E_f0"):
        summary[run]["mean_matched_rc_lesion_dice"] = stat.fmean(
            lesion["sq_dsc"] for item in by_model[run].values() for lesion in item["reference_instances"] if lesion["is_matched"])
    paired = {}
    for tag, metric, subset in (("rc_dice", "lesionwise_dsc_mean_rc", cases.keys()),
                                ("rc_f1_positive", "all_instance_f1_rc", positive),
                                ("rc_f1_common", "all_instance_f1_rc", cases.keys()),
                                ("et_dice", "lesionwise_dsc_mean_et", cases.keys()),
                                ("tc_dice", "lesionwise_dsc_mean_tc", cases.keys()),
                                ("wt_dice", "lesionwise_dsc_mean_wt", cases.keys())):
        first, second = ({case: metrics[run][case][metric] for case in subset} for run in ("K1_f0", "original_E_f0"))
        usable = {case: cases[case] for case in subset if first[case] is not None and second[case] is not None}
        paired[tag] = paired_delta(first, second, usable)
    return {"models": summary, "rc_detection_disagreement": disagree, "paired_deltas": paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new JSON summary without case IDs")
    args = parser.parse_args()
    plan = read(BATCH / "EXECUTION_PLAN.json")
    cases = {row["source_case_id"]: row for row in plan["cases"]}
    require(len(cases) == 104 and len({row["patient_group"] for row in cases.values()}) == 61, "locked cohort drift")
    membership = verify_membership(plan, cases)
    metrics, raw, verification = verify_scoring(plan, cases)
    output = json.dumps({"membership": membership, "verification": verification, **rc_analysis(metrics, raw, cases)},
                        indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(output + "\n")
    else:
        print(output)


if __name__ == "__main__":
    main()
