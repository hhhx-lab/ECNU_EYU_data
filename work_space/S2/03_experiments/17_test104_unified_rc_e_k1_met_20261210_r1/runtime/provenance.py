"""Check the source identities and patient membership used in the submission."""

import json
from pathlib import Path

import contract as c


def check_members(ids, mapping, locked, locked_groups):
    ids = set(ids)
    c.require(ids.issubset(mapping), "unknown IDs in source membership")
    groups = {mapping[case_id]["patient_group"] for case_id in ids}
    case_overlap = sorted(ids & locked)
    patient_overlap = sorted(groups & locked_groups)
    c.require(not case_overlap and not patient_overlap,
              f"locked cases/patients in source: {case_overlap}, {patient_overlap}")
    return {"case_count": len(ids), "patient_group_count": len(groups), "case_overlap": 0, "patient_overlap": 0}


def check_pool(path, by_case, mapping, locked, locked_groups, fixed_train):
    manifest = c.read(path)
    records_path = path.parent / manifest["records_file"]
    target_path = path.parent / manifest["target_groups_file"]
    c.require(records_path.resolve().is_relative_to(path.parent.resolve()) and
              target_path.resolve().is_relative_to(path.parent.resolve()), "component pool path drift")
    c.check_sha(records_path, manifest["records_sha256"])
    c.check_sha(target_path, manifest["target_groups_sha256"])
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    targets = c.read(target_path)["case_to_patient_group"]
    c.require(len(records) == int(manifest["component_count"]) and records and targets, "component pool count drift")
    for record in records:
        row = by_case[record["source_case_id"]]
        c.require(record["split"] == "train" and row["patient_group"] == record["patient_group"] and
                  row["nnunet_case_id"] in fixed_train, "component donor identity drift")
    c.require(set(targets).issubset(fixed_train) and all(mapping[key]["patient_group"] == value
              for key, value in targets.items()), "component target identity drift")
    donor = check_members((by_case[row["source_case_id"]]["nnunet_case_id"] for row in records),
                          mapping, locked, locked_groups)
    return {"component_records": len(records), "manifest_sha256": c.sha(path), "donor": donor,
            "target": check_members(targets, mapping, locked, locked_groups)}


def check_completion(plan, mapping, by_case, locked, groups):
    raw = Path(plan["completion_raw"])
    generator = Path(plan["completion_generator_root"])
    output = generator / "data/output/run_3104668"
    config = c.read(output / "generation_config.json")
    _, accepted = c.read_csv(plan["completion_accepted_csv"])
    by_scan = {row["source_case_id"]: row for row in accepted}
    c.require(len(accepted) == len(by_scan) == 212, "completion acceptance count drift")
    for scan, row in by_scan.items():
        c.require(row["source_split"] == "train" and row["label_source_case_id"] == scan and
                  row["generation_run_id"] == "run_3104668" and row["accepted_for_training"] == "True" and
                  row["validation_leakage"] == "False" and row["synthetic_raw_id"] == scan and
                  all(row[column] == config[key] for column, key in (("vae_checkpoint", "vae_weights"),
                      ("encdec_checkpoint", "encdec_checkpoint"), ("bbdm_checkpoint", "bbdm_checkpoint"))),
                  "completion generation archive drift")
    _, materialized = c.read_csv(raw / "g2_materialization_manifest.csv")
    splits = {case: name for name, ids in {**plan["fixed_splits"], "test": locked}.items() for case in ids}
    observed = set()
    replaced = set()
    for row in materialized:
        case, scan, modality, split = (row[key] for key in ("nnunet_case_id", "source_case_id", "modality", "split"))
        c.require(mapping[case]["source_case_id"] == scan and splits[case] == split and
                  modality in (*c.MODALITIES, "seg") and (case, modality) not in observed, "Dataset264 source row drift")
        observed.add((case, modality))
        if modality == "t2w" and row["row_type"] == "real_with_completion_t2w":
            expected_source = output / scan / f"{scan}-t2w.nii.gz"
            c.require(split == "train" and scan in by_scan and row["completion_raw_id"] == scan and
                      Path(row["source_path"]).resolve(strict=True) == expected_source.resolve(strict=True) and
                      Path(row["nnunet_target_path"]).resolve(strict=True) == expected_source.resolve(strict=True),
                      "completion T2W source drift")
            replaced.add(scan)
        else:
            expected_source = Path(plan["canonical_data"]) / scan / f"{modality}.nii.gz"
            if modality == "seg" and mapping[case]["label_source"] == "corrected":
                expected_source = Path(plan["remote_project"]) / mapping[case]["seg_source_path"]
            c.require(Path(row["source_path"]).resolve(strict=True) == expected_source.resolve(strict=True) and
                      Path(row["nnunet_target_path"]).resolve(strict=True) == expected_source.resolve(strict=True),
                      "Dataset264 authentic/corrected source drift")
    c.require(len(observed) == len(splits) * 5 and replaced == set(by_scan), "Dataset264 materialization coverage drift")
    train = set(plan["fixed_splits"]["train"])
    replacement_ids = {by_case[scan]["nnunet_case_id"] for scan in replaced}
    c.require(replacement_ids == train - set(plan["realonly_splits"]["train"]), "completion training cases drift")
    generator_csv = generator / "data/data_csv.csv"
    _, rows = c.read_csv(generator_csv)
    c.require(len(rows) == len({row["id"] for row in rows}) == 1030 and
              {row["split"] for row in rows} == {"train", "val", "test"}, "completion generator input cohort drift")
    generator_membership = {}
    for split in ("train", "val", "test"):
        scans = {row["id"] for row in rows if row["split"] == split}
        ids = {by_case[scan]["nnunet_case_id"] for scan in scans}
        c.require(ids == set(plan["realonly_splits"][split]), f"completion generator {split} membership drift")
        if split != "test":
            generator_membership[split] = check_members(ids, mapping, locked, groups)
    train_code = (generator / "finetune_vae.py").read_text()
    endec_code = (generator / "training_endec.py").read_text()
    bbdm_code = (generator / "training_bbdm.py").read_text()
    dataloader_code = (generator / "synthesis/dataloader.py").read_text()
    c.require('load_split_ids(args.data_csv, "train")' in train_code and
              'split="train"' in endec_code and 'split="train"' in bbdm_code and
              'complete_df = complete_df[complete_df["split"] == split]' in dataloader_code,
              "generator training loader no longer enforces train-only split")
    return {"materialization_rows": len(materialized), "corrected_label_cases": sorted(
                row["source_case_id"] for row in materialized if row["modality"] == "seg" and
                mapping[row["nnunet_case_id"]]["label_source"] == "corrected"),
            "T2W_replacements": check_members(replacement_ids, mapping, locked, groups),
            "generator_data_csv_sha256": c.sha(generator_csv), "generator_train_val": generator_membership,
            "generator_train_only_code_sha256": {name: c.sha(generator / name) for name in
                ("finetune_vae.py", "training_endec.py", "training_bbdm.py", "synthesis/dataloader.py")}}


def check_provenance(plan):
    master = Path(plan["mapping_csv"])
    c.check_sha(master, plan["master_mapping_sha256"])
    _, rows = c.read_csv(master)
    mapping = {row["nnunet_case_id"]: row for row in rows}
    by_case = {row["source_case_id"]: row for row in rows}
    c.require(len(mapping) == len(by_case) == len(rows), "ambiguous case mapping")
    locked = {row["nnunet_case_id"] for row in c.cases(plan)}
    groups = {mapping[case_id]["patient_group"] for case_id in locked}
    for case in c.cases(plan):
        row = mapping[case["nnunet_case_id"]]
        c.require(all(row[key] == value for key, value in case.items()) and row["label_source"] == "raw" and
                  row["t2w_status"] == "authentic", "test104 mapping drift")
    fixed = plan["fixed_splits"]
    splits = c.read(Path(plan["completion_raw"]) / "g2_fixed_split.json")
    splits = splits[0] if isinstance(splits, list) else splits
    c.require(set(splits["test"]) == locked and set(plan["realonly_splits"]["test"]) == locked,
              "Dataset263/264 locked membership drift")
    for split, ids in fixed.items():
        c.require(len(ids) == len(set(ids)) and set(splits[split]) == set(ids), "Dataset264 actual split drift")
        for split_dir in (plan["original_e_fixed_split_dir"], plan["k1_fixed_split_dir"]):
            path = Path(split_dir) / f"{split}_fixed.txt"
            observed = path.read_text().split()
            c.require(len(observed) == len(ids) and set(observed) == set(ids), f"actual training list drift: {path}")
    for filename, expected in {**plan["source_sha256"], **plan["p3_markers"]}.items():
        c.check_sha(filename, expected)
    for model in plan["models"]:
        c.check_sha(model["training_marker_path"], model["complete_marker_sha256"])
    _, real_rows = c.read_csv(plan["dataset263_mapping"])
    real = plan["realonly_splits"]
    c.require(len(real_rows) == 1030 and {row["nnunet_case_id"] for row in real_rows} ==
              set(real["train"] + real["val"] + real["test"]) and
              all(row["source_case_id"] == mapping[row["nnunet_case_id"]]["source_case_id"] for row in real_rows),
              "Dataset263 real-only mapping disagrees with G2 crosswalk")
    corrected = {row["nnunet_case_id"] for row in real_rows if row["label_source"] == "corrected"}
    c.require(not corrected & locked and all(mapping[case]["patient_group"] not in groups for case in corrected),
              "corrected training label overlaps test104")
    logs = {}
    for name in ("original_e_log_initial", "original_e_log_continue"):
        path = Path(plan[name])
        text = path.read_text(errors="replace")
        for split in ("train", "val"):
            split_path = str(Path(plan["original_e_fixed_split_dir"]) / f"{split}_fixed.txt")
            c.require(split_path in text, f"original E {split} log identity drift: {path}")
        expected = ("Loading pretrained weights from file  " + plan["dataset263_checkpoint"]
                    if name.endswith("initial") else "Found checkpoint_latest.pth; resuming fixed-split training.")
        c.require(expected in text, f"original E initialization evidence drift: {path}")
        logs[name] = {"path": str(path), "sha256": c.sha(path)}
    completion = check_completion(plan, mapping, by_case, locked, groups)
    donor_pools = {name: check_pool(Path(plan[name]), by_case, mapping, locked, groups, set(fixed["train"]))
                   for name in ("k1_pool", "k1_legacy_pool")}
    return {"fixed_splits": {split: check_members(ids, mapping, locked, groups) for split, ids in fixed.items()},
            "dataset263_splits": {split: check_members(plan["realonly_splits"][split], mapping, locked, groups)
                                  for split in ("train", "val")},
            "g1_diffusion_membership": plan["g1_diffusion_membership"], "k1_donor_pools": donor_pools,
            "original_e_logs": logs, "completion_materialization": completion,
            "p3_marker_count": len(plan["p3_markers"]), "model_marker_count": len(plan["models"])}
