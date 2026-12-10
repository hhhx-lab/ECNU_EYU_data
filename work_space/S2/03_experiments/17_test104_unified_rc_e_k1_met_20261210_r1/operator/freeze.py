"""Build the test104 Slurm package from the archived model and split evidence."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[3]
sys.path.insert(0, str(ROOT / "runtime"))
import contract as c

REMOTE = Path("/public/home/zqchen/projects/ECNU_EYU_data")
S2 = REMOTE / "work_space/S2"
EVAL = S2 / "results/experimental_unvalidated"
REMOTE_ROOT = EVAL / ("s2_" + ROOT.name.split("_", 1)[1])
EXPERIMENTS = ROOT.parent
R9 = EXPERIMENTS / "16_rc_five_route_fixed103_met_20261202_r9_label_schema_fix"
R9_AUDIT = R9 / "comparison/source_audit_20261208T103447Z/REMOTE_SOURCE_AUDIT.json"
G2 = PROJECT / "work_space/G2/02_dataset_release/20260919_archived_local_release"
SPLIT = PROJECT / "work_space/S2/02_datasets/undated_fixed_split_contracts/completion_warmstart"
G1 = PROJECT / "work_space/G1/03_experiments/03_diffusion_training/20260720_v3_multiserver/canonical/splits/current"
K1 = EXPERIMENTS / "12_k1245_rc_aware/s2_met_aug_k1_selected103_official_met_20261008_r1"
LOCKED_SHA = "d763fb4d1eb798a46670079a0e148ba5ce0e0cc15de174f93effb1c741cb114b"
MAPPING_SHA = "b1ff36ea927a3d5c8d4aa976ce5533d320e16c7801a9a30db22e8ecbb6d64672"
E_SHA = "4e5ff8d4a29fc498e4d91f9b0a71c34b818da6cd07d359ccabcc72dcb49e4267"
BASE_263_SHA = "bec0beead1b6ab6beda5e10c9c92e192af833fa82f794277d50f81d277a922a1"
ENV = Path("/public/home/zqchen/.conda/envs")


def frozen_inputs():
    mapping_path = G2 / "manifests/nnunet_case_mapping_master.csv"
    c.check_sha(SPLIT / "test_locked.txt", LOCKED_SHA)
    c.check_sha(mapping_path, MAPPING_SHA)
    _, rows = c.read_csv(mapping_path)
    mapping = {row["nnunet_case_id"]: row for row in rows}
    locked_ids = (SPLIT / "test_locked.txt").read_text().split()
    locked = [mapping[i] for i in locked_ids]
    c.require(len(locked) == len(set(locked_ids)) == 104, "locked case count drift")
    c.require(all(row["t2w_status"] == "authentic" and row["label_source"] == "raw" and
                  all(row[f"{mod}_source_path"] for mod in (*c.MODALITIES, "seg")) for row in locked),
              "test104 must use authentic four-modality data and raw labels")
    group_set = {row["patient_group"] for row in locked}
    c.require(len(group_set) == 61, "locked group count drift")
    fixed = {split: (SPLIT / f"{split}_fixed.txt").read_text().split() for split in ("train", "val")}
    c.require([len(fixed[k]) for k in ("train", "val")] == [1035, 103], "fixed split count drift")
    cohort = lambda row: {key: row[key] for key in ("nnunet_case_id", "source_case_id", "patient_group")}
    for ids in fixed.values():
        c.require(len(ids) == len(set(ids)) and not {mapping[i]["patient_group"] for i in ids} & group_set,
                  "locked patients in fixed training/validation")
    real_membership = G2 / "splits/splits_final_train_val_test_membership.csv"
    _, real_rows = c.read_csv(real_membership)
    real = {split: [row["nnunet_case_id"] for row in real_rows if row["split"] == split]
            for split in ("train", "val", "test")}
    c.require([len(real[k]) for k in real] == [823, 103, 104] and set(real["test"]) == set(locked_ids),
              "Dataset263 real-only cohort drift")
    for split in ("train", "val"):
        c.require(set(real[split]).issubset(fixed[split]) and
                  not {mapping[i]["patient_group"] for i in real[split]} & group_set,
                  f"Dataset263 {split} overlaps test104")
    legacy_eval = EXPERIMENTS / "01_baselines_and_original_e/s2_eval_results/nnunet_to_source_id.tsv"
    legacy_ids = {line.split()[0]: line.split()[1] for line in legacy_eval.read_text().splitlines() if line.strip()}
    c.require(legacy_ids == {i: mapping[i]["source_case_id"] for i in real["train"] + real["val"]},
              "Dataset263 actual evaluation crosswalk disagrees with G2 real-only membership")
    g1_rows = {}
    for name, scan_key in (("dataset_membership.csv", "source_case_id"), ("lesions.csv", "patient_id")):
        path = G1 / name
        _, records = c.read_csv(path)
        c.require(records and {row["split"] for row in records} == {"train", "val"} and
                  not {row["patient_group"] for row in records} & group_set, f"G1 {name} overlaps test104")
        source_ids = {row["source_case_id"] for row in locked}
        scans = {row[scan_key] if row[scan_key].startswith("BraTS-MET-") else "BraTS-MET-" + row[scan_key]
                 for row in records}
        c.require(not scans & source_ids, f"G1 {name} includes a locked scan")
        g1_rows[name] = {"sha256": c.sha(path), "rows": len(records), "case_overlap": 0, "patient_overlap": 0}
    historical = c.read(R9 / "EXECUTION_PLAN.json")
    smoke_cohort = R9 / historical["case_contract"]["manifest"]
    _, trial = c.read_csv(smoke_cohort)
    _, fixed103_metrics = c.read_csv(R9 / "baselines/K1/leaderboard_metrics.csv")
    by_case = {row["subject_id"].removesuffix(".nii.gz"): row for row in fixed103_metrics[:-3]}
    positive, negative = [], []
    for row in trial:
        scan = row["source_case_id"]
        metrics = by_case[scan]
        rc_lesions = sum(float(metrics[f"all_instance_{field}_rc"] or "0") for field in ("tp", "fn"))
        (positive if rc_lesions > 0 else negative).append(row)
    smoke = [cohort(mapping[group[0]["nnunet_case_id"]]) for group in (positive, negative)]
    c.require(not {row["patient_group"] for row in smoke} & group_set, "smoke touches test104 patients")
    return {
        "cases": [cohort(row) for row in locked], "smoke_cases": smoke,
        "fixed_splits": fixed, "realonly_splits": real,
        "locked_manifest_sha256": LOCKED_SHA, "master_mapping_sha256": MAPPING_SHA,
        "dataset263_membership_sha256": c.sha(real_membership), "dataset263_crosswalk_sha256": c.sha(legacy_eval),
        "g1_diffusion_membership": g1_rows,
        "fixed_split_file_sha256": {f"{split}_fixed.txt": c.sha(SPLIT / f"{split}_fixed.txt") for split in fixed},
        "smoke_case_source": historical["case_contract"]["source_root"],
        "smoke_input_reference_sha256": {
            str(path): digest for path, digest in c.read(R9 / historical["case_contract"]["input_sha_manifest"])["files"].items()
            if any(row["source_case_id"] in Path(path).name for row in smoke)
        },
    }


def models_and_sources():
    old = c.read(R9 / "EXECUTION_PLAN.json")
    audit = c.read(R9_AUDIT)
    c.require(audit["audit_status"] == "pass" and audit["locked_manifest_sha256"] == LOCKED_SHA and
              audit["mapping_sha256"] == MAPPING_SHA and len(audit["rc_runs"]) == 25 and
              audit["locked_exact_overlap_total"] == audit["locked_patient_group_overlap_total"] == 0,
              "RC previous fold source audit drift")
    e_trainer = "nnUNetTrainerBraTS2026RCFocalCompletionFineTune"
    completion = S2 / "data/ecnu_completion_emergency"
    data_dir = "Dataset264_BraTS2026_MET_Completion"
    raw = completion / "nnUNet_raw" / data_dir
    g1 = REMOTE / "work_space/G1/code/brats2025-latent-ensemble-synthesis-main-v3"
    g2_manifests = REMOTE / "work_space/G2/results/manifests"
    e_model = completion / "nnUNet_results" / data_dir / f"{e_trainer}__nnUNetPlans__3d_fullres"
    k = c.read(K1 / "EXECUTION_PLAN.json")["routes"]["K1"]
    k_checkpoint = Path(k["checkpoint"])
    fixv3 = S2 / "experimental_unvalidated/s2_met_aug_fix_v3_full200_20260810_r1"
    k_source = S2 / "experimental_unvalidated/s2_met_aug_k1245_20260929_k1_175_r3"
    e_completion = e_model / "fold_0/S2_ABLATION_COMPLETE.ok"
    k_completion = Path(k["training_root"]) / "evidence/TRAINING_VALIDATION.json"
    models = old["models"] + [
        {"route": "original_E", "run": "original_E_f0", "fold": 0, "checkpoint_epoch": 200,
         "trainer": e_trainer, "training_job_id": "3141629", "model_root": str(e_model),
         "training_marker_path": str(e_completion),
         "complete_marker_sha256": "2ff504c9d6ed05830bc0b81925765b5f4c52c556c700f0050557518fe69cd4b9",
         "checkpoint_path": str(e_model / "fold_0/checkpoint_final.pth"), "checkpoint_sha256": E_SHA,
         "checkpoint_bytes": 249830064},
        {"route": "K1", "run": "K1_f0", "fold": 0, "checkpoint_epoch": k["selected_epoch"],
         "trainer": k_checkpoint.parents[1].name.split("__", 1)[0], "training_job_id": k["training_job_id"],
         "training_marker_path": str(k_completion), "complete_marker_sha256": k["training_validation_sha256"],
         "model_root": str(k_checkpoint.parents[1]), "checkpoint_path": str(k_checkpoint),
         "checkpoint_sha256": k["checkpoint_sha256"]},
    ]
    known_files = {
        str(Path(audit["rc_root"]) / "MANIFEST.sha256"): audit["rc_manifest_package_sha256"],
        str(Path(audit["rc_root"]) / "RUN.json"): audit["rc_run_json_sha256"],
        str(Path(audit["rc_root"]) / "evidence/RC_CASE_LISTS.json"): audit["rc_case_lists_sha256"],
        str(Path(audit["p3_root"]) / "MANIFEST.sha256"): audit["p3_manifest_sha256"],
        str(Path(audit["p3_root"]) / "RUN.json"): audit["p3_run_json_sha256"],
        str(Path(audit["dataset_root"]) / "Dataset265_BraTS2026_MET_QCed/splits_final.json"): audit["split_sha256"]["Dataset265"],
        str(Path(audit["dataset_root"]) / "Dataset268_BraTS2026_MET_QCed_Regions/splits_final.json"): audit["split_sha256"]["Dataset268"],
        str(S2 / "results/checkpoint_final.pth"): BASE_263_SHA,
        str(raw / "g2_fixed_split.json"): "228ac89a1be0861d0fb21191d2a7f3342f8965fe2a0558bd1d66c679dda3b6b4",
        str(raw / "splits_final.json"): "5093d353f75d0829043c7bff433f5b9ec77f9322b0781074743e70d80ee1260c",
        str(raw / "g2_materialization_manifest.csv"): "fa45db2e3abf68bcaaecfcfa8c6476d2ce199e6fa975703279b9f35ee7992e74",
        str(g2_manifests / "nnunet_case_mapping_realonly.csv"): "66fbddaa7dcce5ba4a5106c178bfb737cdf8af66be42ce179174809b6e601e54",
        str(g2_manifests / "synthetic_accepted_manifest_run_3104668.csv"): "5828de01a2ff2576aecded5c322fb86bcd78cc927c066b89bbd50158aef97528",
        str(g1 / "training/vae_finetuned/run_3034060/finetune_config.json"): "655ae5e2170a4173d0effdf4dc4d2ea7a4d5da6954726f63940e66771b5ff2dc",
        str(g1 / "training/endec/endec_3056244/training_run.json"): "c9582c0f82537352c6293787aaf2569dbd9532d193bf208da1e16b0c761aae58",
        str(g1 / "training/bbdm/bbdm_3056245/training_run.json"): "fe6b07a8dcf61ae1d95c9e51754d8351bc23455f4313e74817fd786da853709f",
        str(g1 / "data/output/run_3104668/generation_config.json"): "482b00d5140e1dae931b1acb0bad500546fe2d28224d76fa3a22ef6ec37854e9",
        str(g1 / "finetune_vae.py"): "acc6f76b556dc84ab00abe64f1d5a7fc12b2c489a9e8dcc3e748cef3f7501f35",
        str(g1 / "training_endec.py"): "af0d1cbb643d178d0074a84ac152e4f9f1fa8f79b5ca354a1fd0c252d48e5644",
        str(g1 / "training_bbdm.py"): "3805f4c9571c2233f13ed7c3b8cc168645ad51a8a2e0e2a45f229e1e89fbbb77",
        str(g1 / "synthesis/dataloader.py"): "6689cc5b42dc8ea93d092ef68eede58634bc4f41299c3182d33ecfb7920cd904",
        str(g1 / "data/data_csv.csv"): "0d1765e12cdad7d8a5df57a5d2c46c79414ed99a2015a4d8fed57cd4c4fc836b",
        str(g1 / "data/g1_split_membership.csv"): "f6e0aa62290fe378a9b2be8b312a3ea2e39594e2d6badc978cbaa3c0cfe81f5a",
        str(g1 / "data/g1_v3_dataset_validation.json"): "c320fc4b49d436f8dc2073e32c9a8f8d47471cd0f657a6a6f39260b7eb4b5156",
        str(g1 / "data/g1_v3_data_adoption.json"): "b2b232fddb2275e10e35fb6cd710496f6f1701af77894ba597e879e2a8d1a7b6",
        str(S2 / "logs/s2_small_ablation_s2_ablation_focal_r4_3128522.out"): "f108662b5c009682e0e12fc3bbf855ff890fe58d597433b94dc3ea622ba06019",
        str(S2 / "logs/s2_small_ablation_s2_focal_continue_3141629.out"): "43f15ff467574b023f0937dc0da623431344cf67afcdf1e08688787b9f63cec2",
        str(fixv3 / "frozen/original_e/checkpoint_final.pth"): E_SHA,
        str(fixv3 / "data/nnUNet_preprocessed" / data_dir / "splits_final.json"): "5093d353f75d0829043c7bff433f5b9ec77f9322b0781074743e70d80ee1260c",
        str(k_source / "K1245_K1_175_EXECUTION_PLAN_20260929_R3.json"): "94b5f324c6b268d384700e3a809fe78d8a259b0feb6d2508ca990381ea8bf3bc",
        str(k_source / "pools/rc27/component_manifest.json"): "4bef77f255a1a5fa2ba65fa22b58c84191634859b4040eacf99e13f99059c35c",
        str(fixv3 / "route_rebuild_20260812_r1/component_pool/component_manifest.json"): "88b1ce12d2fa914a2ef5d47740e10480361f7f5ce5c5d162dbf04d04832cb204",
        str(fixv3 / "frozen/g1/checkpoint_selection.json"): "85574c51c4f77ea14e18507aab93f6fea86cf4b8ab0a0c407b0e3ec97e18b209",
        str(fixv3 / "frozen/g1/g2_diffusion_qc_gate.json"): "3103a3057132b9166a398ff2f10aefee77c957e142563c3b7f93e3898718f408",
    }
    return {
        "models": models, "source_sha256": known_files,
        "rc_audit_sha256": c.sha(R9_AUDIT), "rc_plan_sha256": c.sha(R9 / "EXECUTION_PLAN.json"),
        "p3_markers": {str(Path(audit["p3_root"]) / "evidence" / f"RUN_{row['run']}_COMPLETE.json"): row["marker_sha256"]
                       for row in audit["p3_m_folds"].values()},
        "completion_raw": str(raw),
        "completion_accepted_csv": str(g2_manifests / "synthetic_accepted_manifest_run_3104668.csv"),
        "completion_generator_root": str(g1),
        "dataset263_mapping": str(g2_manifests / "nnunet_case_mapping_realonly.csv"),
        "dataset263_checkpoint": str(S2 / "results/checkpoint_final.pth"),
        "original_e_fixed_split_dir": str(S2 / "BraTS2026_S2_RC_v1.0/repository/data/splits/completion_warmstart"),
        "k1_fixed_split_dir": str(fixv3 / "inputs/splits"),
        "k1_pool": str(k_source / "pools/rc27/component_manifest.json"),
        "k1_legacy_pool": str(fixv3 / "route_rebuild_20260812_r1/component_pool/component_manifest.json"),
        "mapping_csv": str(g2_manifests / "nnunet_case_mapping_master.csv"),
        "remote_project": str(REMOTE),
        "original_e_log_initial": str(S2 / "logs/s2_small_ablation_s2_ablation_focal_r4_3128522.out"),
        "original_e_log_continue": str(S2 / "logs/s2_small_ablation_s2_focal_continue_3141629.out"),
        "canonical_data": "/public/home/zqchen/data",
    }


def freeze():
    c.require(not any((ROOT / name).exists() for name in ("EXECUTION_PLAN.json", "STATIC_SHA256.json")),
              "attempt is already frozen")
    inputs = frozen_inputs()
    sources = models_and_sources()
    jobs = {
        "prepare": {"partition": "cpu_192G", "cpus": 4, "memory_gib": 48, "walltime": "02:00:00", "gpu": 0, "deps": []},
        "smoke": {"partition": "a100", "cpus": 4, "memory_gib": 64, "walltime": "01:00:00", "gpu": 1, "deps": ["prepare"]},
    }
    for route in c.ROUTES:
        jobs[route] = {"partition": "a100", "cpus": 4, "memory_gib": 64,
                       "walltime": "08:00:00" if route in c.ROUTES[:5] else "03:00:00",
                       "gpu": 1, "deps": ["smoke"]}
    jobs["aggregate"] = {"partition": "cpu_192G", "cpus": 2, "memory_gib": 8,
                         "walltime": "00:30:00", "gpu": 0, "deps": list(c.ROUTES)}
    legacy_files = []
    for name in ("run_official_met_eval.sh", "metric_validation.py", "label_schema.py",
                 "custom_nnunet/nnUNetTrainerBraTS2026RC_inference.py", "custom_nnunet/__init__.py"):
        original = R9 / "runtime" / name
        expected = c.read(R9 / "STATIC_SHA256.json")["files"]["runtime/" + name]
        c.check_sha(original, expected)
        legacy_files.append((original, ROOT / "runtime" / name))
    for src, dst in legacy_files:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as stream:
            stream.write(src.read_bytes())
    c.receipt(ROOT / "EXECUTION_PLAN.json", remote_root=str(REMOTE_ROOT),
              project_git_head=subprocess.check_output(["/opt/homebrew/bin/git", "rev-parse", "HEAD"],
                                                       text=True, cwd=PROJECT).strip(),
              human_plan_sha256=c.sha(ROOT / "PLAN.md"), minimum_free_bytes=80 * 2**30,
              jobs=jobs, inference_environment=str(ENV / "segmamba"), met_environment=str(ENV / "brats_eval"),
              inference_distributions={"torch": "2.6.0", "nnunetv2": "2.8.0", "nibabel": "5.4.2", "numpy": "1.26.4"},
              **inputs, **sources)
    files = [ROOT / "PLAN.md", ROOT / "EXECUTION_PLAN.json", ROOT / "slurm/test104.slurm"]
    files.extend(p for p in (ROOT / "runtime").rglob("*") if p.is_file() and p.suffix in (".py", ".sh"))
    c.receipt(ROOT / "STATIC_SHA256.json", files={str(path.relative_to(ROOT)): c.sha(path) for path in sorted(files)})


if __name__ == "__main__":
    freeze()
