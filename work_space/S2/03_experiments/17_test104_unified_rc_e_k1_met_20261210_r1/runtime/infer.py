"""Strictly load and apply one frozen nnU-Net checkpoint."""

from pathlib import Path
import json

import contract as c
from label_schema import allowed_discrete_labels


def model_files(model):
    root = Path(model["model_root"])
    checkpoint = Path(model["checkpoint_path"])
    c.require(checkpoint.parent == root / f"fold_{model['fold']}", "checkpoint fold path drift")
    if "checkpoint_bytes" in model:
        c.require(checkpoint.stat().st_size == model["checkpoint_bytes"], f"checkpoint size drift: {checkpoint}")
    c.check_sha(checkpoint, model["checkpoint_sha256"])
    return root / "plans.json", root / "dataset.json", checkpoint


def torch_runtime(device):
    import torch

    c.require(torch.__version__ == "2.6.0+cu124", f"unexpected Torch runtime: {torch.__version__}")
    if device == "cuda":
        c.require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one visible CUDA device is required")
        c.require("A100" in torch.cuda.get_device_name(0), "expected an A100 device")
    torch.set_num_threads(1)
    return torch


def strict_cpu_model(model):
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from custom_nnunet.nnUNetTrainerBraTS2026RC_inference import nnUNetTrainerBraTS2026RC as Trainer

    torch = torch_runtime("cpu")
    plans_path, dataset_path, checkpoint = model_files(model)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    c.require(payload["trainer_name"] == model["trainer"] and payload["current_epoch"] == model["checkpoint_epoch"] and
              payload["init_args"]["configuration"] == "3d_fullres", f"checkpoint epoch or trainer drift: {checkpoint}")
    if model["route"] in ("original_E", "K1"):
        # The original evaluation of these checkpoints used metadata embedded in the weights.
        snapshot = c.ROOT / "models" / model["run"]
        fold = snapshot / f"fold_{model['fold']}"
        fold.mkdir(parents=True, exist_ok=False)
        (fold / checkpoint.name).symlink_to(checkpoint)
        for name, key in (("plans.json", "plans"), ("dataset.json", "dataset_json")):
            with (snapshot / name).open("x", encoding="utf-8") as stream:
                json.dump(payload["init_args"][key], stream, sort_keys=True, allow_nan=False)
        plans_path, dataset_path = snapshot / "plans.json", snapshot / "dataset.json"
    dataset = c.read(dataset_path)
    channel_names = dataset["channel_names"]
    names = [str(channel_names[str(i)]).lower() for i in range(len(c.MODALITIES))]
    c.require(len(channel_names) == 4 and names == list(c.MODALITIES), f"invalid channel order in {dataset_path}: {names}")
    c.require(dataset["file_ending"] == ".nii.gz" and allowed_discrete_labels(dataset["labels"]) == set(range(5)),
              f"invalid dataset labels in {dataset_path}")
    plans = PlansManager(c.read(plans_path))
    configuration = plans.get_configuration("3d_fullres")
    checkpoint_plans = PlansManager(payload["init_args"]["plans"])
    checkpoint_config = checkpoint_plans.get_configuration("3d_fullres")
    c.require(configuration.configuration == checkpoint_config.configuration, f"model plans drift: {checkpoint}")
    for key in ("channel_names", "labels", "regions_class_order", "file_ending"):
        c.require(dataset.get(key) == payload["init_args"]["dataset_json"].get(key), f"checkpoint metadata drift: {key}")
    weights = payload["network_weights"]
    network = Trainer.build_network_architecture(plans, configuration, 4,
                                                 plans.get_label_manager(dataset).num_segmentation_heads, False)
    network.load_state_dict(weights, strict=True)
    c.require(all(bool(torch.isfinite(value).all()) for value in weights.values()), f"nonfinite weights: {checkpoint}")
    return {"model_root": str(plans_path.parent), "checkpoint_sha256": model["checkpoint_sha256"], "plans_sha256": c.sha(plans_path),
            "dataset_sha256": c.sha(dataset_path), "trainer": model["trainer"], "epoch": model["checkpoint_epoch"]}


def predict(model, audit, cohort, output, requested, job_id):
    import nnunetv2.inference.predict_from_raw_data as api
    from custom_nnunet.nnUNetTrainerBraTS2026RC_inference import nnUNetTrainerBraTS2026RC as Trainer

    torch = torch_runtime("cuda")
    plans_path, dataset_path, checkpoint = model_files(model)
    if model["route"] in ("original_E", "K1"):
        root = c.ROOT / "models" / model["run"]
        plans_path, dataset_path = root / "plans.json", root / "dataset.json"
        c.require((root / f"fold_{model['fold']}" / checkpoint.name).resolve(strict=True) == checkpoint.resolve(strict=True),
                  "baseline checkpoint link drift")
    c.require(audit["model_root"] == str(plans_path.parent), "model folder identity drift")
    c.check_sha(plans_path, audit["plans_sha256"])
    c.check_sha(dataset_path, audit["dataset_sha256"])
    c.require(audit["checkpoint_sha256"] == model["checkpoint_sha256"], "checkpoint preflight identity drift")

    def find_trainer(name):
        c.require(name == model["trainer"], f"unexpected trainer {name}")
        return Trainer

    api.recursive_find_trainer_class_by_name = find_trainer
    predictor = api.nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                    perform_everything_on_device=True, device=torch.device("cuda", 0),
                                    verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(plans_path.parent), use_folds=(model["fold"],),
                                                    checkpoint_name=checkpoint.name)
    predictor.network.load_state_dict(predictor.list_of_parameters[0], strict=True)
    output.mkdir(exist_ok=False)
    c.receipt(output.parent / "INFERENCE_STARTED.json", job_id=job_id, model=model["run"],
              device=torch.cuda.get_device_name(0), case_count=len(requested), **audit)
    reader = predictor.plans_manager.image_reader_writer_class()
    for count, case in enumerate(requested, 1):
        inputs = [str(cohort / "input" / f"{case}_{index:04d}.nii.gz") for index in range(4)]
        image, properties = reader.read_images(inputs)
        predictor.predict_single_npy_array(image, properties, output_file_truncated=str(output / case),
                                           save_or_return_probabilities=False)
        print(f"{model['run']} {count}/{len(requested)} {case}", flush=True)
