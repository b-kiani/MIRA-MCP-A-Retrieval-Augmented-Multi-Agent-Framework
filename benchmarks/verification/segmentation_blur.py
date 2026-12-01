"""Measure paired 3D segmentation degradation under frozen in-plane blur levels."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import pandas as pd
import torch


BASE = Path(__file__).resolve().parent
SIGMAS = (0.0, 0.75, 1.5, 3.0)
SEED = 20261201
BOOTSTRAPS = 2000
DATASETS = ("msd_spleen", "warsaw", "lits")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def source_config(root, task, lib, warsaw_data):
    if task == "warsaw":
        from run_mira_warsaw import DEFAULT_DATASET, discover

        run = root / "mira-warsaw-full"
        split = pd.read_csv(run / "splits.csv", dtype=str)
        if not split.case_id.is_unique or not split.groupby("patient_id").split.nunique().eq(1).all():
            raise ValueError("The original Warsaw patient split is invalid")
        test = split[split.split.eq("test")]
        scans = discover((warsaw_data or DEFAULT_DATASET).resolve())
        cases = test.merge(scans, on=["case_id", "patient_id"], validate="one_to_one")
        if len(cases) != len(test):
            raise ValueError("Warsaw test exams are missing from the local dataset")
        return run, cases, run / "test_per_case.csv", lib.load_brats, "warsaw_postop__unet2d", 4

    if task == "lits":
        from run_mira_lits import load_lits

        run = root / "mira-lits" / "full"
        results = run / "seg" / "lits_test_per_case.csv"
        model_name = "lits__unet2d"
    else:
        run = root / "mira-spleen" / "full"
        results = run / "spleen_test_per_case.csv"
        model_name = "msd_spleen__unet2d"
        load_lits = lib.load_lits
    all_cases = pd.DataFrame(read_json(run / "run_config.json")["cases"])
    if not all_cases.case_id.is_unique:
        raise ValueError(f"Duplicate original {task} case IDs")
    return run, all_cases[all_cases.split.eq("test")], results, load_lits, model_name, 1


def volume_overlap(model, image, mask, sigma, batch):
    intersection = predicted = actual = 0
    with torch.inference_mode():
        for first in range(0, image.shape[-1], batch):
            data = np.ascontiguousarray(np.moveaxis(image[..., first:first + batch], -1, 0))
            expected = np.moveaxis(mask[..., first:first + batch], -1, 0) != 0
            if sigma:
                if np.shares_memory(data, image):
                    data = data.copy()
                for frame in data:
                    for channel in frame:
                        cv2.GaussianBlur(channel, (0, 0), sigma, dst=channel, borderType=cv2.BORDER_REFLECT_101)
            tensor = torch.from_numpy(data).float().to("cuda")
            logits = model(tensor)
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("Segmentation stress inference produced non-finite logits")
            prediction = torch.sigmoid(logits).ge(0.5).cpu().numpy()[:, 0]
            intersection += int(np.count_nonzero(prediction & expected))
            predicted += int(np.count_nonzero(prediction))
            actual += int(np.count_nonzero(expected))
    summed = predicted + actual
    return {
        "dice_3d": 2 * intersection / summed if summed else 1.0,
        "iou_3d": intersection / (summed - intersection) if summed else 1.0,
        "ground_truth_voxels": actual,
        "prediction_voxels": predicted,
    }


def score_cohort(lib, task, config, output, smoke):
    run, cases, results, load, name, channels = config
    metadata = read_json(run / "run_config.json")
    identity = metadata["configuration" if task == "warsaw" else "config"]
    checkpoint = run / "checkpoints" / f"{name}.pt"
    original = pd.read_csv(results, dtype={"case_id": str, "patient_id": str}).set_index("case_id")
    if not original.index.is_unique or set(original.index) != set(cases.case_id):
        raise ValueError(f"{task} saved scores differ from the original holdout")
    if task == "warsaw" and not all(original.loc[row.case_id, "patient_id"] == row.patient_id
                                    for row in cases.itertuples()):
        raise ValueError("Warsaw patient IDs differ from the original scores")
    model = lib.unet(channels, identity["seg_base"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to("cuda").eval()
    batch = metadata["inference_batch"] if task == "warsaw" else identity["seg_batch"]
    if smoke:
        cases = cases.iloc[:1]
    with checkpoint.open("rb") as handle:
        fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
    point_file = output / f"{task}_cases.csv"
    config_file = output / f"{task}_identity.json"
    frozen = {"checkpoint_sha256": fingerprint, "case_ids": sorted(cases.case_id), "batch": batch, "sigmas": list(SIGMAS)}
    if config_file.exists() and read_json(config_file) != frozen:
        raise ValueError(f"Existing {task} output describes a different run")
    atomic_json(config_file, frozen)
    records = pd.read_csv(point_file, dtype={"case_id": str, "unit_id": str}).to_dict("records") if point_file.exists() else []
    completed = {record["case_id"] for record in records}
    if not completed <= set(cases.case_id):
        raise ValueError(f"Unexpected case in resumable {task} scores")
    for index, row in enumerate(cases.to_dict("records"), 1):
        case = row["case_id"]
        if case in completed:
            continue
        image, mask, _ = load(row)
        stored_dice = original.loc[case, "dice_3d"]
        case_records = []
        for level, sigma in enumerate(SIGMAS):
            values = volume_overlap(model, image, mask, sigma, batch)
            if level == 0 and (abs(values["dice_3d"] - stored_dice) > 0.002 or
                               values["ground_truth_voxels"] != original.loc[case, "gt_voxels"]):
                raise RuntimeError(f"{task} clean case {case} differs from the archived prediction or reference mask")
            case_records.append({"dataset": task, "case_id": case, "unit_id": row.get("patient_id", case),
                                 "level": level, "sigma_pixels": sigma, "archived_clean_dice": stored_dice, **values})
        records.extend(case_records)
        pending = point_file.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(pending, index=False)
        pending.replace(point_file)
        print(f"{task} scored {index}/{len(cases)} with {len(SIGMAS)} blur settings", flush=True)
        del image, mask
    del model
    torch.cuda.empty_cache()
    return pd.DataFrame(records)


def summarize(test, task):
    if test.duplicated(["case_id", "level"]).any() or not test.groupby("case_id")["level"].nunique().eq(len(SIGMAS)).all():
        raise ValueError(f"Incomplete or repeated stress-test case levels for {task}")
    unit = test.groupby(["unit_id", "level"])[["dice_3d", "iou_3d"]].mean().unstack("level")
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(unit), size=(BOOTSTRAPS, len(unit)))
    records = []
    for level, sigma in enumerate(SIGMAS):
        dice = unit["dice_3d"][level].to_numpy()
        delta = dice - unit["dice_3d"][0].to_numpy()
        lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        record = {"dataset": task, "unit": "patient" if task == "warsaw" else "case", "n": len(unit),
                  "level": level, "sigma_pixels": sigma, "dice_3d": float(dice.mean()),
                  "iou_3d": float(unit["iou_3d"][level].mean()), "dice_change": float(delta.mean()),
                  "change_ci95_low": float(lo), "change_ci95_high": float(hi)}
        print(f"{task} blur level={level} n={record['n']} Dice={record['dice_3d']:.4f} "
              f"change={record['dice_change']:+.4f}", flush=True)
        records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=BASE.parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warsaw-data", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.input_root.resolve()
    lib_dir = root / "mira-local-run"
    if not (lib_dir / "mira_rev_lib.py").is_file():
        lib_dir = BASE.parent.parent
    sys.path[:0] = [str(lib_dir), str(root), str(BASE.parent)]
    import mira_rev_lib as lib

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("The Radeon ROCm environment from the benchmark is required")
    torch.backends.cudnn.enabled = False
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tasks = DATASETS[:1] if args.smoke else DATASETS
    protocols = {"tasks": list(tasks), "mode": "smoke" if args.smoke else "full", "sigma_pixels": list(SIGMAS),
                 "condition": "in-plane Gaussian filtering of original preprocessed slices with reflected borders",
                 "primary_endpoint": "paired mean 3D Dice change from clean; fixed 0.5 mask threshold",
                 "interval": "pointwise paired bootstrap at case level or, for Warsaw, patient-level exam means",
                 "bootstrap_replicates": BOOTSTRAPS, "seed": SEED, "small_sample": "Spleen estimates are descriptive"}
    file = output / "protocol.json"
    if file.exists() and read_json(file) != protocols:
        raise ValueError("The output directory belongs to a different segmentation stress protocol")
    atomic_json(file, protocols)
    summary = []
    for task in tasks:
        configuration = source_config(root, task, lib, args.warsaw_data)
        rows = score_cohort(lib, task, configuration, output, args.smoke)
        summary.extend(summarize(rows, task))
    atomic_json(output / "summary.json", summary)
    pd.DataFrame(summary).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
