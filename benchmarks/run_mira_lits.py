"""Run the original MIRA LiTS segmentation task on the local Radeon PC."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from run_mira_spleen import BACKGROUND_SLICES, FOREGROUND_SLICES, SEED, prepare_slice_store, save_json


WORK_DIR = Path(__file__).resolve().parent
LIBRARY_DIR = WORK_DIR.parent
OUTPUT = WORK_DIR / "mira-lits" / "full"
DATA_ROOT = Path(os.environ.get("MIRA_DATA_ROOT", Path.home() / "Documents" / "Datasets"))
DEFAULT_DATASET = DATA_ROOT / "LiTS"
SLICE_SIZE = 256
BATCH = 2
CASES = {f"lits_{i:03d}" for i in range(131)}
PLACEHOLDER_MASK_GEOMETRY = {f"lits_{i:03d}" for i in range(48, 53)}


def discover_cases(lib, dataset):
    if not dataset.is_dir():
        raise FileNotFoundError(f"LiTS dataset directory is missing: {dataset}")
    files = lib.scan_roots(dataset)
    cases = lib.discover_lits(files["lits_seg"], files["lits_vol"])
    if (
        len(files["lits_vol"]) != len(CASES)
        or len(files["lits_seg"]) != len(CASES)
        or len(cases) != len(CASES)
        or set(cases.case_id) != CASES
    ):
        raise ValueError("LiTS inventory must contain one CT and mask for each of the 131 original training cases")
    return lib.split_cases(cases, SEED)


def load_lits(row, size=SLICE_SIZE):
    """Apply the notebook's CT and mask preparation one axial slice at a time."""
    import cv2
    import nibabel as nib
    import numpy as np

    volume = nib.load(row["volume"])
    mask = nib.load(row["seg"])
    if volume.shape != mask.shape or len(volume.shape) != 3:
        raise ValueError(f"CT and mask shapes do not match for {row['case_id']}")
    if not np.allclose(volume.affine, mask.affine, rtol=1e-4, atol=1e-4):
        placeholder = np.eye(4)
        placeholder[:3, 3] = 1
        if row["case_id"] not in PLACEHOLDER_MASK_GEOMETRY or not np.allclose(mask.affine, placeholder):
            raise ValueError(f"Unexpected CT and mask geometry for {row['case_id']}")

    height, width, depth = volume.shape
    image = np.empty((1, size, size, depth), dtype=np.float32)
    labels = np.empty((size, size, depth), dtype=np.uint8)
    for z in range(depth):
        ct_slice = np.asarray(volume.dataobj[:, :, z], dtype=np.float32)
        ct_slice = (np.clip(ct_slice, -200, 250) + 200) / 450.0
        image[0, :, :, z] = cv2.resize(ct_slice, (size, size), interpolation=cv2.INTER_AREA)
        mask_slice = (np.asarray(mask.dataobj[:, :, z]) > 0).astype(np.uint8)
        labels[:, :, z] = cv2.resize(mask_slice, (size, size), interpolation=cv2.INTER_NEAREST)
    x, y, z = map(float, volume.header.get_zooms()[:3])
    return image, labels, (x * height / size, y * width / size, z)


def surface_distances(surface, target, spacing, distances):
    """Use EDT feature indices to evaluate distances only at surface voxels."""
    import numpy as np
    from scipy import ndimage

    nearest = ndimage.distance_transform_edt(target, sampling=spacing, return_distances=False, return_indices=True)
    offset = 0
    for first in range(0, surface.shape[2], 8):
        points = np.nonzero(surface[:, :, first:first + 8])
        points = (points[0], points[1], points[2] + first)
        size = len(points[0])
        delta = (nearest[(slice(None), *points)] - np.asarray(points)).astype(np.float64)
        delta *= np.asarray(spacing)[:, None]
        distances[offset:offset + size] = np.sqrt(np.sum(delta * delta, axis=0))
        offset += size


def bounded_hd95(pred, gt, spacing):
    """Evaluate the notebook's symmetric HD95 with a bounded working set."""
    import numpy as np
    from scipy import ndimage

    if not pred.any() or not gt.any():
        return float("nan")
    surfaces = []
    for mask in (pred, gt):
        surface = ndimage.binary_erosion(mask)
        np.logical_not(surface, out=surface)
        np.logical_and(mask, surface, out=surface)
        surfaces.append(surface)
    pred_surface, gt_surface = surfaces
    pred_count = np.count_nonzero(pred_surface)
    distances = np.empty(pred_count + np.count_nonzero(gt_surface), dtype=np.float64)
    surface_distances(pred_surface, ~gt_surface, spacing, distances[:pred_count])
    surface_distances(gt_surface, ~pred_surface, spacing, distances[pred_count:])
    return float(np.percentile(distances, 95, overwrite_input=True))


def run_identity(dataset, cases, config):
    code_files = (
        Path(__file__),
        LIBRARY_DIR / "mira_rev_lib.py",
        WORK_DIR / "run_mira_spleen.py",
    )
    inputs = {}
    for path in (*cases.volume, *cases.seg):
        stats = Path(path).stat()
        inputs[path] = [stats.st_size, stats.st_mtime_ns]
    return {
        "task": "original LiTS liver plus tumour segmentation",
        "mode": "full",
        "backend": "PyTorch native HIP (ROCm), synchronous transfers, pageable host buffers",
        "config": config,
        "source": {
            "local_root": str(dataset),
            "release": "LiTS 2017, original labeled training cases 0 through 130",
            "benchmark": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10631490/",
            "mirror": [
                "https://www.kaggle.com/datasets/andrewmvd/liver-tumor-segmentation",
                "https://www.kaggle.com/datasets/andrewmvd/liver-tumor-segmentation-part-2",
            ],
        },
        "preprocessing": {
            "window_hu": [-200, 250],
            "in_plane_size": SLICE_SIZE,
            "target": "mask labels greater than zero",
            "foreground_slices_per_case": FOREGROUND_SLICES,
            "background_slices_per_case": BACKGROUND_SLICES,
            "inference_batch": BATCH,
            "geometry": (
                "Use matched CT and mask voxel indices, and CT-derived spacing for HD95. "
                "Cases 48–52 have identical placeholder mask affines with 1-mm spacing and +1-mm origin. "
                "Sampled foreground aligns with CT soft tissue in voxel order. Applying the stored mask "
                "affines moves sampled foreground outside the CT in cases 48, 49, 50 and 52 and into air in case 51."
            ),
            "challenge_scoring": "https://github.com/PatrickChrist/lits-challenge-scoring/blob/master/program/evaluate.py#L65-L92",
        },
        "cases": cases.to_dict(orient="records"),
        "input_file_stats": inputs,
        "source_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in code_files},
    }


def score_test_cases(lib, model, cases, output, device):
    import pandas as pd

    if output.is_file():
        previous = pd.read_csv(output, float_precision="round_trip")
        if previous.case_id.duplicated().any() or not set(previous.case_id) <= set(cases.case_id):
            raise ValueError("Existing LiTS scores do not match the test split")
        rows = previous.to_dict(orient="records")
    else:
        rows = []
    completed = {row["case_id"] for row in rows}
    for index, row in enumerate(cases.to_dict(orient="records"), start=1):
        if row["case_id"] in completed:
            continue
        image, mask, spacing = load_lits(row)
        prob = lib.predict_volume(model, image, device, batch=BATCH)
        del image
        metrics = lib.case_metrics(prob, mask, spacing, compute_hd=False)
        pred = prob >= 0.5
        del prob
        metrics["hd95_mm"] = bounded_hd95(pred, mask, spacing)
        del pred, mask
        rows.append({**metrics, "case_id": row["case_id"], "spacing": str(spacing)})
        temporary = output.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(output)
        print(f"LiTS evaluation: {index}/{len(cases)} test cases", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--prepare-only", action="store_true", help="Build CPU slice stores and exit")
    args = parser.parse_args()

    for name, value in (("OMP_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1")):
        os.environ.setdefault(name, value)

    import torch
    from filelock import FileLock

    sys.path.insert(0, str(LIBRARY_DIR))
    import mira_rev_lib as lib

    if not args.prepare_only:
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("LiTS training requires a working ROCm GPU")
        torch.backends.cudnn.enabled = False

    dataset = args.dataset.resolve()
    cases = discover_cases(lib, dataset)
    counts = {split: int((cases.split == split).sum()) for split in ("train", "val", "test")}
    print(f"LiTS cases: {len(cases)} | full case split: {counts}", flush=True)

    config = {
        "seed": SEED, "device": "cuda", "workers": 0, "seg_batch": BATCH, "seg_base": 32,
        "seg_lr": 3e-4, "seg_max_epochs": 40, "seg_patience": 6, "max_batches": None, "resume": True,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(OUTPUT / ".run.lock", timeout=0):
        run_path = OUTPUT / "run_config.json"
        identity = run_identity(dataset, cases, config)
        if run_path.is_file():
            if json.loads(run_path.read_text(encoding="utf-8")) != identity:
                raise ValueError("Existing LiTS output has a different data split, input, code or configuration")
        else:
            if any(path.name != ".run.lock" for path in OUTPUT.iterdir()):
                raise ValueError("Existing LiTS output is missing its run configuration")
            save_json(run_path, identity)

        store = OUTPUT / "seg" / "store"
        store.mkdir(parents=True, exist_ok=True)
        prefixes = {split: store / f"lits_{split}" for split in ("train", "val")}
        stores = {}
        for split, prefix in prefixes.items():
            print(f"Preparing LiTS {split} slice store", flush=True)
            stores[split] = prepare_slice_store(cases[cases.split == split], load_lits, prefix, lib)
            print(f"LiTS {split} slice store: {stores[split]}", flush=True)
        if args.prepare_only:
            return

        name = "lits__unet2d"
        scores_path = OUTPUT / "seg" / "lits_test_per_case.csv"
        if scores_path.exists() and not all(
            path.is_file() for path in (OUTPUT / "checkpoints" / f"{name}.pt", OUTPUT / "histories" / f"{name}__info.json")
        ):
            raise ValueError("Existing LiTS scores require the model that produced them")
        model, training = lib.train_unet(name, 1, str(prefixes["train"]), str(prefixes["val"]), config, OUTPUT)
        scores = score_test_cases(lib, model, cases[cases.split == "test"], scores_path, config["device"])
        dice, iou, hd95 = float(scores.dice_3d.mean()), float(scores.iou_3d.mean()), float(scores.hd95_mm.median())
        summary = {
            "mode": "full", "cases": counts, "dice_mean": dice, "iou_mean": iou,
            "hd95_median_mm": hd95 if math.isfinite(hd95) else None,
        }
        save_json(OUTPUT / "lits_results.json", {**summary, "slice_stores": stores, "training": training})
        print(f"lits test cases: {len(scores)} mean 3D Dice {dice:.3f}, IoU {iou:.3f}, median HD95 {hd95:.1f} mm", flush=True)


if __name__ == "__main__":
    main()
