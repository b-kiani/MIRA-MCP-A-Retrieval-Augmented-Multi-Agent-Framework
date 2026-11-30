"""Run a patient-grouped MIRA U-Net benchmark on the Warsaw postoperative release."""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import nibabel as nib
import numpy as np
import pandas as pd


WORK = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("MIRA_DATA_ROOT", Path.home() / "Documents" / "Datasets"))
DEFAULT_DATASET = DATA_ROOT / "Warsaw_Glioma_Zenodo_22205631"
PROVIDER = "https://doi.org/10.5281/zenodo.22205631"
SEED = 42
MODALITIES = ("t2f", "t1n", "t1c", "t2w")
METRICS = ("dice_3d", "iou_3d", "hd95_mm")
IMAGE_NAME = re.compile(r"(\d+_\d+)_brain_(t2f|t1n|t1c|t2w)\.nii\.gz")
MASK_NAME = re.compile(r"(\d+_\d+)_tumor_mask_post\.nii\.gz")


def discover(dataset_root):
    scans_root = dataset_root / "2_2_postop_scans_coreg_extracted"
    masks_root = dataset_root / "3_2_postop_masks_extracted"
    for root in (scans_root, masks_root):
        if not root.is_dir():
            raise FileNotFoundError(f"Required Warsaw release directory is missing: {root}")

    scans = {}
    for path in scans_root.rglob("*.nii.gz"):
        if match := IMAGE_NAME.fullmatch(path.name):
            case, modality = match.groups()
            volumes = scans.setdefault(case, {})
            if modality in volumes:
                raise ValueError(f"Duplicate {modality} for Warsaw exam {case}")
            volumes[modality] = str(path)

    masks = {}
    for path in masks_root.rglob("*.nii.gz"):
        if match := MASK_NAME.fullmatch(path.name):
            (case,) = match.groups()
            if case in masks:
                raise ValueError(f"Duplicate mask for Warsaw exam {case}")
            masks[case] = str(path)

    complete = {case: volumes for case, volumes in scans.items() if set(volumes) == set(MODALITIES)}
    rows = [
        {
            "case_id": case,
            "patient_id": case.rsplit("_", 1)[0],
            "modalities": [complete[case][modality] for modality in MODALITIES],
            "seg": masks[case],
            "scheme": "2023",
        }
        for case in sorted(complete.keys() & masks.keys())
    ]
    if not rows:
        raise ValueError("No Warsaw exams have all four channels and a matching mask")
    print(f"Warsaw four-channel exams: {len(complete)} | masks: {len(masks)} | matched exams: {len(rows)}")
    return pd.DataFrame(rows)


def validate_images(cases):
    labels = set()
    for row in cases.itertuples(index=False):
        images = [nib.load(path) for path in (*row.modalities, row.seg)]
        first = images[0]
        if len(first.shape) != 3 or any(
            image.shape != first.shape or not np.allclose(image.affine, first.affine, rtol=1e-4, atol=1e-3)
            for image in images[1:]
        ):
            raise ValueError(f"Misaligned or non-3D input for Warsaw exam {row.case_id}")
        exam_labels = set(np.unique(np.asanyarray(images[-1].dataobj)).tolist())
        if not exam_labels <= {0, 1, 2, 3, 4}:
            raise ValueError(f"Invalid segmentation labels for Warsaw exam {row.case_id}: {sorted(exam_labels)}")
        labels.update(exam_labels)
    print(f"Validated Warsaw exams: {len(cases)} | patients: {cases.patient_id.nunique()} | mask labels: {sorted(labels)}")


def patient_split(cases, quick):
    def partition(patients, seed):
        ordered = np.random.default_rng(seed).permutation(sorted(patients)).tolist()
        if len(ordered) < 3:
            raise ValueError("At least three Warsaw patients are required for a grouped split")
        holdout = max(1, round(0.15 * len(ordered)))
        return {"test": ordered[:holdout], "val": ordered[holdout:2 * holdout], "train": ordered[2 * holdout:]}

    full = partition(cases.patient_id.unique(), SEED)
    if quick:
        cohort = np.random.default_rng(SEED + 1).permutation(full["train"])[:8]
        groups = partition(cohort, SEED + 1)
    else:
        groups = full
    membership = {patient: split for split, patients in groups.items() for patient in patients}
    if len(membership) != sum(map(len, groups.values())):
        raise RuntimeError("A patient appears in multiple Warsaw splits")
    split = cases[cases.patient_id.isin(membership)].copy()
    split["split"] = split.patient_id.map(membership)
    return split.sort_values("case_id").reset_index(drop=True)


def write_json(data, path):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def prepare_store(lib, subset, prefix):
    marker = prefix.with_suffix(".json")
    if marker.is_file():
        info = json.loads(marker.read_text(encoding="utf-8"))
        x = np.load(f"{prefix}_X.npy", mmap_mode="r")
        y = np.load(f"{prefix}_Y.npy", mmap_mode="r")
        if len(x) == len(y) == info["n_slices"] and x.shape[1] == 4 and x.shape[2:] == y.shape[1:]:
            return info
        raise ValueError(f"Existing slice store has unexpected dimensions: {prefix}")

    info = lib.build_slice_store(subset, lib.load_brats, str(prefix), 24, 8, SEED)
    write_json(info, marker)
    return info


def score_test_cases(lib, model, cases, output):
    target = output / "test_per_case.csv"
    if target.is_file():
        previous = pd.read_csv(target, dtype={"case_id": str, "patient_id": str})
        expected = dict(zip(cases.case_id, cases.patient_id))
        if previous.case_id.duplicated().any() or any(
            expected.get(case) != patient for case, patient in zip(previous.case_id, previous.patient_id)
        ):
            raise ValueError("Existing Warsaw metrics do not match the current test split")
        rows = previous.to_dict("records")
    else:
        rows = []
    finished = {record["case_id"] for record in rows}

    for index, row in enumerate(cases.itertuples(index=False), start=1):
        if row.case_id in finished:
            continue
        image, mask, spacing = lib.load_brats(row._asdict())
        probabilities = lib.predict_volume(model, image, "cuda", batch=2)
        metrics = lib.case_metrics(probabilities, mask, spacing, thr=0.5)
        rows.append({"case_id": row.case_id, "patient_id": row.patient_id, **metrics})
        write_csv(pd.DataFrame(rows), target)
        print(f"Scored Warsaw test exams: {index}/{len(cases)}", flush=True)

    return pd.DataFrame(rows).sort_values("case_id")


def numeric(value):
    return float(value) if math.isfinite(value) else None


def train(cases, dataset_root, output, quick, prepare_only):
    from filelock import FileLock

    local_library = WORK / "mira-local-run"
    sys.path.insert(0, str(local_library if local_library.is_dir() else WORK.parent))
    import mira_rev_lib as lib

    config = {
        "seed": SEED, "device": "cuda", "workers": 0, "seg_batch": 2,
        "seg_max_epochs": 1 if quick else 40, "seg_patience": 1 if quick else 6,
        "seg_base": 32, "seg_lr": 3e-4, "max_batches": 3 if quick else None, "resume": True,
    }
    inputs = []
    for row in cases.itertuples(index=False):
        files = []
        for name in (*row.modalities, row.seg):
            path = Path(name)
            stat = path.stat()
            files.append((path.relative_to(dataset_root).as_posix(), stat.st_size, stat.st_mtime_ns))
        inputs.append((row.case_id, row.split, files))
    signature = hashlib.sha256(json.dumps(inputs).encode("utf-8")).hexdigest()
    metadata = {
        "dataset": "Warsaw postoperative glioma", "provider": PROVIDER,
        "mode": "quick" if quick else "full", "input_signature": signature,
        "modalities": list(MODALITIES), "whole_tumor_labels": [1, 2, 3],
        "split_unit": "patient", "validation_fraction": 0.15, "test_fraction": 0.15,
        "quick_patients_from_full_training_group": quick, "configuration": config,
        "foreground_slices_per_exam": 24, "background_slices_per_exam": 8,
        "inference_batch": 2, "threshold": 0.5,
    }

    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".benchmark.lock", timeout=0):
        run_file = output / "run_config.json"
        if run_file.exists() and json.loads(run_file.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Output already contains another Warsaw configuration. Choose a fresh output directory.")
        if not run_file.exists() and any(path.name != ".benchmark.lock" for path in output.iterdir()):
            raise ValueError("Output directory already holds files from an unrelated run")
        write_json(metadata, run_file)
        write_csv(cases[["case_id", "patient_id", "split"]], output / "splits.csv")

        stores = output / "stores"
        stores.mkdir(exist_ok=True)
        train_prefix, val_prefix = (stores / split for split in ("train", "val"))
        train_store = prepare_store(lib, cases[cases.split == "train"], train_prefix)
        val_store = prepare_store(lib, cases[cases.split == "val"], val_prefix)
        if prepare_only:
            print(f"Warsaw slice stores ready. Train: {train_store}; validation: {val_store}", flush=True)
            return

        import torch

        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("This benchmark requires the verified AMD ROCm Python environment")
        torch.backends.cudnn.enabled = False
        torch.set_num_threads(2)
        print(f"PyTorch {torch.__version__} | HIP {torch.version.hip} | GPU {torch.cuda.get_device_name(0)}", flush=True)
        model, info = lib.train_unet("warsaw_postop__unet2d", 4, str(train_prefix), str(val_prefix), config, output)
        per_case = score_test_cases(lib, model, cases[cases.split == "test"], output)

        patients = per_case.groupby("patient_id", sort=True)
        per_patient = patients.agg(
            exam_count=("case_id", "size"), dice_3d=("dice_3d", "mean"),
            iou_3d=("iou_3d", "mean"), hd95_mm=("hd95_mm", "median"),
            exams_with_hd95=("hd95_mm", "count"),
        ).reset_index()
        write_csv(per_patient, output / "test_per_patient.csv")

        def summary(frame):
            return {
                "count": len(frame), "dice_3d_mean": numeric(frame[METRICS[0]].mean()),
                "iou_3d_mean": numeric(frame[METRICS[1]].mean()),
                "hd95_mm_median": numeric(frame[METRICS[2]].median()),
                "hd95_defined_count": int(frame[METRICS[2]].notna().sum()),
            }

        results = {
            **metadata,
            "training": info,
            "train_store": train_store,
            "validation_store": val_store,
            "per_exam_summary": summary(per_case),
            "per_patient_summary": summary(per_patient),
        }
        write_json(results, output / "results.json")
        print(json.dumps({key: value for key, value in results.items() if key.endswith("_summary")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "quick", "full"))
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.dataset.resolve()
    cases = discover(root)
    if args.mode == "verify":
        validate_images(cases)
        grouped = patient_split(cases, quick=False)
        print(grouped.groupby("split").agg(exams=("case_id", "size"), patients=("patient_id", "nunique")).to_string())
        return

    quick = args.mode == "quick"
    selected = patient_split(cases, quick)
    print(selected.groupby("split").agg(exams=("case_id", "size"), patients=("patient_id", "nunique")).to_string())
    validate_images(selected)
    output = (args.out or WORK / f"mira-warsaw-{args.mode}").resolve()
    if output.is_relative_to(root):
        raise ValueError("Warsaw outputs must be outside the source dataset directory")
    train(selected, root, output, quick, args.prepare_only)


if __name__ == "__main__":
    main()
