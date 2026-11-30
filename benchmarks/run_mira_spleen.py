"""Run the MIRA CT segmentation baseline on MSD Task09 Spleen."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


WORK_DIR = Path(__file__).resolve().parent
DATASET_NAME = "Task09_Spleen"
DATA_ROOT = Path(os.environ.get("MIRA_DATA_ROOT", Path.home() / "Documents" / "Datasets"))
DEFAULT_ARCHIVE = DATA_ROOT / "MIRA-MCP" / "MSD_Task09_Spleen" / f"{DATASET_NAME}.tar"
PUBLISHER_MD5 = "410d4a301da4e5b2f6f86ec3ddba524e"
SEED = 42
BATCH = 2
SLICE_SIZE = 256
FOREGROUND_SLICES = 24
BACKGROUND_SLICES = 8
CASE_FILENAME = re.compile(r"spleen_[0-9]+\.nii\.gz")
DATA_FOLDERS = ("imagesTr", "labelsTr", "imagesTs")


def archive_member_path(name):
    parts = PurePosixPath(name).parts
    if parts == (DATASET_NAME, "dataset.json"):
        return Path("dataset.json")
    if (
        len(parts) == 3
        and parts[0] == DATASET_NAME
        and parts[1] in DATA_FOLDERS
        and CASE_FILENAME.fullmatch(parts[2])
    ):
        return Path(parts[1], parts[2])
    return None


def dataset_inventory(folder):
    with (folder / "dataset.json").open(encoding="utf-8") as file:
        metadata = json.load(file)

    files = {
        name: {
            file.name: file
            for file in (folder / name).iterdir()
            if file.is_file() and CASE_FILENAME.fullmatch(file.name) and file.stat().st_size > 0
        }
        for name in DATA_FOLDERS
    }
    images, masks, unlabeled = (files[name] for name in DATA_FOLDERS)
    listed_images = {PurePosixPath(row["image"]).name for row in metadata["training"]}
    listed_masks = {PurePosixPath(row["label"]).name for row in metadata["training"]}
    listed_unlabeled = {PurePosixPath(name).name for name in metadata["test"]}
    if (
        metadata["numTraining"] != 41
        or metadata["numTest"] != 20
        or len(images) != 41
        or len(unlabeled) != 20
        or images.keys() != masks.keys()
        or images.keys() != listed_images
        or masks.keys() != listed_masks
        or unlabeled.keys() != listed_unlabeled
        or images.keys() & unlabeled.keys()
        or any(PurePosixPath(row["image"]).name != PurePosixPath(row["label"]).name for row in metadata["training"])
    ):
        raise ValueError("MSD Task09 inventory does not match the release's 41 labeled and 20 unlabeled cases")

    pairs = [
        {"case_id": name.removesuffix(".nii.gz"), "volume": str(images[name]), "seg": str(masks[name])}
        for name in sorted(images)
    ]
    return pairs, len(unlabeled)


def prepare_dataset(archive_path):
    dest = archive_path.parent / DATASET_NAME
    if dest.exists():
        return dataset_inventory(dest)

    with archive_path.open("rb") as source:
        if hashlib.file_digest(source, "md5").hexdigest() != PUBLISHER_MD5:
            raise ValueError(f"Publisher checksum mismatch for {archive_path}")
    with tempfile.TemporaryDirectory(prefix=".task09-", dir=archive_path.parent) as tmp:
        staging = Path(tmp) / DATASET_NAME
        staging.mkdir()
        seen = set()
        with tarfile.open(archive_path, mode="r:*") as archive:
            for member in archive:
                relative = archive_member_path(member.name)
                if relative is None:
                    continue
                if not member.isfile() or relative in seen:
                    raise ValueError(f"Unexpected MSD archive member {member.name}")
                seen.add(relative)
                output = staging / relative
                output.parent.mkdir(exist_ok=True)
                with archive.extractfile(member) as source, output.open("xb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                if output.stat().st_size != member.size:
                    raise ValueError(f"Incomplete MSD archive member {member.name}")
        dataset_inventory(staging)
        staging.rename(dest)
    return dataset_inventory(dest)


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")
    tmp.replace(path)


def prepare_slice_store(cases, loader, prefix, lib):
    metadata_file = prefix.with_suffix(".json")
    if metadata_file.is_file() and all(prefix.with_name(prefix.name + suffix).is_file() for suffix in ("_X.npy", "_Y.npy")):
        with metadata_file.open(encoding="utf-8") as file:
            return json.load(file)

    # Publish both memmaps before marking the slice store available for resume.
    with tempfile.TemporaryDirectory(prefix=".build-", dir=prefix.parent) as tmp:
        staged_prefix = Path(tmp) / prefix.name
        metadata = lib.build_slice_store(cases, loader, str(staged_prefix), FOREGROUND_SLICES, BACKGROUND_SLICES, SEED)
        for suffix in ("_X.npy", "_Y.npy"):
            staged_prefix.with_name(staged_prefix.name + suffix).replace(prefix.with_name(prefix.name + suffix))
        save_json(metadata_file, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), required=True)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    for name, value in (("OMP_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1")):
        os.environ.setdefault(name, value)

    import pandas as pd
    import torch
    from filelock import FileLock
    from functools import partial

    if not args.prepare_only:
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("The MSD Spleen adapter requires a working ROCm GPU")
        torch.backends.cudnn.enabled = False

    # Use the notebook's validated Radeon copy with synchronous copies and pageable host buffers.
    local_library = WORK_DIR / "mira-local-run"
    sys.path.insert(0, str(local_library if local_library.is_dir() else WORK_DIR.parent))
    import mira_rev_lib as lib

    archive_path = args.archive.resolve()
    with FileLock(archive_path.parent / ".task09-extract.lock"):
        pairs, unlabeled_count = prepare_dataset(archive_path)
    print(f"MSD Task09 Spleen: {len(pairs)} labeled pairs, {unlabeled_count} unlabeled challenge images", flush=True)

    quick = args.mode == "quick"
    cases = pd.DataFrame(pairs)
    if quick:
        cases = cases.sample(8, random_state=SEED).sort_values("case_id").reset_index(drop=True)
    cases = lib.split_cases(cases, SEED)
    counts = {split: int((cases.split == split).sum()) for split in ("train", "val", "test")}
    print(f"MSD Task09 Spleen {args.mode} internal case split: {counts}", flush=True)

    config = {
        "seed": SEED, "device": "cuda", "workers": 0, "seg_batch": BATCH, "seg_base": 32, "seg_lr": 3e-4,
        "seg_max_epochs": 1 if quick else 40, "seg_patience": 1 if quick else 6,
        "max_batches": 3 if quick else None, "resume": True,
    }
    out = WORK_DIR / "mira-spleen" / args.mode
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / ".run.lock", timeout=0):
        run_path = out / "run_config.json"
        identity = {"mode": args.mode, "config": config, "cases": cases.to_dict(orient="records")}
        if run_path.exists():
            with run_path.open(encoding="utf-8") as file:
                if json.load(file) != identity:
                    raise ValueError("Existing output has a different data split or configuration")
        else:
            save_json(run_path, identity)

        store = out / "seg" / "store"
        store.mkdir(parents=True, exist_ok=True)
        loader = partial(lib.load_lits, size=SLICE_SIZE)
        prefixes = {split: store / f"msd_spleen_{split}" for split in ("train", "val")}
        stores = {
            split: prepare_slice_store(cases[cases.split == split], loader, prefix, lib)
            for split, prefix in prefixes.items()
        }
        if args.prepare_only:
            print(f"MSD Spleen slice stores ready: {stores}", flush=True)
            return
        model, training = lib.train_unet("msd_spleen__unet2d", 1, str(prefixes["train"]), str(prefixes["val"]), config, out)

        rows = []
        for row in cases[cases.split == "test"].to_dict(orient="records"):
            img, mask, spacing = loader(row)
            prediction = lib.predict_volume(model, img, config["device"], batch=BATCH)
            metrics = lib.case_metrics(prediction, mask, spacing)
            rows.append({"case_id": row["case_id"], **metrics})
        scores = pd.DataFrame(rows)
        scores.to_csv(out / "spleen_test_per_case.csv", index=False)
        summary = {
            "mode": args.mode, "cases": counts, "dice_mean": float(scores.dice_3d.mean()),
            "iou_mean": float(scores.iou_3d.mean()), "hd95_median_mm": float(scores.hd95_mm.median()),
        }
        summary = {key: None if isinstance(value, float) and not math.isfinite(value) else value for key, value in summary.items()}
        save_json(out / "spleen_results.json", {**summary, "slice_stores": stores, "training": training})
        print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
