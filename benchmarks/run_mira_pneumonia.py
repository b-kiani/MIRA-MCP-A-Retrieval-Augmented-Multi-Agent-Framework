import argparse
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


WORK = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("MIRA_DATA_ROOT", Path.home() / "Documents" / "Datasets"))
DATA = DATA_ROOT / "MIRA-MCP" / "MedMNIST_PneumoniaMNIST"
RAW = DATA / "pneumoniamnist_224.npz"
PUBLISHER_MD5 = "d6a3c71de1b945ea11211b03746c1fe1"
EXPECTED = {"train": 4708, "val": 524, "test": 624}
CLASSES = ["normal", "pneumonia"]
SEED = 42
BACKBONES = ["resnet18", "densenet121"]

local_library = WORK / "mira-local-run"
sys.path.insert(0, str(local_library if local_library.is_dir() else WORK.parent))
import mira_rev_lib as mira


def load_data(quick):
    with RAW.open("rb") as source:
        if hashlib.file_digest(source, "md5").hexdigest() != PUBLISHER_MD5:
            raise ValueError(f"Publisher checksum mismatch for {RAW}")
    arrays = WORK / "mira-additional-inputs" / "pneumoniamnist"
    arrays.mkdir(parents=True, exist_ok=True)
    data_by_split = {}
    with zipfile.ZipFile(RAW) as archive, np.load(RAW, allow_pickle=False) as data:
        for split, count in EXPECTED.items():
            raw_name = f"{split}_images.npy"
            materialized = arrays / raw_name
            if not materialized.exists():
                pending = materialized.with_suffix(".partial")
                with archive.open(raw_name) as src, pending.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024**2)
                pending.replace(materialized)
            images = np.load(materialized, mmap_mode="r", allow_pickle=False)
            labels = data[f"{split}_labels"].reshape(-1)
            if images.shape != (count, 224, 224) or images.dtype != np.uint8 or len(labels) != count:
                raise ValueError(f"Unexpected PneumoniaMNIST source array for {split}")
            if set(labels) != {0, 1}:
                raise ValueError(f"Unexpected PneumoniaMNIST classes for {split}")
            hashes = [hashlib.sha256(image).hexdigest() for image in images]
            data_by_split[split] = images, labels, hashes

    distinct = {split: set(items[2]) for split, items in data_by_split.items()}
    audit = {
        "train_val_exact_pixel_overlap": len(distinct["train"] & distinct["val"]),
        "train_test_exact_pixel_overlap": len(distinct["train"] & distinct["test"]),
        "val_test_exact_pixel_overlap": len(distinct["val"] & distinct["test"]),
        "within_split_duplicate_rows": {s: EXPECTED[s] - len(hashes) for s, hashes in distinct.items()},
    }
    if audit["val_test_exact_pixel_overlap"]:
        raise ValueError("Duplicate pixels across validation and test would compromise the holdout")
    print(json.dumps(audit), flush=True)

    protected = distinct["val"] | distinct["test"]
    frames = {}
    for split, (images, labels, hashes) in data_by_split.items():
        selection = range(len(images))
        if quick:
            selection = sorted(np.random.default_rng(SEED).choice(len(images), size=200, replace=False))
        elif split == "train":
            unique_training = {}
            for index, value in enumerate(hashes):
                if value not in protected:
                    unique_training.setdefault(value, index)
            selection = sorted(unique_training.values())
        directory = arrays / split
        directory.mkdir(exist_ok=True)
        rows = []
        for index in selection:
            image_id = f"{split}_{index:05d}"
            path = directory / f"{image_id}.png"
            if not path.is_file():
                pending = path.with_suffix(".partial")
                Image.fromarray(images[index]).save(pending, format="PNG")
                pending.replace(path)
            rows.append({"image_id": image_id, "path": str(path), "label": CLASSES[labels[index]], "image_hash": hashes[index]})
        frames[split] = pd.DataFrame(rows)
        print(f"PneumoniaMNIST {split}: expected {EXPECTED[split]}, verified {len(images)}, using {len(rows)}", flush=True)
    return frames, audit


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the MIRA classifiers on the official PneumoniaMNIST splits")
    parser.add_argument("--mode", choices=("quick", "full"), required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    quick = args.mode == "quick"
    out = WORK / "mira-additional-runs" / f"pneumoniamnist_{args.mode}"
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    frames, split_audit = load_data(quick)
    for split, frame in frames.items():
        frames[split] = mira.build_cache(frame, cache, size=256, workers=0, tag=split)
        if not frames[split].readable.eq(1).all():
            raise OSError(f"Unreadable PneumoniaMNIST images in {split}")
    if args.prepare_only:
        return

    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("The Radeon ROCm environment is required")
    torch.backends.cudnn.enabled = False
    torch.set_num_threads(2)
    print(f"PneumoniaMNIST mode: {args.mode}; device: {torch.cuda.get_device_name(0)}", flush=True)
    cfg = {
        "seed": SEED, "device": "cuda", "img_size": 224, "batch": 8, "workers": 0,
        "lr": 1e-4, "wd": 1e-4, "max_epochs": 1 if quick else 12,
        "patience": 1 if quick else 3, "max_batches": 3 if quick else None,
        "pretrained": True, "resume": True,
    }
    summaries = []
    for backbone in BACKBONES:
        run = f"pneumoniamnist__{backbone}"
        info = mira.train_classifier(run, "single", CLASSES, frames, cfg, out)
        test = pd.read_csv(out / "predictions" / f"{run}__test.csv")
        test = test.merge(frames["test"][["image_id", "image_hash"]], on="image_id", validate="one_to_one")
        distinct_test = test.drop_duplicates("image_hash")
        summary = {
            "model": backbone,
            "test_n": len(test),
            "epochs_run": info["epochs_run"],
            "accuracy": float(accuracy_score(test.y_true, test.y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(test.y_true, test.y_pred)),
            "auc": float(roc_auc_score(test.y_true.eq("pneumonia"), test.prob_pneumonia)),
            "unique_test_n": len(distinct_test),
            "unique_test_auc": float(roc_auc_score(distinct_test.y_true.eq("pneumonia"), distinct_test.prob_pneumonia)),
        }
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
        torch.cuda.empty_cache()
    protocol = "official splits (quick subsets)" if quick else "official holdouts with exact-pixel deduplication of training"
    report = {"dataset": "PneumoniaMNIST", "mode": args.mode, "protocol": protocol, "split_audit": split_audit, "models": summaries}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
