"""Replay frozen MIRA classifiers over fixed image-corruption severity levels."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from torchvision import transforms


BASE = Path(__file__).resolve().parent
SEED = 20261201
BOOTSTRAPS = 2000
BACKBONES = ("resnet18", "densenet121")
HYPER = ("kvasir_landmarks", "kvasir_pathological", "kvasir_quality", "kvasir_therapeutic")
LEVELS = {
    "gaussian_blur": (0.75, 1.5, 3.0),
    "reduced_brightness": (0.8, 0.55, 0.3),
    "gaussian_noise": (4.0, 12.0, 25.0),
}


def atomic_json(path, payload):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_files(root, task):
    if task == "pneumoniamnist":
        run = root / "mira-additional-runs" / "pneumoniamnist_full"
        return run, run / "cache" / "test_cache_index.csv"
    run = root / "mira-kvasir-full" / "full"
    return run, run / "cache" / f"{task}_cache_index.csv"


class TestImages(torch.utils.data.Dataset):
    def __init__(self, rows, targets, size):
        self.paths = rows.cache_path.to_list()
        self.targets = targets
        self.resize = transforms.Resize((size, size))
        self.tensor = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.condition = ("clean", 0.0)
        self.seeds = [int.from_bytes(hashlib.sha256(f"{SEED}/{v}".encode()).digest()[:8], "little")
                      for v in rows.image_seed]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as source:
            image = self.resize(source.convert("RGB"))
        family, strength = self.condition
        if family == "gaussian_blur":
            image = image.filter(ImageFilter.GaussianBlur(strength))
        elif family == "reduced_brightness":
            image = ImageEnhance.Brightness(image).enhance(strength)
        elif family == "gaussian_noise":
            rng = np.random.default_rng(self.seeds[idx])
            noise = rng.standard_normal((image.height, image.width, 1), dtype=np.float32)
            altered = np.asarray(image, dtype=np.float32) + np.float32(strength) * noise
            image = Image.fromarray(np.rint(np.clip(altered, 0.0, 255.0)).astype(np.uint8))
        return self.tensor(image), int(self.targets[idx])


def classify_manifest(root, task, run, cache_path):
    raw = [pd.read_csv(run / "predictions" / f"{task}__{model}__test.csv", dtype={"image_id": str, "path": str})
           for model in BACKBONES]
    keys = ["image_id", "path", "y_true"]
    if not raw[0].image_id.is_unique or not raw[0][keys].equals(raw[1][keys]):
        raise ValueError(f"The two {task} test manifests must have identical image IDs, labels and ordering")
    expected = raw[0][keys]
    if task == "pneumoniamnist":
        inputs = root / "mira-additional-inputs" / "pneumoniamnist"
        test = np.load(inputs / "test_images.npy", mmap_mode="r", allow_pickle=False)
        expected_ids = [f"test_{i:05d}" for i in range(len(test))]
        if expected.image_id.to_list() != expected_ids:
            raise ValueError("PneumoniaMNIST test rows differ from the official index order")
        seeds = [hashlib.sha256(pixel).hexdigest() for pixel in test]
        del test
    else:
        audit_csv = root / "mira-kvasir-full" / "decoded_image_shas.csv"
        audit = pd.read_csv(audit_csv, dtype=str)
        audited = audit.loc[audit.task.eq(task) & audit.split.eq("test"), ["image_id", "label", "sha256"]]
        joined = expected.merge(audited, on="image_id", validate="one_to_one")
        if len(joined) != len(expected) or len(joined) != len(audited) or not joined.y_true.equals(joined.label):
            raise ValueError(f"{task} differs from its exact-image holdout manifest")
        seeds = joined.sha256.to_list()
    cache = pd.read_csv(cache_path, dtype={"path": str, "cache_path": str})
    rows = expected.assign(image_seed=seeds).merge(cache[["path", "cache_path", "readable"]], on="path", validate="one_to_one")
    if len(rows) != len(expected) or not rows[keys].equals(expected) or not rows.readable.eq(1).all():
        raise ValueError(f"The clean {task} images do not match the original evaluation cache")
    if rows.groupby("image_seed").y_true.nunique().gt(1).any():
        raise ValueError(f"Contradictory labels for exact-image repeats in {task}")
    return rows, dict(zip(BACKBONES, raw))


def acuity(targets, probabilities):
    if probabilities.shape[1] == 2:
        return float(roc_auc_score(targets, probabilities[:, 1]))
    return float(roc_auc_score(targets, probabilities, multi_class="ovr", average="macro"))


def relative_scores(targets, probs, clean, draws):
    outcomes = probs.argmax(axis=1)
    clean_outcomes = clean.argmax(axis=1)
    correct = outcomes == targets
    changes = correct.astype(float) - (clean_outcomes == targets)
    values = [changes[draw].mean(axis=1) for draw in draws]
    lo, hi = np.quantile(np.mean(values, axis=0), [0.025, 0.975])
    strata = [np.flatnonzero(targets == c) for c in range(probs.shape[1])]
    return {
        "count": len(targets),
        "auc": acuity(targets, probs),
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(np.mean([correct[group].mean() for group in strata])),
        "balanced_accuracy_change": float(np.mean([changes[group].mean() for group in strata])),
        "change_ci95_low": float(lo),
        "change_ci95_high": float(hi),
        "prediction_flip_rate": float(np.mean(outcomes != clean_outcomes)),
    }


def run_model(lib, output, task, backbone, run, rows, archived, specs, smoke):
    run_name = f"{task}__{backbone}"
    checkpoint = run / "checkpoints" / f"{run_name}.pt"
    info = json.loads((run / "histories" / f"{run_name}__info.json").read_text(encoding="utf-8"))
    classes = info["classes"]
    labels = rows.y_true.map(dict(zip(classes, range(len(classes))))).to_numpy(dtype=np.int64)
    if set(labels) != set(range(len(classes))):
        raise ValueError(f"The {task} holdout lacks a model class")
    paths = pd.DataFrame({"image_id": rows.image_id, "y_true": rows.y_true})
    test = TestImages(rows, labels, info["img_size"])
    loader = lib.make_loader(test, info["batch"], False, 0, "cuda")
    _, amp = lib._amp("cuda")
    model = lib.build_model(backbone, len(classes), pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to("cuda").eval()
    representative = ~rows.image_seed.duplicated().to_numpy()
    targets = labels[representative]
    rng = np.random.default_rng(SEED)
    strata = [np.flatnonzero(targets == c) for c in range(len(classes))]
    draws = [rng.choice(group, size=(BOOTSTRAPS, len(group)), replace=True) for group in strata]
    score_rows, prediction_frames = [], []
    for family, level, strength in specs:
        test.condition = (family, strength)
        logits, inferred_labels = lib.predict_logits(model, loader, "cuda", amp)
        if not np.array_equal(labels, inferred_labels) or not np.isfinite(logits).all():
            raise RuntimeError(f"Invalid GPU predictions for {run_name} {family} {level}")
        probabilities = softmax(logits, axis=1)
        if family == "clean":
            clean = probabilities[representative]
            previous = archived[[f"prob_{item}" for item in classes]].to_numpy()
            agreement = float(np.mean(probabilities.argmax(1) == previous.argmax(1)))
            error = float(np.mean(np.abs(probabilities - previous)))
            replay = {"argmax_agreement": agreement, "probability_mae": error,
                      "max_probability_difference": float(np.max(np.abs(probabilities - previous)))}
            if agreement < 0.995 or error > 0.001:
                raise RuntimeError(f"Clean {run_name} predictions do not replay the archived checkpoint: {replay}")
        metrics = relative_scores(targets, probabilities[representative], clean, draws)
        record = {"task": task, "backbone": backbone, "condition": family, "level": level,
                  "strength": strength, **metrics}
        score_rows.append(record)
        predictions = paths.loc[representative].copy()
        predictions["condition"] = family
        predictions["level"] = level
        for j, label in enumerate(classes):
            predictions[f"prob_{label}"] = probabilities[representative, j]
        prediction_frames.append(predictions)
        print(f"{run_name} {family} level={level} n={metrics['count']} "
              f"AUC={metrics['auc']:.4f} balanced_accuracy={metrics['balanced_accuracy']:.4f} "
              f"change={metrics['balanced_accuracy_change']:+.4f}", flush=True)
    pending = output / f"{run_name}_predictions.tmp"
    pd.concat(prediction_frames, ignore_index=True).to_csv(pending, index=False)
    pending.replace(output / f"{run_name}_predictions.csv")
    atomic_json(output / f"{run_name}_summary.json", {
        "run": run_name, "class_names": classes, "checkpoint_sha256": sha256(checkpoint),
        "clean_replay": replay, "archived_rows_evaluated": len(rows), "distinct_rows_reported": len(targets),
        "smoke": smoke, "conditions": score_rows,
    })
    del model, test, loader
    torch.cuda.empty_cache()
    return score_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=BASE.parent, help="Directory containing the completed benchmark runs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.input_root.resolve()
    lib_dir = root / "mira-local-run"
    if not (lib_dir / "mira_rev_lib.py").is_file():
        lib_dir = BASE.parent.parent
    sys.path.insert(0, str(lib_dir))
    import mira_rev_lib as lib

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("The Radeon ROCm environment from the benchmark is required")
    torch.backends.cudnn.enabled = False
    torch.set_num_threads(2)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tasks = ("pneumoniamnist",) if args.smoke else ("pneumoniamnist", *HYPER)
    models = BACKBONES[:1] if args.smoke else BACKBONES
    specs = [("clean", 0, 0.0)]
    specs.extend((family, i, value) for family, values in LEVELS.items() for i, value in enumerate(values, 1))
    protocol = {
        "mode": "smoke" if args.smoke else "full", "tasks": tasks, "backbones": models,
        "seed": SEED, "conditions": specs,
        "corruption": "Applied to RGB after the original evaluation resize and before ImageNet normalization",
        "strength_units": {"gaussian_blur": "Pillow blur radius in resized pixels",
                           "reduced_brightness": "fraction of original RGB brightness",
                           "gaussian_noise": "standard deviation on the 8-bit scale, shared across RGB channels"},
        "noise_pairing": "same underlying exact-image noise across strengths and backbones",
        "test_unit": "distinct exact test image; repeats replayed in their archived order and collapsed for metrics",
        "primary_endpoint": "balanced accuracy change from clean, on the same test images",
        "interval": "pointwise paired bootstrap, stratified by image class",
        "bootstrap_replicates": BOOTSTRAPS,
        "clean_replay_gate": {"min_argmax_agreement": 0.995, "max_mean_probability_error": 0.001},
        "source_library_sha256": sha256(lib_dir / "mira_rev_lib.py"),
    }
    path = output / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(protocol)):
        raise ValueError("The output directory belongs to a different robustness protocol")
    atomic_json(path, protocol)
    print(f"Frozen classifier stress test on {torch.cuda.get_device_name()} with {len(specs)} conditions", flush=True)
    results = []
    for task in tasks:
        run, cache = input_files(root, task)
        rows, previous = classify_manifest(root, task, run, cache)
        if args.smoke:
            indices = sorted(rows.groupby("y_true", sort=False).head(16).index)
            rows = rows.iloc[indices].reset_index(drop=True)
            previous = {key: frame.iloc[indices].reset_index(drop=True) for key, frame in previous.items()}
        for model in models:
            results.extend(run_model(lib, output, task, model, run, rows, previous[model], specs, args.smoke))
    atomic_json(output / "summary.json", results)
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
