"""Verify paired discrimination of fixed MIRA full-run predictions on CPU."""

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


MODELS = ("resnet18", "densenet121")
SPLITS = ("train", "val", "test")
PNEUMONIA = "pneumoniamnist"
PNEUMONIA_CLASSES = ("normal", "pneumonia")
PNEUMONIA_TOTALS = {"train": 4708, "val": 524, "test": 624}
PNEUMONIA_MD5 = "d6a3c71de1b945ea11211b03746c1fe1"
KVASIR_TOTALS = {
    "kvasir_landmarks": 4104,
    "kvasir_pathological": 2642,
    "kvasir_quality": 1925,
    "kvasir_therapeutic": 1991,
}
BOOTSTRAP_BATCH = 256
SENSITIVITY_MINIMUMS = (5, 10)
BASIC_COLUMNS = ["split", "image_id", "label"]


def fingerprint(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"name": path.name, "sha256": digest}


def check_manifest(frame, expected):
    if frame[BASIC_COLUMNS + ["sha256"]].isna().any().any():
        raise ValueError("Incomplete image manifest")
    if frame.image_id.duplicated().any() or set(frame.split) != set(SPLITS) or len(frame) != expected:
        raise ValueError("Unexpected image manifest coverage")
    if not frame.sha256.str.fullmatch("[0-9a-f]{64}").all():
        raise ValueError("Malformed image SHA-256")


def audit_exact_images(source, train_used):
    hashes = {
        split: set(source.loc[source.split.eq(split), "sha256"])
        for split in SPLITS
    }
    test = source[source.split.eq("test")]
    actual_train = set(train_used.sha256)
    pairwise = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = hashes[left] & hashes[right]
        pairwise[f"{left}-{right}"] = {
            "shared_exact_images": len(shared),
            f"{left}_rows_matching": int((source.split.eq(left) & source.sha256.isin(shared)).sum()),
            f"{right}_rows_matching": int((source.split.eq(right) & source.sha256.isin(shared)).sum()),
        }
    test_hashes = hashes["test"]
    return {
        "source_rows": {split: int(source.split.eq(split).sum()) for split in SPLITS},
        "source_exact_duplicate_rows": {
            split: int(source.split.eq(split).sum()) - len(hashes[split]) for split in SPLITS
        },
        "source_pairwise": pairwise,
        "train_rows_used": len(train_used),
        "train_used_distinct_exact_images": len(actual_train),
        "train_used_val_shared_exact_images": len(actual_train & hashes["val"]),
        "train_used_test_shared_exact_images": len(actual_train & test_hashes),
        "test_rows_matching_train_used": int(test.sha256.isin(actual_train).sum()),
        "test_rows_matching_train_used_or_val": int(test.sha256.isin(actual_train | hashes["val"]).sum()),
        "test_distinct_exact_images": len(test_hashes),
        "test_groups_with_conflicting_labels": int(test.groupby("sha256").label.nunique().gt(1).sum()),
    }


def pneumonia_manifest(npz, train_cache):
    with npz.open("rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != PNEUMONIA_MD5:
            raise ValueError("PneumoniaMNIST 224px archive checksum mismatch")
    frames = []
    with np.load(npz, allow_pickle=False) as archive:
        for split, count in PNEUMONIA_TOTALS.items():
            images = archive[f"{split}_images"]
            labels = archive[f"{split}_labels"].reshape(-1)
            if images.shape != (count, 224, 224) or images.dtype != np.uint8:
                raise ValueError(f"Unexpected PneumoniaMNIST image array for {split}")
            if len(labels) != count or set(labels) != {0, 1}:
                raise ValueError(f"Unexpected PneumoniaMNIST labels for {split}")
            frames.append(pd.DataFrame({
                "split": split,
                "image_id": [f"{split}_{index:05d}" for index in range(count)],
                "label": [PNEUMONIA_CLASSES[label] for label in labels],
                "sha256": [hashlib.sha256(image).hexdigest() for image in images],
            }))
    source = pd.concat(frames, ignore_index=True)
    check_manifest(source, sum(PNEUMONIA_TOTALS.values()))

    # Match the runner's deterministic training selection to the saved cache index.
    protected = set(source.loc[source.split.ne("train"), "sha256"])
    train = source[source.split.eq("train") & ~source.sha256.isin(protected)]
    train = train.drop_duplicates("sha256", keep="first")
    cache = pd.read_csv(train_cache)
    # PureWindowsPath accepts both separator styles, even when running elsewhere.
    cached_ids = cache.path.map(lambda value: PureWindowsPath(value).stem)
    if not cache.readable.eq(1).all() or cached_ids.duplicated().any() or set(cached_ids) != set(train.image_id):
        raise ValueError("PneumoniaMNIST training selection does not match the saved cache index")
    return source, train


def kvasir_manifest(run, task, hashes):
    split_path = run / "splits" / f"{task}_split.csv"
    split = pd.read_csv(split_path, dtype={"image_id": str})
    entries = hashes.loc[hashes.task.eq(task), BASIC_COLUMNS + ["sha256"]]
    check_manifest(entries, KVASIR_TOTALS[task])
    # Keep the notebook assignment and require exact image/label/split coverage in the hash manifest.
    if len(split) != len(entries) or split.image_id.duplicated().any():
        raise ValueError(f"Unexpected Hyper-Kvasir split size or repeated IDs for {task}")
    split = split.merge(entries, how="left", on=BASIC_COLUMNS, validate="one_to_one")
    check_manifest(split, KVASIR_TOTALS[task])
    return split, fingerprint(split_path)


def read_pair(run, task, test):
    truth = test.set_index("image_id").sort_index()
    classes = tuple(sorted(truth.label.unique()))
    prob_columns = [f"prob_{label}" for label in classes]
    scores = {}
    predicted = {}
    fingerprints = {}
    for model in MODELS:
        path = run / "predictions" / f"{task}__{model}__test.csv"
        prediction = pd.read_csv(path, dtype={"image_id": str}).set_index("image_id")
        if not prediction.index.is_unique or set(prediction.index) != set(truth.index):
            raise ValueError(f"Prediction IDs do not cover the complete holdout for {task}, {model}")
        prediction = prediction.loc[truth.index]
        if not prediction.y_true.eq(truth.label).all() or set(prediction.y_pred) - set(classes):
            raise ValueError(f"Unexpected labels for {task}, {model}")
        if set(prob_columns) != {name for name in prediction if name.startswith("prob_")}:
            raise ValueError(f"Unexpected probability columns for {task}, {model}")
        prob = prediction[prob_columns].to_numpy(dtype=float)
        if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
            raise ValueError(f"Invalid class probabilities for {task}, {model}")
        y_pred = pd.Categorical(prediction.y_pred, categories=classes).codes
        if not np.allclose(prob.sum(axis=1), 1.0, rtol=0, atol=1e-5):
            raise ValueError(f"Class probabilities do not sum to one for {task}, {model}")
        if np.any(prob.max(axis=1) != prob[np.arange(len(prob)), y_pred]):
            raise ValueError(f"Predicted class is not a maximum-probability class for {task}, {model}")
        scores[model] = prob
        predicted[model] = y_pred
        fingerprints[model] = fingerprint(path)
    return truth, classes, scores, predicted, fingerprints


class WeightedAuc:
    """Evaluate one-vs-rest AUC with integer row multiplicities and half credit for ties."""

    def __init__(self, labels, scores):
        self.order = np.argsort(scores, kind="stable")
        self.positive = labels[self.order]
        ordered_scores = scores[self.order]
        self.tie_starts = np.r_[0, np.flatnonzero(np.diff(ordered_scores)) + 1]

    def evaluate(self, weights):
        ordered = weights[:, self.order]
        positive = np.add.reduceat(ordered * self.positive, self.tie_starts, axis=1)
        negative = np.add.reduceat(ordered * ~self.positive, self.tie_starts, axis=1)
        negative_before = np.cumsum(negative, axis=1) - negative
        wins = (positive * (negative_before + 0.5 * negative)).sum(axis=1)
        return wins / (positive.sum(axis=1) * negative.sum(axis=1))


def summarize_metrics(weights, aucs, truth, predicted, classes):
    result = {model: {} for model in MODELS}
    for model in MODELS:
        recalls = []
        areas = []
        for index, label in enumerate(classes):
            positive = truth == index
            positives = weights[:, positive]
            recall = positives[:, predicted[model][positive] == index].sum(axis=1) / positives.sum(axis=1)
            area = aucs[model][label].evaluate(weights)
            result[model][("recall", label)] = recall
            result[model][("auc_ovr", label)] = area
            recalls.append(recall)
            areas.append(area)
        result[model][("balanced_accuracy", "")] = np.mean(recalls, axis=0)
        result[model][("macro_auc_ovr", "")] = np.mean(areas, axis=0)
    return result


def bootstrap_batches(truth_frame, labels, rng, replicates):
    clusters, shared = pd.factorize(truth_frame.sha256, sort=True)
    cluster_labels = np.full(len(shared), -1, dtype=int)
    cluster_labels[clusters] = labels
    if not np.array_equal(labels, cluster_labels[clusters]):
        raise ValueError("A test exact-image cluster spans multiple class strata")
    strata = [np.flatnonzero(cluster_labels == label) for label in np.unique(labels)]
    for start in range(0, replicates, BOOTSTRAP_BATCH):
        size = min(BOOTSTRAP_BATCH, replicates - start)
        weights = np.empty((size, len(shared)), dtype=np.int64)
        for ids in strata:
            count = len(ids)
            weights[:, ids] = rng.multinomial(count, np.full(count, 1 / count), size=size)
        yield weights[:, clusters]


def add_sparse_class_sensitivity(point, draws, class_counts):
    labels_in_mean = {}
    for minimum in SENSITIVITY_MINIMUMS:
        labels = [label for label, count in class_counts.items() if count >= minimum]
        if not 2 <= len(labels) < len(class_counts):
            continue
        key = (f"macro_auc_ovr_min_{minimum}_positive_images", "")
        included_aucs = [("auc_ovr", label) for label in labels]
        for model in MODELS:
            point[model][key] = np.mean([point[model][auc] for auc in included_aucs], axis=0)
        draws[key] = np.mean([draws[auc] for auc in included_aucs], axis=0)
        labels_in_mean[key] = labels
    return labels_in_mean


def compare(run, task, source, train, rng, replicates):
    audit = audit_exact_images(source, train)
    if audit["test_rows_matching_train_used_or_val"]:
        raise ValueError(f"Exact train/validation overlap with test prevents inference for {task}")
    if audit["test_groups_with_conflicting_labels"]:
        raise ValueError(f"A test exact-image cluster spans multiple class strata for {task}")
    test = source[source.split.eq("test")]
    frame, classes, scores, predicted, files = read_pair(run, task, test)
    truth = pd.Categorical(frame.label, categories=classes).codes
    aucs = {
        model: {label: WeightedAuc(truth == index, scores[model][:, index]) for index, label in enumerate(classes)}
        for model in MODELS
    }
    point = summarize_metrics(np.ones((1, len(truth)), dtype=np.int64), aucs, truth, predicted, classes)
    for model in MODELS:
        for index, label in enumerate(classes):
            reference = roc_auc_score(truth == index, scores[model][:, index])
            if not np.isclose(point[model][("auc_ovr", label)][0], reference, rtol=0, atol=1e-12):
                raise ValueError(f"AUC reference mismatch for {task}, {model}, {label}")

    baseline, challenger = MODELS
    bootstrap = {key: [] for key in point[baseline]}
    for weights in bootstrap_batches(frame, truth, rng, replicates):
        batch = summarize_metrics(weights, aucs, truth, predicted, classes)
        for key in bootstrap:
            bootstrap[key].append(batch[challenger][key] - batch[baseline][key])

    draws_by_metric = {key: np.concatenate(batches) for key, batches in bootstrap.items()}
    class_counts = frame.groupby("label").sha256.nunique().to_dict()
    class_rows = frame.label.value_counts()
    sensitivity = add_sparse_class_sensitivity(point, draws_by_metric, class_counts)
    macro_sizes = {key: len(labels) for key, labels in sensitivity.items()}
    macro_sizes[("macro_auc_ovr", "")] = len(classes)
    primary_key = ("auc_ovr", "pneumonia") if task == PNEUMONIA else ("macro_auc_ovr", "")
    metrics = []
    for metric, label in [primary_key, *(key for key in draws_by_metric if key != primary_key)]:
        key = (metric, label)
        left, right = (float(point[model][key][0]) for model in MODELS)
        delta = right - left
        draws = draws_by_metric[key]
        low, high = np.quantile(draws, [0.025, 0.975])
        row = {
            "task": task,
            "metric": metric,
            "class": label,
            "primary": key == primary_key,
            "test_rows": len(frame),
            "test_exact_units": frame.sha256.nunique(),
            "positive_rows": int(class_rows[label]) if label else None,
            "positive_exact_units": class_counts[label] if label else None,
            "classes_in_macro_average": macro_sizes.get(key),
            baseline: left,
            challenger: right,
            "delta": delta,
            "ci95_low": float(low),
            "ci95_high": float(high),
            "p_raw": None,
            "p_holm": None,
        }
        if key == primary_key:
            # Approximate the null by centering the paired bootstrap differences at zero.
            outside = np.count_nonzero(np.abs(draws - delta) >= abs(delta) - 1e-15)
            row["p_raw"] = (outside + 1) / (replicates + 1)
        metrics.append(row)
    return {
        "exact_image_audit": audit,
        "predictions": files,
        "test_exact_images_by_class": class_counts,
        "sensitivity_labels_in_macro_average": {metric: labels for (metric, _), labels in sensitivity.items()},
        "metrics": metrics,
    }


def apply_holm(tasks):
    primary = [result["metrics"][0] for result in tasks.values()]
    largest = 0.0
    for rank, row in enumerate(sorted(primary, key=lambda item: item["p_raw"])):
        largest = max(largest, min(1.0, (len(primary) - rank) * row["p_raw"]))
        row["p_holm"] = largest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pneumonia-run", type=Path, required=True, help="Full-run PneumoniaMNIST directory")
    parser.add_argument("--pneumonia-npz", type=Path, required=True, help="Official PneumoniaMNIST 224px archive")
    parser.add_argument("--kvasir-run", type=Path, required=True, help="Hyper-Kvasir full-run directory with splits")
    parser.add_argument("--kvasir-hashes", type=Path, required=True, help="Saved Hyper-Kvasir decoded RGB manifest")
    parser.add_argument("--output-prefix", type=Path, default=Path(__file__).with_name("comparison_results"))
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    if args.replicates < 2000:
        parser.error("--replicates must be at least 2000")

    report = {
        "protocol": {
            "design": "Retrospective paired reanalysis of fixed models on the existing test predictions. Original performance summaries were already available.",
            "primary_family": {PNEUMONIA: "positive pneumonia ROC AUC", **dict.fromkeys(KVASIR_TOTALS, "macro one-vs-rest ROC AUC")},
            "primary_null": "DenseNet121 minus ResNet18 ROC AUC is zero, two-sided for each task",
            "p_value": "Approximate centered paired bootstrap tail probability with a plus-one Monte Carlo correction",
            "multiplicity": "Holm adjustment across five taskwise primary p-values, familywise alpha 0.05",
            "ci95": "Unadjusted percentile interval of paired differences, estimated separately from the centered bootstrap test",
            "resampling": "Resample exact-content groups with replacement within each true class. Keep all rows in sampled groups, with the same sampled weights for both models.",
            "sparse_strata": "Strata with one exact image cannot contribute within-class sampling variability. Interpret intervals and p-values for sparse classes and class averages cautiously.",
            "scope": "Conditional on the fitted models and saved holdouts. Resampling units are exact-image groups because patient or procedure identifiers are unavailable. Exact-image matching cannot assess near duplicates, shared patients or procedures, or generalization to new cohorts.",
            "point_metrics": "All test rows contribute. AUC uses saved probabilities and gives half credit to ties. Balanced accuracy is mean class recall of the saved predicted labels.",
            "secondary_metrics": "Descriptive per-class one-vs-rest AUC and recall, balanced accuracy, and any macro AUC outside the primary family",
            "sparse_class_sensitivity": "Exploratory macro AUC restricted to classes with at least 5 or 10 distinct positive test images. Each per-class AUC retains all the original test negatives. The sensitivity leaves the five primary hypotheses unchanged.",
            "kvasir_hash_method": "Existing SHA-256 manifest of width and height as big-endian uint32 values followed by decoded RGB bytes",
            "pneumonia_hash_method": "SHA-256 of the fixed-shape 224 by 224 uint8 arrays from the official archive",
            "seed": args.seed,
            "replicates": args.replicates,
        },
        "sources": {},
        "pooled_kvasir_exact_image_audit": {},
        "tasks": {},
    }
    sources, tasks = report["sources"], report["tasks"]
    rng = np.random.default_rng(args.seed)
    train_cache = args.pneumonia_run / "cache" / "train_cache_index.csv"
    pneumonia, train = pneumonia_manifest(args.pneumonia_npz, train_cache)
    sources["pneumonia_archive"] = {**fingerprint(args.pneumonia_npz), "publisher_md5": PNEUMONIA_MD5}
    sources["pneumonia_train_cache"] = fingerprint(train_cache)
    tasks[PNEUMONIA] = compare(args.pneumonia_run, PNEUMONIA, pneumonia, train, rng, args.replicates)

    hashes = pd.read_csv(args.kvasir_hashes, dtype={"image_id": str, "sha256": str})
    if set(hashes.task) != set(KVASIR_TOTALS) or len(hashes) != sum(KVASIR_TOTALS.values()):
        raise ValueError("Unexpected combined Hyper-Kvasir manifest coverage")
    sources["kvasir_hash_manifest"] = fingerprint(args.kvasir_hashes)
    kvasir_train = hashes[hashes.split.eq("train")]
    report["pooled_kvasir_exact_image_audit"] = audit_exact_images(hashes, kvasir_train)
    report["pooled_kvasir_exact_image_audit"]["shared_exact_images_across_tasks"] = int(
        hashes.groupby("sha256").task.nunique().gt(1).sum()
    )
    sources["kvasir_splits"] = {}
    for task in KVASIR_TOTALS:
        kvasir, manifest = kvasir_manifest(args.kvasir_run, task, hashes)
        sources["kvasir_splits"][task] = manifest
        tasks[task] = compare(args.kvasir_run, task, kvasir, kvasir[kvasir.split.eq("train")], rng, args.replicates)

    apply_holm(tasks)
    args.output_prefix.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = [row for task in tasks.values() for row in task["metrics"]]
    pd.DataFrame(rows).to_csv(args.output_prefix.with_suffix(".csv"), index=False, float_format="%.10g")
    for task in tasks.values():
        print(json.dumps(task["metrics"][0], allow_nan=False))


if __name__ == "__main__":
    main()
