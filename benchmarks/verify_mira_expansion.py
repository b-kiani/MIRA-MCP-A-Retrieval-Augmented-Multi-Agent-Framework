import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent
BOOTSTRAPS = 2000
SEED = 42


def interval(point, replicates):
    lower, upper = np.percentile(replicates, (2.5, 97.5))
    return {"estimate": float(point), "lower_95": float(lower), "upper_95": float(upper)}


def verify_pneumonia(rng):
    base = ROOT / "mira-additional-runs" / "pneumoniamnist_full"
    if not (base / "summary.json").exists():
        return None
    summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "full"
    test_images = np.load(ROOT / "mira-additional-inputs" / "pneumoniamnist" / "test_images.npy", mmap_mode="r")
    hashes = {f"test_{i:05d}": hashlib.sha256(img).hexdigest() for i, img in enumerate(test_images)}
    expected_unique_auc = {item["model"]: item["unique_test_auc"] for item in summary["models"]}
    scores = {}
    for name in ("resnet18", "densenet121"):
        frame = pd.read_csv(base / "predictions" / f"pneumoniamnist__{name}__test.csv")
        assert frame.image_id.is_unique and set(frame.image_id) == set(hashes)
        frame = frame.sort_values("image_id").reset_index(drop=True)
        frame["hash"] = frame.image_id.map(hashes)
        assert frame.groupby("hash").y_true.nunique().le(1).all()
        scores[name] = frame.drop_duplicates("hash", keep="first")
    first, second = scores.values()
    assert first.image_id.equals(second.image_id) and first.y_true.equals(second.y_true)
    label = first.y_true.eq("pneumonia").to_numpy()
    strata = [np.flatnonzero(label == value) for value in (False, True)]
    assert all(len(group) for group in strata)
    predictions = np.column_stack([table.prob_pneumonia.to_numpy() for table in scores.values()])
    auc = roc_auc_score(label, predictions[:, 0]), roc_auc_score(label, predictions[:, 1])
    assert all(math.isclose(auc[i], expected_unique_auc[name]) for i, name in enumerate(scores))
    replicates = np.zeros((BOOTSTRAPS, 2))
    for index in range(BOOTSTRAPS):
        ids = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in strata])
        replicates[index] = [roc_auc_score(label[ids], probabilities[ids]) for probabilities in predictions.T]
    return {
        "official_test_rows": len(test_images), "unique_test_images": len(label),
        "unit": "distinct test image, stratified by label",
        "auc": {name: interval(auc[i], replicates[:, i]) for i, name in enumerate(scores)},
        "paired_resnet_minus_densenet_auc": interval(auc[0] - auc[1], replicates[:, 0] - replicates[:, 1]),
    }


def verify_segmentation(results, table, id_column, expected_ids, expected_dice, rng):
    if not results.is_file():
        return None
    metadata = json.loads(results.read_text(encoding="utf-8"))
    assert metadata["mode"] == "full"
    frame = pd.read_csv(table, dtype={id_column: str})
    assert frame[id_column].is_unique and set(frame[id_column]) == expected_ids
    values = frame[["dice_3d", "iou_3d"]].to_numpy()
    assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
    assert math.isclose(values[:, 0].mean(), expected_dice)
    ids = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    means = values[ids].mean(axis=1)
    return {
        "unit": id_column, "test_units": len(values),
        "dice": interval(values[:, 0].mean(), means[:, 0]),
        "iou": interval(values[:, 1].mean(), means[:, 1]),
    }


def verify_spleen(base, rng):
    results = base / "spleen_results.json"
    if not results.is_file():
        return None
    summary = json.loads(results.read_text(encoding="utf-8"))
    manifest = json.loads((base / "run_config.json").read_text(encoding="utf-8"))
    split = pd.DataFrame(manifest["cases"])
    assert split.case_id.is_unique and len(split) == 41
    assert split.split.value_counts().to_dict() == summary["cases"]
    test_cases = set(split.loc[split.split.eq("test"), "case_id"])
    return verify_segmentation(results, base / "spleen_test_per_case.csv", "case_id", test_cases, summary["dice_mean"], rng)


def verify_warsaw(base, rng):
    results = base / "results.json"
    if not results.is_file():
        return None
    summary = json.loads(results.read_text(encoding="utf-8"))
    split = pd.read_csv(base / "splits.csv", dtype=str)
    assert split.case_id.is_unique and split.groupby("patient_id").split.nunique().eq(1).all()
    test = split[split.split.eq("test")].set_index("case_id").patient_id.sort_index()
    case_scores = pd.read_csv(base / "test_per_case.csv", dtype={"case_id": str, "patient_id": str})
    assert case_scores.set_index("case_id").patient_id.sort_index().equals(test)
    patient_summary = summary["per_patient_summary"]
    return verify_segmentation(results, base / "test_per_patient.csv", "patient_id", set(test), patient_summary["dice_3d_mean"], rng)


def main():
    rng = np.random.default_rng(SEED)
    spleen = ROOT / "mira-spleen" / "full"
    warsaw = ROOT / "mira-warsaw-full"
    report = {
        "pneumoniamnist": verify_pneumonia(rng),
        "msd_spleen": verify_spleen(spleen, rng),
        "warsaw": verify_warsaw(warsaw, rng),
    }
    serialized = json.dumps(report, indent=2, allow_nan=False)
    (ROOT / "mira-additional-runs" / "heldout_verification.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized, flush=True)
    missing = [name for name, result in report.items() if result is None]
    if missing:
        raise RuntimeError(f"Missing full benchmark outputs: {', '.join(missing)}")


if __name__ == "__main__":
    main()
