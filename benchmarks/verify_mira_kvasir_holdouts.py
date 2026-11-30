"""Verify exact-image splits and paired Hyper-Kvasir prediction manifests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent / "mira-kvasir-full"
RUN = ROOT / "full"


def main():
    audit = json.loads((ROOT / "decoded_image_overlap_audit.json").read_text(encoding="utf-8"))
    hashes = pd.read_csv(ROOT / "decoded_image_shas.csv", dtype=str)
    assert not hashes.duplicated(["task", "image_id"]).any()

    verified = {}
    for task, audit_counts in audit["tasks"].items():
        task_hashes = hashes[hashes.task.eq(task)]
        manifest = pd.read_csv(RUN / "splits" / f"{task}_split.csv", dtype=str)
        identity = ["image_id", "label", "split"]
        assert manifest.image_id.is_unique
        expected_rows = manifest[identity].sort_values("image_id").reset_index(drop=True)
        hashed_rows = task_hashes[identity].sort_values("image_id").reset_index(drop=True)
        assert expected_rows.equals(hashed_rows)
        assert manifest.split.value_counts().to_dict() == audit_counts["rows"]
        assert task_hashes.sha256.nunique() == audit_counts["distinct_images"]
        overlaps = int(task_hashes.groupby("sha256").split.nunique().gt(1).sum())
        assert overlaps == audit_counts["cross_split_groups"]

        holdout = manifest[manifest.split.eq("test")].set_index("image_id").label.sort_index()
        classes = sorted(manifest.label.unique())
        all_scores = {}
        for backbone in ("resnet18", "densenet121"):
            scores = pd.read_csv(RUN / "predictions" / f"{task}__{backbone}__test.csv", dtype={"image_id": str})
            assert scores.image_id.is_unique
            scores = scores.set_index("image_id").sort_index()
            assert scores.y_true.rename("label").equals(holdout)
            probs = scores[[f"prob_{label}" for label in classes]].to_numpy()
            assert np.isfinite(probs).all() and np.allclose(probs.sum(axis=1), 1.0)
            y = scores.y_true.map({label: i for i, label in enumerate(classes)}).to_numpy()
            if len(classes) == 2:
                auc = roc_auc_score(y == 0, probs[:, 0])
            else:
                auc = roc_auc_score(y, probs, multi_class="ovr", average="macro")
            all_scores[backbone] = round(float(auc), 4)
        verified[task] = {
            "test_images": len(holdout),
            "exact_image_overlaps_between_splits": overlaps,
            "macro_auc": all_scores,
        }

    report = {"exact_decoded_images": hashes.sha256.nunique(), "tasks": verified}
    serialized = json.dumps(report, indent=2, allow_nan=False)
    (ROOT / "heldout_verification.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized, flush=True)


if __name__ == "__main__":
    main()
