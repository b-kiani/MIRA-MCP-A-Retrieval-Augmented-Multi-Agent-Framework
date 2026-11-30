"""Audit exact RGB duplicates in the saved Hyper-Kvasir notebook splits."""

import argparse
import csv
import hashlib
import json
import struct
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from PIL import Image


RUN = Path(__file__).resolve().parent / "mira-kvasir-full"
IMAGE_ROOT = Path.home() / "Documents" / "Datasets" / "MIRA-MCP" / "Hyper_Kvasir" / "labeled-images"
TASK_COUNTS = {
    "kvasir_landmarks": 4104,
    "kvasir_pathological": 2642,
    "kvasir_quality": 1925,
    "kvasir_therapeutic": 1991,
}
SPLITS = ("train", "val", "test")
CSV_NAME = "decoded_image_shas.csv"
JSON_NAME = "decoded_image_overlap_audit.json"


def hash_image(path):
    with Image.open(path) as source:
        rgb = source.convert("RGB")
    digest = hashlib.sha256(struct.pack(">II", *rgb.size))
    digest.update(rgb.tobytes())
    return {"width": rgb.width, "height": rgb.height, "sha256": digest.hexdigest()}


def read_and_hash_task(task, expected, root):
    with (RUN / "full" / "splits" / f"{task}_split.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    counts = Counter(row["split"] for row in rows)
    if len(rows) != expected or set(counts) != set(SPLITS) or len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected image inventory for {task}")
    results = []
    for row in rows:
        path = Path(row["path"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"Hyper-Kvasir split points outside the staged image root: {path}")
        results.append({
            "task": task, "split": row["split"], "label": row["label"], "image_id": row["image_id"],
            **hash_image(path),
        })
    return results


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["sha256"]].append(row)

    by_split = Counter(row["split"] for row in rows)
    overlap = {f"{a}-{b}": Counter() for a, b in combinations(SPLITS, 2)}
    cross_split_groups = cross_split_label_conflicts = 0
    test_with_fit_overlap = test_only_conflict_groups = test_only_duplicates = 0
    for group in groups.values():
        if len(group) < 2:
            continue
        splits = defaultdict(list)
        for row in group:
            splits[row["split"]].append(row)
        if len(splits) > 1:
            conflict = len({row["label"] for row in group}) > 1
            cross_split_groups += 1
            cross_split_label_conflicts += conflict
            for a, b in combinations(SPLITS, 2):
                if a in splits and b in splits:
                    counter = overlap[f"{a}-{b}"]
                    counter["sha_groups"] += 1
                    counter[a + "_images"] += len(splits[a])
                    counter[b + "_images"] += len(splits[b])
                    counter["conflicting_label_groups"] += len({row["label"] for row in splits[a] + splits[b]}) > 1
            if "test" in splits:
                test_with_fit_overlap += len(splits["test"])
        elif "test" in splits:
            test_only_duplicates += len(group) - 1
            test_only_conflict_groups += len({row["label"] for row in group}) > 1

    return {
        "rows": dict(by_split),
        "distinct_images": len(groups),
        "duplicate_groups": sum(len(group) > 1 for group in groups.values()),
        "cross_split_groups": cross_split_groups,
        "cross_split_label_conflicts": cross_split_label_conflicts,
        "pairwise": {
            f"{a}-{b}": {
                key: overlap[f"{a}-{b}"][key]
                for key in ("sha_groups", a + "_images", b + "_images", "conflicting_label_groups")
            }
            for a, b in combinations(SPLITS, 2)
        },
        "test_images_matching_train_or_val": test_with_fit_overlap,
        "test_only_extra_duplicate_images": test_only_duplicates,
        "test_only_conflicting_label_groups": test_only_conflict_groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=IMAGE_ROOT)
    args = parser.parse_args()
    root = args.dataset.resolve(strict=True)

    summary = {"method": "SHA-256 of big-endian uint32 width and height followed by decoded RGB bytes", "tasks": {}}
    rows = []
    for task, expected in TASK_COUNTS.items():
        images = read_and_hash_task(task, expected, root)
        rows.extend(images)
        summary["tasks"][task] = summarize(images)
        print(task, json.dumps(summary["tasks"][task]), flush=True)
    summary["pooled_tasks"] = summarize(rows)
    groups = defaultdict(set)
    for row in rows:
        groups[row["sha256"]].add(row["task"])
    summary["shared_between_tasks_duplicate_groups"] = sum(len(tasks) > 1 for tasks in groups.values())

    csv_path = RUN / CSV_NAME
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    json_path = RUN / JSON_NAME
    temporary = json_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(json_path)
    print("pooled_tasks", json.dumps(summary["pooled_tasks"]), flush=True)
    print("shared_between_tasks_duplicate_groups", summary["shared_between_tasks_duplicate_groups"], flush=True)


if __name__ == "__main__":
    main()
