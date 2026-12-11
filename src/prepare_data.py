"""
prepare_data.py
----------------
Converts the raw burn-wound dataset into a classification-ready folder
structure:

    data/processed/train/first_degree/*.jpg
    data/processed/train/second_degree/*.jpg
    data/processed/train/third_degree/*.jpg
    data/processed/val/...
    data/processed/test/...

INPUT LAYOUT: this version expects a single FLAT folder containing both
images and their matching YOLO-format label .txt files side by side,
e.g.:

    data/raw/archive/
    ├── img97.jpg
    ├── img97.txt      # YOLO label: "<class_id> x y w h" per line
    ├── img98.jpg
    ├── img98.txt
    └── ...

(class_id 0/1/2 = first/second/third degree). If your export instead
has separate images/ and labels/ subfolders, pass --raw-images and
--raw-labels pointing at each; the matching logic (same filename stem)
is unchanged either way.

If an image's YOLO label file contains multiple burn regions of
different classes, we assign the image to its MOST SEVERE class
(third > second > first) — for triage purposes, a photo containing
any third-degree tissue should be flagged as third-degree overall.

Splits are stratified by class and, where filename patterns suggest
multiple images/angles of the same patient/wound, you should extend
`get_group_id()` below to prevent leakage across splits — with a
web-scraped Kaggle set there's usually no such metadata, so we fall
back to a per-image random split (documented as a limitation).
"""

import shutil
import random
import argparse
from pathlib import Path
from collections import Counter

RANDOM_SEED = 42
CLASS_NAMES = {0: "first_degree", 1: "second_degree", 2: "third_degree"}
SEVERITY_ORDER = [2, 1, 0]  # third > second > first, for multi-label images

# Default: one flat folder holding both images and .txt labels together.
RAW_DIR = Path("data/raw/archive")
RAW_IMAGES_DIR = RAW_DIR
RAW_LABELS_DIR = RAW_DIR
PROCESSED_DIR = Path("data/processed")

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def get_group_id(image_path: Path) -> str:
    """
    Returns a grouping key used to prevent the same underlying wound/
    patient from leaking across train/val/test. Default: no grouping
    info available, each image is its own group (documented limitation).
    If your dataset has patient IDs or multiple angles per wound encoded
    in the filename (e.g. 'patientA_1.jpg', 'patientA_2.jpg'), parse the
    shared prefix here instead.
    """
    return image_path.stem


def most_severe_class(label_file: Path) -> int:
    """Reads a YOLO label file and returns the most severe class id present."""
    classes_present = set()
    with open(label_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            class_id = int(line.split()[0])
            classes_present.add(class_id)

    if not classes_present:
        return None

    for severity_class in SEVERITY_ORDER:
        if severity_class in classes_present:
            return severity_class
    return None


def collect_labeled_images():
    """
    Pairs each image with its most-severe class label. Works whether
    images/labels live in the same flat folder (matched by filename
    stem) or in separate --raw-images / --raw-labels folders.
    """
    image_extensions = {".jpg", ".jpeg", ".png"}
    labeled = []  # list of (image_path, class_id)
    skipped_no_label = 0
    skipped_bad_label = 0

    image_paths = sorted(
        p for p in RAW_IMAGES_DIR.iterdir()
        if p.suffix.lower() in image_extensions
    )

    for image_path in image_paths:
        label_path = RAW_LABELS_DIR / f"{image_path.stem}.txt"
        if not label_path.exists():
            skipped_no_label += 1
            continue

        class_id = most_severe_class(label_path)
        if class_id is None:
            skipped_bad_label += 1
            continue

        labeled.append((image_path, class_id))

    if skipped_no_label:
        print(f"Note: skipped {skipped_no_label} images with no matching .txt label file.")
    if skipped_bad_label:
        print(f"Note: skipped {skipped_bad_label} images whose label file was empty/unparseable.")

    return labeled


def stratified_split(labeled_images):
    """Splits (image_path, class_id) pairs into train/val/test, stratified by class."""
    random.seed(RANDOM_SEED)
    by_class = {0: [], 1: [], 2: []}
    for image_path, class_id in labeled_images:
        by_class[class_id].append(image_path)

    split_result = {"train": [], "val": [], "test": []}

    for class_id, paths in by_class.items():
        paths = paths.copy()
        random.shuffle(paths)
        n = len(paths)
        n_train = int(n * SPLIT_RATIOS["train"])
        n_val = int(n * SPLIT_RATIOS["val"])

        split_result["train"] += [(p, class_id) for p in paths[:n_train]]
        split_result["val"] += [(p, class_id) for p in paths[n_train:n_train + n_val]]
        split_result["test"] += [(p, class_id) for p in paths[n_train + n_val:]]

    return split_result


def materialize_split(split_result):
    """Copies images into data/processed/<split>/<class_name>/ folders."""
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    for split_name, items in split_result.items():
        for image_path, class_id in items:
            class_name = CLASS_NAMES[class_id]
            dest_dir = PROCESSED_DIR / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, dest_dir / image_path.name)


def print_summary(split_result):
    print("\n=== Dataset summary ===")
    for split_name, items in split_result.items():
        counts = Counter(CLASS_NAMES[c] for _, c in items)
        total = sum(counts.values())
        print(f"{split_name:5s} ({total:4d} images): "
              + ", ".join(f"{name}={counts.get(name, 0)}" for name in CLASS_NAMES.values()))
    print("========================\n")


def main():
    global RAW_IMAGES_DIR, RAW_LABELS_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-images", type=str, default=str(RAW_IMAGES_DIR),
        help="Folder containing the images. Default: data/raw/archive (flat folder)."
    )
    parser.add_argument(
        "--raw-labels", type=str, default=str(RAW_LABELS_DIR),
        help="Folder containing matching .txt YOLO labels. Default: same flat folder as --raw-images."
    )
    args = parser.parse_args()

    RAW_IMAGES_DIR = Path(args.raw_images)
    RAW_LABELS_DIR = Path(args.raw_labels)

    if not RAW_IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Couldn't find {RAW_IMAGES_DIR}. Unzip your dataset so it lives at "
            f"data/raw/archive/ (images and .txt labels together), or point "
            f"--raw-images / --raw-labels at wherever you put it."
        )

    print("Reading labels and picking most-severe class per image...")
    labeled_images = collect_labeled_images()
    print(f"Found {len(labeled_images)} usable labeled images.")

    if len(labeled_images) == 0:
        raise RuntimeError("No labeled images found — check your raw data paths and label format.")

    split_result = stratified_split(labeled_images)
    materialize_split(split_result)
    print_summary(split_result)
    print(f"Done. Classification-ready data written to {PROCESSED_DIR}/")


if __name__ == "__main__":
    main()
