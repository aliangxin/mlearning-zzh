"""Split the fabric defect dataset into train / validation / test manifests.

The dataset is expected to have one sub-folder per class:

    Dataset/
      defect free/
      hole/
      ...

Images stay where they are. This script writes CSV manifests whose
``relative_path`` values are relative to the dataset root.

Group-aware splitting:
* identical files (same SHA-256) always stay in the same split;
* processed/copied variants such as ``10_processed (1)`` and ``10 - Copy``
  share a group with their base file;
* numbered slices like ``0001_000_00.png`` in ``defect free`` share a group
  by their ``0001_000`` prefix.

Example:
    python scripts/split_dataset.py --data-dir "C:\\path\\to\\Dataset" --output-dir data/splits

Sequential camera frames without duplicate/derived filename patterns are treated
as independent images. If you later obtain capture-session metadata, group by
that session ID instead for an even stricter split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NORMAL_CLASS_NAMES = {"defect free", "defect-free", "normal"}
RNG_SEED = 42
N_SPLITS = 5
# Each fold is about 20% of the data. Fold 0 -> test, fold 1 -> validation,
# folds 2-4 -> training (about 60%).
FOLD_TO_SPLIT = {0: "test", 1: "val", 2: "train", 3: "train", 4: "train"}


def normalize_stem(path: Path) -> str:
    """Return a filename-based group key, ignoring common copy/processed suffixes."""
    stem = re.sub(r"\s*\(\d+\)$", "", path.stem.strip(), flags=re.IGNORECASE)
    stem = re.sub(r"\s*-\s*copy(?:\s*\(\d+\))?$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_processed$", "", stem, flags=re.IGNORECASE)

    if path.parent.name.strip().casefold() == "defect free":
        match = re.match(r"^(\d+_\d+)_\d+$", stem)
        if match:
            stem = match.group(1)

    return stem.casefold()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def collect_images(data_dir: Path) -> list[dict[str, str]]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_dirs = sorted(
        (path for path in data_dir.iterdir() if path.is_dir()),
        key=lambda path: path.name.casefold(),
    )
    if not class_dirs:
        raise ValueError(f"No class folders found under: {data_dir}")

    records: list[dict[str, str]] = []
    for class_dir in class_dirs:
        image_paths = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not image_paths:
            continue

        class_name = class_dir.name.strip()
        label = "normal" if class_name.casefold() in NORMAL_CLASS_NAMES else "defect"
        for path in image_paths:
            records.append(
                {
                    "relative_path": path.relative_to(data_dir).as_posix(),
                    "label": label,
                    "class_name": class_name,
                    "source_path": str(path),
                }
            )

    if not records:
        raise ValueError(f"No supported images found under: {data_dir}")
    return records


def add_groups(records: list[dict[str, str]]) -> dict[str, int]:
    """Assign a group_id to every record using filename and file-content links."""
    uf = UnionFind(len(records))
    by_filename: dict[tuple[str, str], int] = {}
    by_hash: dict[str, int] = {}
    hash_to_classes: dict[str, set[str]] = defaultdict(set)
    hash_files: dict[str, int] = defaultdict(int)

    for index, record in enumerate(records):
        path = Path(record["source_path"])
        filename_key = (record["class_name"].casefold(), normalize_stem(path))
        if filename_key in by_filename:
            uf.union(index, by_filename[filename_key])
        else:
            by_filename[filename_key] = index

        digest = sha256_file(path)
        hash_to_classes[digest].add(record["class_name"])
        hash_files[digest] += 1
        if digest in by_hash:
            uf.union(index, by_hash[digest])
        else:
            by_hash[digest] = index

    conflicts = {
        digest: sorted(classes)
        for digest, classes in hash_to_classes.items()
        if len(classes) > 1
    }
    if conflicts:
        details = "; ".join(
            f"{digest[:10]} -> {classes}"
            for digest, classes in list(conflicts.items())[:3]
        )
        raise ValueError(
            "Some identical files appear under different class folders; "
            f"assign labels manually before splitting. Examples: {details}"
        )

    duplicate_counts = [count for count in hash_files.values() if count > 1]
    duplicate_groups = len(duplicate_counts)
    duplicate_files = sum(duplicate_counts)

    roots: dict[int, str] = {}
    for index in range(len(records)):
        root = uf.find(index)
        if root not in roots:
            roots[root] = f"g{len(roots) + 1:04d}"
        records[index]["group_id"] = roots[root]

    return {
        "group_count": len(roots),
        "duplicate_content_groups": duplicate_groups,
        "duplicate_content_files": duplicate_files,
    }


def write_summary(
    split_df: pd.DataFrame,
    output_dir: Path,
    seed: int,
    group_stats: dict[str, int],
) -> None:
    summary = (
        split_df.groupby(["split", "class_name", "label"], sort=False)
        .size()
        .reset_index(name="count")
    )
    summary.to_csv(output_dir / "split_summary.csv", index=False)

    by_split: dict[str, dict[str, object]] = {}
    for split in ("train", "val", "test"):
        part = split_df[split_df["split"] == split]
        by_split[split] = {
            "total": len(part),
            "normal": int((part["label"] == "normal").sum()),
            "defect": int((part["label"] == "defect").sum()),
            "classes": {
                str(name): int(count)
                for name, count in part["class_name"]
                .value_counts()
                .sort_index()
                .items()
            },
        }

    metadata = {
        "seed": seed,
        "split_method": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)",
        "fold_to_split": {str(key): value for key, value in FOLD_TO_SPLIT.items()},
        "image_count": len(split_df),
        "class_count": int(split_df["class_name"].nunique()),
        "group_count": group_stats["group_count"],
        "duplicate_content_groups": group_stats["duplicate_content_groups"],
        "duplicate_content_files": group_stats["duplicate_content_files"],
        "counts": by_split,
    }
    (output_dir / "split_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/Dataset"),
        help="Dataset root (contains one sub-folder per class).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/splits"),
        help="Directory in which to write train.csv, val.csv, test.csv.",
    )
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    records = collect_images(data_dir)
    group_stats = add_groups(records)
    df = pd.DataFrame(records).drop(columns=["source_path"])

    if df["label"].nunique() != 2:
        raise ValueError("Expected both normal and defect classes.")

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=args.seed,
    )
    fold_ids = np.full(len(df), -1, dtype=int)
    for fold, (_, held_out_indices) in enumerate(
        splitter.split(df, df["class_name"], df["group_id"])
    ):
        fold_ids[held_out_indices] = fold
    if (fold_ids < 0).any():
        raise RuntimeError("Some images were not assigned to a fold.")

    df["split"] = [FOLD_TO_SPLIT[int(fold)] for fold in fold_ids]
    df = df.sort_values(["class_name", "relative_path"]).reset_index(drop=True)

    for split in ("val", "test"):
        missing = set(df["class_name"]) - set(
            df.loc[df["split"] == split, "class_name"]
        )
        if missing:
            raise ValueError(f"{split} split is missing classes: {sorted(missing)}")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        part = df[df["split"] == split].drop(columns=["split"])
        part.to_csv(output_dir / f"{split}.csv", index=False)

    write_summary(df, output_dir, args.seed, group_stats)

    print(f"Dataset: {data_dir}")
    print(
        f"Images: {len(df)}, classes: {df['class_name'].nunique()}, groups: {group_stats['group_count']}"
    )
    print(
        "Exact duplicate groups: "
        f"{group_stats['duplicate_content_groups']} "
        f"({group_stats['duplicate_content_files']} files)"
    )
    print()
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0).to_string())
    print()
    print(pd.read_csv(output_dir / "split_summary.csv").to_string(index=False))
    print()
    print(f"Wrote manifests to: {output_dir}")


if __name__ == "__main__":
    main()
