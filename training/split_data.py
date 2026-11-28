"""Create a leakage-free held-out test split and matching training splits.

Samples ``test_size`` pairs from the high-precision 8k paired dataset and
removes every entry sharing a test ``image_path`` or ``recipe_id`` from all
training datasets so evaluation has zero visual or textual leakage.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recipe_retrieval.paths import get_project_root

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATASETS = (
    "paired_dataset.json",
    "paired_dataset_8k.json",
    "paired_dataset_70k.json",
)


def split_datasets(
    data_dir: Path,
    source_file: str = "paired_dataset_8k.json",
    datasets_to_split: tuple[str, ...] = DEFAULT_DATASETS,
    test_size: int = 500,
    seed: int = 42,
) -> Path:
    """Create ``test_dataset.json`` and filtered ``*_train.json`` splits."""
    data_dir.mkdir(parents=True, exist_ok=True)
    source_path = data_dir / source_file
    if not source_path.exists():
        raise FileNotFoundError(f"Source dataset not found: {source_path}")

    with open(source_path, "r", encoding="utf-8") as handle:
        source_data = json.load(handle)

    if len(source_data) < test_size:
        raise ValueError(
            f"Requested test_size={test_size} exceeds available pairs ({len(source_data)})."
        )

    rng = random.Random(seed)
    test_data = rng.sample(source_data, test_size)
    test_image_paths = {item["image_path"] for item in test_data}
    test_recipe_ids = {str(item["recipe_id"]) for item in test_data}

    test_path = data_dir / "test_dataset.json"
    with open(test_path, "w", encoding="utf-8") as handle:
        json.dump(test_data, handle, indent=2)
    logger.info("Saved %d held-out test pairs to %s", len(test_data), test_path)

    for filename in datasets_to_split:
        src_path = data_dir / filename
        if not src_path.exists():
            logger.warning("Dataset %s not found; skipping.", src_path)
            continue

        with open(src_path, "r", encoding="utf-8") as handle:
            full_data = json.load(handle)

        train_data = [
            item
            for item in full_data
            if item["image_path"] not in test_image_paths
            and str(item["recipe_id"]) not in test_recipe_ids
        ]
        excluded = len(full_data) - len(train_data)

        out_path = data_dir / filename.replace(".json", "_train.json")
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(train_data, handle)
        logger.info(
            "Saved %d train pairs to %s (excluded %d overlapping pairs from %s)",
            len(train_data),
            out_path,
            excluded,
            filename,
        )

    return test_path


def parse_args() -> argparse.Namespace:
    root = get_project_root()
    parser = argparse.ArgumentParser(description="Create leakage-free train/test splits.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=root / "data/datasets",
        help="Directory containing paired dataset JSON files.",
    )
    parser.add_argument(
        "--source-file",
        default="paired_dataset_8k.json",
        help="High-precision dataset filename to sample the held-out test set from.",
    )
    parser.add_argument("--test-size", type=int, default=500, help="Number of test pairs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_datasets(
        data_dir=args.data_dir,
        source_file=args.source_file,
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
