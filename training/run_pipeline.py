"""End-to-end training, augmentation, evaluation, and visualization orchestrator."""

from __future__ import annotations

import argparse
import csv
import datetime
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recipe_retrieval.paths import get_project_root

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineStage:
    key: str
    name: str
    command: tuple[str, ...]
    log_dir_name: str | None = None


PIPELINE_STAGES: tuple[PipelineStage, ...] = (
    PipelineStage("split", "Data Splitting (Leakage-Free)", ("training/split_data.py",)),
    PipelineStage("phase1", "Phase 1 Baseline (5k)", ("training/train_phase1.py",)),
    PipelineStage(
        "phase2_8k",
        "Phase 2 Precision (8k)",
        ("training/train_phase2.py", "--variant", "precision_8k"),
        log_dir_name="lightning_logs_precision_8k",
    ),
    PipelineStage(
        "phase2_74k",
        "Phase 2 Scale (74k)",
        ("training/train_phase2.py", "--variant", "scale_74k"),
        log_dir_name="lightning_logs_scale_74k",
    ),
    PipelineStage(
        "dar_augment",
        "DAR Data Augmentation (SAM + Llama 3)",
        ("data_augmentation_dar/data_augmentation.py",),
    ),
    PipelineStage(
        "phase3_dar",
        "Phase 3 DAR Training (74k)",
        ("training/train_dar.py",),
        log_dir_name="dar_lightning_logs",
    ),
    PipelineStage("evaluate", "Quantitative Evaluation (Recall@K)", ("evaluation/evaluate.py",)),
    PipelineStage("visualize", "Embedding Visualization (t-SNE)", ("evaluation/visualize.py",)),
)


def get_latest_loss(reports_dir: Path, log_dir_name: str) -> str:
    """Read the last recorded epoch loss from PyTorch Lightning CSV logs."""
    base_dir = reports_dir / log_dir_name
    if not base_dir.exists():
        return "N/A"

    versions: list[tuple[int, Path]] = []
    for entry in base_dir.iterdir():
        if entry.is_dir() and entry.name.startswith("version_"):
            try:
                versions.append((int(entry.name.split("_", 1)[1]), entry))
            except ValueError:
                continue

    if not versions:
        return "N/A"

    metrics_path = sorted(versions)[-1][1] / "metrics.csv"
    if not metrics_path.exists():
        return "N/A"

    last_loss = "N/A"
    with open(metrics_path, "r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("train_loss_epoch"):
                last_loss = row["train_loss_epoch"]
            elif row.get("train_loss"):
                last_loss = row["train_loss"]
    return last_loss


def run_stage(
    stage: PipelineStage,
    root: Path,
    reports_dir: Path,
    max_retries: int = 3,
    retry_delay_s: int = 30,
    dry_run: bool = False,
) -> dict[str, str]:
    """Execute one pipeline stage with retry handling and duration tracking."""
    cmd = [sys.executable, *[str(root / stage.command[0]), *stage.command[1:]]]
    logger.info("Stage [%s]: %s -> %s", stage.key, stage.name, " ".join(cmd))

    if dry_run:
        return {"name": stage.name, "status": "DRY RUN", "duration": "0:00:00", "final_loss": "N/A"}

    start_time = time.time()
    success = False
    for attempt in range(1, max_retries + 1):
        try:
            subprocess.run(cmd, cwd=str(root), check=True)
            success = True
            break
        except subprocess.CalledProcessError as exc:
            logger.error("Stage %s failed (exit=%d, attempt=%d/%d)", stage.name, exc.returncode, attempt, max_retries)
            if attempt < max_retries:
                time.sleep(retry_delay_s)

    duration = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    final_loss = get_latest_loss(reports_dir, stage.log_dir_name) if stage.log_dir_name else "N/A"
    return {
        "name": stage.name,
        "status": "SUCCESS" if success else "FAILED",
        "duration": duration,
        "final_loss": final_loss,
    }


def parse_args() -> argparse.Namespace:
    all_keys = [stage.key for stage in PIPELINE_STAGES]
    parser = argparse.ArgumentParser(description="Run the end-to-end training & evaluation pipeline.")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=all_keys,
        default=all_keys,
        help="Subset of pipeline stages to execute in order.",
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = get_project_root()
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "training_report.md"

    selected = [stage for stage in PIPELINE_STAGES if stage.key in set(args.stages)]
    results = [
        run_stage(
            stage,
            root=root,
            reports_dir=reports_dir,
            max_retries=args.max_retries,
            retry_delay_s=args.retry_delay,
            dry_run=args.dry_run,
        )
        for stage in selected
    ]

    lines = ["# Pipeline Execution Report\n", "| Stage | Status | Duration | Final Loss |", "|---|---|---|---|"]
    for item in results:
        lines.append(f"| {item['name']} | {item['status']} | {item['duration']} | {item['final_loss']} |")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Pipeline report written to %s", report_path)


if __name__ == "__main__":
    main()
