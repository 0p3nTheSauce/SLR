"""Builds and summarises the stash behind `wlasl100_across_splits.ipynb`.

The stash holds, per run, WLASL-100's per-class test metrics and the predictions on its 258 test
clips, so the notebook needs neither the run directories nor the label files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

import numpy as np

from src.run_types import AVAIL_SETS, ORIGINAL_SPLITS, RUNS_PATH
from src.video_dataset import load_split_set

N_CLASSES = 100
MD5_STASH = Path(__file__).parent.parent / "dataset_analysis/stashed_results/clip_md5.json"


class RunStash(TypedDict):
    """One run's numbers on WLASL-100's classes and test clips."""

    f1: list[float]
    precision: list[float]
    recall: list[float]
    preds: list[int]
    """Predicted class of each WLASL-100 test clip, over the run's full split vocabulary."""
    extra_twins: list[list[int]]
    """Per WLASL-100 test clip, the glosses >= 100 that a copy of its video has in the split's
    train or val set (see `src/results/dataset_analysis/duplicate_clips.ipynb`)."""


def wlasl100_clips(
    split: ORIGINAL_SPLITS, set_name: AVAIL_SETS
) -> list[tuple[int, str, int, int, tuple[int, ...]]]:
    """`(label, video_id, frame_start, frame_end, bbox)` of WLASL-100's clips in one set of a
    split, in label-file order."""
    return [
        (x.label_num, x.video_id, x.frame_start, x.frame_end, tuple(x.bbox))
        for x in load_split_set(split, set_name, "strict")
        if x.label_num < N_CLASSES
    ]


def _extra_twins(split: ORIGINAL_SPLITS, test_ids: list[str]) -> list[list[int]]:
    with open(MD5_STASH) as f:
        md5: dict[str, str] = json.load(f)
    by_hash: dict[str, set[int]] = {}
    for set_name in ("train", "val"):
        for x in load_split_set(split, set_name, "strict"):
            if x.label_num >= N_CLASSES:
                by_hash.setdefault(md5[x.video_id], set()).add(x.label_num)
    return [sorted(by_hash.get(md5[vid], set())) for vid in test_ids]


def run_stash(split: ORIGINAL_SPLITS, run_dir: str) -> RunStash:
    """Collect a run's `RunStash` from its `cls_rep_all_targets_preds.json` and label files.

    run_dir: relative to `src/runs/<split>/`. The test predictions are stored in label-file
    order, so the WLASL-100 clips are the rows whose target is below 100.
    """
    with open(RUNS_PATH / split / run_dir / "results/cls_rep_all_targets_preds.json") as f:
        saved = json.load(f)
    report, targets, preds = saved["cls_report"], saved["all_targets"], saved["all_preds"]
    test = load_split_set(split, "test", "strict")
    if [x.label_num for x in test] != targets:
        raise ValueError(f"{split}/{run_dir}: predictions are not in label-file order")
    rows = [i for i, t in enumerate(targets) if t < N_CLASSES]
    return {
        "f1": [report[str(c)]["f1-score"] for c in range(N_CLASSES)],
        "precision": [report[str(c)]["precision"] for c in range(N_CLASSES)],
        "recall": [report[str(c)]["recall"] for c in range(N_CLASSES)],
        "preds": [preds[i] for i in rows],
        "extra_twins": _extra_twins(split, [test[i].video_id for i in rows]),
    }


class MissSummary(TypedDict):
    """Where a run's wrong predictions on WLASL-100's test clips went."""

    top1: float
    missed: int
    to_extra: int
    to_extra_twin: int
    """Misses predicted as a gloss that a copy of the clip has in the split's train/val."""
    clips_with_extra_twin: int


def miss_summary(run: RunStash, targets: list[int]) -> MissSummary:
    """Top-1 on WLASL-100's test clips, and how many misses landed on an extra gloss (>= 100)."""
    preds = np.asarray(run["preds"])
    wrong = preds != np.asarray(targets)
    return {
        "top1": float((~wrong).mean()),
        "missed": int(wrong.sum()),
        "to_extra": int((wrong & (preds >= N_CLASSES)).sum()),
        "to_extra_twin": sum(
            1 for p, twins, w in zip(preds, run["extra_twins"], wrong, strict=True) if w and p in twins
        ),
        "clips_with_extra_twin": sum(1 for twins in run["extra_twins"] if twins),
    }
