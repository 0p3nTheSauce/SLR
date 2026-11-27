"""Loading and tabulating `all_benchmark.json` (written by `src/benchmark.py`).

`load_benchmark_runs` flattens every entry into one typed DataFrame row; `benchmark.ipynb` beside
this file shows all of it, and the per-venue notebooks (`results/{satnac_2025,sacair_2026,
satnac_2026}/benchmark.ipynb`) pick their models' runs from it with `venue_runs` and print them
with `venue_latex`.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, TypedDict

import pandas as pd
from typing_extensions import NotRequired

Mode = Literal["Train", "Infer"]


class MeanStd(TypedDict):
    mean: float
    std: float


class ProfilerComparison(TypedDict):
    profiler_latency_ms: float
    profiler_cpu_latency_ms: float
    iterations: int


class Results(TypedDict):
    n_trials: int
    latency_ms: MeanStd
    throughput_batches_per_s: MeanStd
    throughput_samples_per_s: MeanStd
    gpu_utilisation_percent: MeanStd
    gpu_utilisation_peak_percent: float
    peak_memory_mb: MeanStd
    raw_trial_latencies_ms: list[float]
    profiler_comparison: NotRequired[ProfilerComparison]


class Config(TypedDict):
    num_frames: int
    frame_size: int
    batch_size: int
    iterations: int
    trials: int
    full_step: NotRequired[bool]


class GpuClocks(TypedDict):
    sm_clock_mhz: int
    mem_clock_mhz: int
    sm_clock_max_mhz: int
    sm_clock_ratio_of_max: float


class Metadata(TypedDict):
    timestamp_utc: str
    git_commit: str
    git_dirty: bool
    torch_version: str
    cuda_version: str
    cudnn_version: int
    cudnn_benchmark_enabled: bool
    python_version: str
    gpu_name: str
    driver_version: str
    gpu_clocks: GpuClocks
    hostname: str


class GpuInfo(TypedDict):
    mem_total_mb: float


class Run(TypedDict):
    """One entry of `all_benchmark.json`'s `runs`; an OOM entry has `error` and no `results`."""

    arch: str
    config: Config
    metadata: Metadata
    gpu_info: GpuInfo
    results: NotRequired[Results]
    error: NotRequired[str]


MODEL_ORDER: dict[str, str] = {
    "S3D": "S3D",
    "R3D_18": "R3D_18",
    "R(2+1)D_18": "R(2+1)D_18",
    "Swin3D_T": "Swin3D_T",
    "Swin3D_S": "Swin3D_S",
    "Swin3D_B": "Swin3D_B",
    "MViTv1_B": "MViTv1_B",
    "MViTv2_S": "MViTv2_S",
    "MViTv2_S_e": "MViTv2_S",
    "MViTv2_S_16x4": "MViTv2_S_16x4",
    "MViTv2_S_16x4_e": "MViTv2_S_16x4",
    "MViTv2_B_32x3_r": "MViTv2_B_32x3",
    "MViTv2_B_32x3": "MViTv2_B_32x3",
}
"""Arch name in the JSON -> base model it is a variant of, in display order."""


def run_row(run: Run) -> dict[str, object]:
    """Flatten one benchmark entry; metric columns are left out for OOM entries."""
    cfg, meta = run["config"], run["metadata"]
    row: dict[str, object] = {
        "arch": run["arch"],
        "base_model": MODEL_ORDER[run["arch"]],
        "mode": "Train" if cfg.get("full_step", False) else "Infer",
        "frames": cfg["num_frames"],
        "frame_size": cfg["frame_size"],
        "batch_size": cfg["batch_size"],
        "iterations": cfg["iterations"],
        "trials": cfg["trials"],
        "status": run.get("error", "ok"),
        "date_utc": meta["timestamp_utc"][:10],
        "git_commit": meta["git_commit"][:7],
        "git_dirty": meta["git_dirty"],
        "gpu_name": meta["gpu_name"],
        "gpu_mem_total_mb": run["gpu_info"]["mem_total_mb"],
        "driver": meta["driver_version"],
        "torch": meta["torch_version"],
        "cuda": meta["cuda_version"],
        "cudnn": meta["cudnn_version"],
        "cudnn_benchmark": meta["cudnn_benchmark_enabled"],
        "python": meta["python_version"],
        "sm_clock_mhz": meta["gpu_clocks"]["sm_clock_mhz"],
        "sm_clock_max_mhz": meta["gpu_clocks"]["sm_clock_max_mhz"],
        "mem_clock_mhz": meta["gpu_clocks"]["mem_clock_mhz"],
    }
    if "results" in run:
        res = run["results"]
        for key, col in (
            ("latency_ms", "latency_ms"),
            ("throughput_samples_per_s", "samples_per_s"),
            ("throughput_batches_per_s", "batches_per_s"),
            ("gpu_utilisation_percent", "gpu_util_pct"),
            ("peak_memory_mb", "peak_mem_mb"),
        ):
            row[f"{col}_mean"] = res[key]["mean"]
            row[f"{col}_std"] = res[key]["std"]
        row["gpu_util_peak_pct"] = res["gpu_utilisation_peak_percent"]
        row["raw_trial_latencies_ms"] = res["raw_trial_latencies_ms"]
        if "profiler_comparison" in res:
            prof = res["profiler_comparison"]
            row["profiler_latency_ms"] = prof["profiler_latency_ms"]
            row["profiler_cpu_latency_ms"] = prof["profiler_cpu_latency_ms"]
            row["profiler_iterations"] = prof["iterations"]
    return row


def load_benchmark_runs(path: Path) -> pd.DataFrame:
    """Load every entry of an `all_benchmark.json`-style file into one DataFrame.

    Rows are ordered by base model (`MODEL_ORDER`), mode, frame count and batch size. Raises
    `KeyError` on an arch missing from `MODEL_ORDER` so new models are not silently dropped.
    """
    with path.open() as f:
        runs: dict[str, Run] = json.load(f)["runs"]
    df = pd.DataFrame([run_row(run) for run in runs.values()])
    df["base_model"] = pd.Categorical(
        df["base_model"], categories=list(dict.fromkeys(MODEL_ORDER.values())), ordered=True
    )
    df["mode"] = pd.Categorical(df["mode"], categories=["Train", "Infer"], ordered=True)
    return df.sort_values(["base_model", "mode", "frames", "batch_size"]).reset_index(drop=True)


def show(df: pd.DataFrame, floatfmt: str = ".2f", numparse: bool = True) -> None:
    """Print as a markdown table, so the saved notebook output stays readable as plain text.

    Set `numparse=False` to print values verbatim (e.g. version strings like `"12.4"`, which
    are otherwise reformatted as `12.40`).
    """
    print(df.to_markdown(index=False, floatfmt=floatfmt, disable_numparse=not numparse))


# ---------------------------------------------------------------------------
# Per-venue tables
# ---------------------------------------------------------------------------

VENUE_METRICS = ["gpu_util_pct", "latency_ms", "samples_per_s", "peak_mem_mb"]
"""The metrics (`<metric>_mean`/`_std` columns) the venue tables report."""

VENUE_LATEX_COLUMNS: dict[str, str] = {
    "model": "Model",
    "frames": "Frames",
    "batch_size": "BS",
    "gpu_util_pct_mean": "GPU Util.",
    "latency_ms_mean": "Latency (ms)",
    "samples_per_s_mean": "Throughput (samp/s)",
    "peak_mem_mb_mean": "Peak Mem. (MB)",
}
"""`venue_runs` column -> its heading in `venue_latex`'s table, in column order."""


def venue_runs(
    runs: pd.DataFrame,
    names: Mapping[str, str],
    mode: Mode,
    sort_by: Sequence[str] = ("model", "frames", "batch_size"),
) -> pd.DataFrame:
    """The successful `mode` runs of the archs in `names`, for one venue's table.

    Args:
        runs (pd.DataFrame): From `load_benchmark_runs`.
        names (Mapping[str, str]): Arch -> its name in the table (LaTeX, so escape `_`). Archs
            not in it are left out; several archs may share a name (e.g. a re-run variant).
        mode (Mode): Training ("Train") or inference ("Infer") runs.
        sort_by (Sequence[str], optional): Columns to sort by. Defaults to model (by its table
            name, alphabetically), frames, batch size.

    Returns:
        pd.DataFrame: `model`, `frames`, `batch_size`, then each `VENUE_METRICS` mean and std,
            rounded to 2 decimal places.
    """
    sub = runs[(runs["mode"] == mode) & (runs["status"] == "ok") & runs["arch"].isin(names)]
    metric_cols = [f"{m}_{s}" for m in VENUE_METRICS for s in ("mean", "std")]
    out = pd.DataFrame({
        "model": pd.Series([names[arch] for arch in sub["arch"]], index=sub.index),
        "frames": sub["frames"],
        "batch_size": sub["batch_size"],
    }).join(sub[metric_cols].round(2))
    return out.sort_values(list(sort_by)).reset_index(drop=True)


def venue_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    """A `venue_runs` table as LaTeX: the means only, with `\\hline` rules throughout.

    Numbers get thousands separators and 2 decimal places, and GPU utilisation a `\\%`.
    """
    table = pd.DataFrame({heading: df[col] for col, heading in VENUE_LATEX_COLUMNS.items()})
    table["GPU Util."] = table["GPU Util."].map(lambda x: f"{x:.2f}\\%")
    for col in ("Latency (ms)", "Throughput (samp/s)", "Peak Mem. (MB)"):
        table[col] = table[col].map(lambda x: f"{x:,.2f}")
    latex = table.to_latex(
        index=False,
        escape=False,
        column_format="|l|c|c|r|r|r|r|",
        caption=caption,
        label=label,
        position="ht",
    )
    for rule in ("\\toprule", "\\midrule", "\\bottomrule"):
        latex = latex.replace(rule, "\\hline")
    return latex
