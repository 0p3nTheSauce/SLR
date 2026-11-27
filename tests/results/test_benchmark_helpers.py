import json
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import pytest

from src.results.benchmark.helpers import load_benchmark_runs, venue_latex, venue_runs


def _entry(
    arch: str, frames: int, batch_size: int, train: bool, latency: float, oom: bool = False
) -> dict[str, Any]:
    stat = {"mean": latency, "std": 0.5}
    entry: dict[str, Any] = {
        "arch": arch,
        "config": {
            "num_frames": frames, "frame_size": 224, "batch_size": batch_size,
            "iterations": 10, "trials": 5, "full_step": train,
        },
        "metadata": {
            "timestamp_utc": "2026-10-06T00:00:00", "git_commit": "abcdef123", "git_dirty": False,
            "torch_version": "2.4", "cuda_version": "12.4", "cudnn_version": 9,
            "cudnn_benchmark_enabled": False, "python_version": "3.10", "gpu_name": "RTX 3060",
            "driver_version": "550", "hostname": "h",
            "gpu_clocks": {
                "sm_clock_mhz": 1800, "mem_clock_mhz": 7500, "sm_clock_max_mhz": 2100,
                "sm_clock_ratio_of_max": 0.86,
            },
        },
        "gpu_info": {"mem_total_mb": 12288.0},
    }
    if oom:
        entry["error"] = "OOM"
    else:
        entry["results"] = {
            "n_trials": 5, "latency_ms": stat, "throughput_batches_per_s": stat,
            "throughput_samples_per_s": {"mean": 1234.567, "std": 1.0},
            "gpu_utilisation_percent": {"mean": 97.125, "std": 1.0},
            "gpu_utilisation_peak_percent": 100.0, "peak_memory_mb": stat,
            "raw_trial_latencies_ms": [latency] * 5,
        }
    return entry


@pytest.fixture
def runs(tmp_path: Path) -> pd.DataFrame:
    entries = [
        _entry("MViTv2_S", 16, 2, train=True, latency=30.0),
        _entry("S3D", 16, 1, train=False, latency=5.0),
        _entry("S3D", 32, 1, train=True, latency=20.0),
        _entry("S3D", 16, 1, train=True, latency=10.0),
        _entry("S3D", 16, 64, train=True, latency=0.0, oom=True),
        _entry("MViTv2_S_e", 16, 1, train=True, latency=25.0),
    ]
    path = tmp_path / "all_benchmark.json"
    path.write_text(json.dumps({"runs": {str(i): e for i, e in enumerate(entries)}}))
    return load_benchmark_runs(path)


class TestLoadBenchmarkRuns:
    def test_sorted_by_model_order_mode_frames_batch(self, runs: pd.DataFrame) -> None:
        keys = list(zip(runs["arch"], runs["mode"], runs["frames"], runs["batch_size"]))
        assert keys[:4] == [
            ("S3D", "Train", 16, 1), ("S3D", "Train", 16, 64),
            ("S3D", "Train", 32, 1), ("S3D", "Infer", 16, 1),
        ]

    def test_oom_rows_kept_without_metrics(self, runs: pd.DataFrame) -> None:
        oom = runs[runs["status"] == "OOM"]
        assert len(oom) == 1
        assert pd.isna(oom["latency_ms_mean"].tolist()).all()

    def test_unknown_arch_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "all_benchmark.json"
        path.write_text(json.dumps({"runs": {"0": _entry("NewNet", 16, 1, True, 1.0)}}))
        with pytest.raises(KeyError, match="NewNet"):
            load_benchmark_runs(path)


class TestVenueRuns:
    names: ClassVar[dict[str, str]] = {"S3D": "S3D", "MViTv2_S": "MViTv2\\_S", "MViTv2_S_e": "MViTv2\\_S"}

    def test_keeps_named_successful_runs_of_one_mode(self, runs: pd.DataFrame) -> None:
        df = venue_runs(runs, {"S3D": "S3D"}, "Train")
        assert list(zip(df["frames"], df["batch_size"])) == [(16, 1), (32, 1)]  # no OOM, no Infer

    def test_shared_names_and_default_sort(self, runs: pd.DataFrame) -> None:
        df = venue_runs(runs, self.names, "Train")
        assert list(zip(df["model"], df["batch_size"])) == [
            ("MViTv2\\_S", 1), ("MViTv2\\_S", 2), ("S3D", 1), ("S3D", 1),
        ]

    def test_custom_sort(self, runs: pd.DataFrame) -> None:
        df = venue_runs(runs, self.names, "Train", sort_by=("frames", "latency_ms_mean"))
        assert list(df["latency_ms_mean"]) == [10.0, 25.0, 30.0, 20.0]

    def test_metrics_rounded(self, runs: pd.DataFrame) -> None:
        df = venue_runs(runs, {"S3D": "S3D"}, "Infer")
        assert df.loc[0, "samples_per_s_mean"] == 1234.57


def test_venue_latex_formats_means_with_hlines(runs: pd.DataFrame) -> None:
    latex = venue_latex(venue_runs(runs, {"S3D": "S3D"}, "Infer"), caption="Cap.", label="tab:x")
    assert "S3D & 16 & 1 & 97.12\\% & 5.00 & 1,234.57 & 5.00 \\\\" in latex
    assert "\\toprule" not in latex and latex.count("\\hline") == 3
    assert "\\caption{Cap.}" in latex and "\\label{tab:x}" in latex
    assert "_std" not in latex
