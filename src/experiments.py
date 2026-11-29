"""Status and results of the runs trained through Que_v2, in one table.

Que_v2 only schedules (results are out of its scope), so this joins its job list
(`que2 list all --json`) with what each run left in its directory:

    src/runs/<split>/<model>/<run_name>/                   `train` / `train_chained` jobs
    src/runs/<split>/<model>/sweep_<id>/job<job id>/       `sweep` jobs
        resume.json   written when the run starts (an `ExpInfo`)
        run.json      written when it has been trained and tested (a `CompExpInfo`)
        checkpoints/checkpoint_NNN.pth   the newest resume checkpoint, NNN being its epoch

Runs from the v1 Que have neither file, so they aren't listed (they are in its `old_runs`).
A job running on another worker has nothing here until it ends and its outputs are copied
back, so only its Que_v2 state is shown.

    python -m src.experiments                 every run, newest job last
    python -m src.experiments --active        only runs whose job hasn't ended
    python -m src.experiments --split asl2000 --model MViTv2_S_e --group thesis-sweep2
"""

import argparse
import json
import math
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import pandas as pd
from pydantic import BaseModel, ConfigDict
from rich.console import Console
from rich.table import Table

from src.run_types import RUNS_PATH, SLR_ROOT, CompExpInfo, ExpInfo
from src.train_and_test import RESUME_INFO_FNAME, RUN_INFO_FNAME
from src.training import latest_resume_checkpoint

QUE_PROJECT = "base"
SWEEP_TEMPLATE = "sweep"
# Que_v2's job states (`JobState` in ~/Code/Que/que/states.py, not imported so that this doesn't
# need Que_v2 installed in the env). A preempted job goes back to `queued`.
JobState = Literal[
    "queued", "blocked", "assigned", "running", "preempting", "succeeded", "failed", "cancelled"
]
TERMINAL_STATES: frozenset[JobState] = frozenset({"succeeded", "failed", "cancelled"})
ACTIVE_STATES: frozenset[JobState] = frozenset(get_args(JobState)) - TERMINAL_STATES


class QueJob(BaseModel):
    """The fields of a `que2 list --json` job that tracking needs."""

    model_config = ConfigDict(extra="ignore")

    id: int
    project: str
    template: str
    group: str | None = None
    state: JobState
    args: dict[str, str] = {}
    outputs: list[str] = []


@dataclass(frozen=True)
class RunStatus:
    """One run directory and the newest Que_v2 job that wrote to it, if any is known.

    `info` is the run's `run.json` when it has finished, else its `resume.json`, else `None`
    (the job hasn't started, or ran on a worker that hasn't copied its outputs back yet).
    `epoch` is that of the newest resume checkpoint, `None` without one.
    """

    run_dir: Path
    job: QueJob | None
    info: ExpInfo | None
    epoch: int | None

    @property
    def finished(self) -> bool:
        return isinstance(self.info, CompExpInfo)


def load_que_jobs() -> list[QueJob] | None:
    """Every job of this project in Que_v2, or `None` (with a printed reason) if `que2` isn't
    installed or can't reach its server."""
    if shutil.which("que2") is None:
        print("que2 not found: showing run directories only")
        return None
    proc = subprocess.run(
        ["que2", "list", "all", "--limit", "0", "--json"], capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        print(f"que2 list failed, showing run directories only: {proc.stderr.strip()}")
        return None
    jobs = [QueJob.model_validate(job) for job in json.loads(proc.stdout)]
    return [job for job in jobs if job.project == QUE_PROJECT]


def job_run_dir(
    job: QueJob, runs_root: Path = RUNS_PATH, repo_root: Path = SLR_ROOT
) -> Path | None:
    """Where `job` writes its run, or `None` if that can't be known yet. A `train` job declares
    it as its first output (relative to `repo_root`); a `sweep` job's trial directory only
    exists once it has started (its split and model come from the sampled trial)."""
    if job.template == SWEEP_TEMPLATE:
        matches = sorted(runs_root.glob(f"*/*/sweep_{job.args.get('sweep_id', '*')}/job{job.id}"))
        return matches[0] if matches else None
    if not job.outputs:
        return None
    return repo_root / job.outputs[0]


def find_run_dirs(runs_root: Path = RUNS_PATH) -> list[Path]:
    """Run directories that Que_v2's job commands made (they hold a `resume.json`)."""
    return sorted({p.parent for p in runs_root.glob(f"**/{RESUME_INFO_FNAME}")})


def read_run_info(run_dir: Path) -> ExpInfo | None:
    """The run's `run.json` if it has finished, else its `resume.json`, else `None`."""
    run_json = run_dir / RUN_INFO_FNAME
    if run_json.exists():
        return CompExpInfo.model_validate_json(run_json.read_text())
    resume_json = run_dir / RESUME_INFO_FNAME
    if resume_json.exists():
        return ExpInfo.model_validate_json(resume_json.read_text())
    return None


def latest_epoch(run_dir: Path) -> int | None:
    """The epoch of the run's newest resume checkpoint (`checkpoint_NNN.pth`), if any."""
    checkpoint = latest_resume_checkpoint(run_dir / "checkpoints")
    return None if checkpoint is None else int(checkpoint.stem.split("_")[-1])


def collect_runs(
    jobs: Iterable[QueJob] | None, runs_root: Path = RUNS_PATH, repo_root: Path = SLR_ROOT
) -> list[RunStatus]:
    """Every run directory under `runs_root` made by a Que_v2 job, plus every directory a job
    will write to that doesn't exist yet. A directory written by several jobs (a resubmitted
    run) is matched to the newest one. Ordered by job id, runs without a known job first."""
    newest_job: dict[Path, QueJob] = {}
    for job in sorted(jobs or [], key=lambda j: j.id):
        run_dir = job_run_dir(job, runs_root, repo_root)
        if run_dir is not None:
            newest_job[run_dir.resolve()] = job
    run_dirs = {d.resolve() for d in find_run_dirs(runs_root)} | newest_job.keys()
    runs = [
        RunStatus(
            run_dir=d,
            job=newest_job.get(d),
            info=read_run_info(d),
            epoch=latest_epoch(d),
        )
        for d in run_dirs
    ]
    return sorted(runs, key=lambda r: (r.job.id if r.job else -1, str(r.run_dir)))


def run_state(run: RunStatus) -> str:
    """The job's Que_v2 state, or for a run with no known job, what its files say."""
    if run.job is not None:
        return run.job.state
    return "finished" if run.finished else "unfinished"


def runs_frame(runs: Sequence[RunStatus], runs_root: Path = RUNS_PATH) -> pd.DataFrame:
    """One row per run. Accuracies are test-set percentages of the best-val-loss checkpoint
    (`results` in `run.json`), so they are empty until the run has finished."""
    rows: list[dict[str, object]] = []
    for run in runs:
        rel = run.run_dir.relative_to(runs_root.resolve())
        info = run.info
        results = info.results if isinstance(info, CompExpInfo) else None
        rows.append(
            {
                "job": run.job.id if run.job else None,
                "group": run.job.group if run.job else None,
                "state": run_state(run),
                "split": rel.parts[0],
                "model": rel.parts[1],
                "run": "/".join(rel.parts[2:]),
                "epoch": run.epoch,
                "max_epoch": info.training.max_epoch if info else None,
                "best_val_loss": results.best_val_loss if results else None,
                "test_top1": 100 * results.test.top_k_per_instance_acc.top1 if results else None,
                "test_top5": 100 * results.test.top_k_per_instance_acc.top5 if results else None,
                "test_class_top1": (
                    100 * results.test.top_k_average_per_class_acc.top1 if results else None
                ),
                "wandb_run": info.wandb.run_id if info else None,
            }
        )
    return pd.DataFrame(rows).astype({"job": "Int64", "epoch": "Int64", "max_epoch": "Int64"})


_STATE_STYLES: dict[str, str] = {
    "running": "bold green",
    "assigned": "green",
    "preempting": "yellow",
    "queued": "cyan",
    "blocked": "cyan",
    "failed": "red",
    "cancelled": "dim",
    "unfinished": "yellow",
}


def _cell(value: object, fmt: str = "") -> str:
    missing = value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value))
    return "" if missing else format(value, fmt)


def print_runs(frame: pd.DataFrame) -> None:
    """Print `runs_frame` rows as a table, coloured by state. A run name's leading model name
    (as in `<model>_<config>_s<seed>`) is dropped, since the model has its own column."""
    table = Table(header_style="bold", pad_edge=False, box=None)
    for name in ["job", "group", "state", "split", "model", "run", "epoch"]:
        table.add_column(name, no_wrap=True)
    for name in ["val loss", "top-1", "top-5", "class top-1"]:
        table.add_column(name, justify="right")
    for row in frame.itertuples(index=False):
        epoch = _cell(row.epoch)
        if epoch and _cell(row.max_epoch):
            epoch = f"{epoch}/{row.max_epoch}"
        state = str(row.state)
        table.add_row(
            _cell(row.job),
            _cell(row.group),
            f"[{_STATE_STYLES[state]}]{state}" if state in _STATE_STYLES else state,
            str(row.split),
            str(row.model),
            str(row.run).removeprefix(f"{row.model}_"),
            epoch,
            _cell(row.best_val_loss, ".3f"),
            _cell(row.test_top1, ".2f"),
            _cell(row.test_top5, ".2f"),
            _cell(row.test_class_top1, ".2f"),
        )
    Console().print(table)


def filter_frame(
    frame: pd.DataFrame,
    split: str | None = None,
    model: str | None = None,
    group: str | None = None,
    active: bool = False,
) -> pd.DataFrame:
    """Rows whose split/model/group starts with the given prefix; with `active`, only runs whose
    job may still run."""
    mask = pd.Series(True, index=frame.index)
    for column, prefix in (("split", split), ("model", model), ("group", group)):
        if prefix is not None:
            mask &= frame[column].fillna("").astype(str).str.startswith(prefix)
    if active:
        mask &= frame["state"].isin(list(ACTIVE_STATES))
    return frame[mask]


def main() -> None:
    parser = argparse.ArgumentParser(description="Status and results of Que_v2 runs")
    parser.add_argument("--split", help="Only splits starting with this, e.g. asl2000")
    parser.add_argument("--model", help="Only models starting with this, e.g. MViTv2_S")
    parser.add_argument("--group", help="Only Que_v2 job groups starting with this")
    parser.add_argument(
        "--active", action="store_true", help="Only runs whose job hasn't ended"
    )
    parser.add_argument("--csv", type=Path, help="Also write the table to this CSV file")
    args = parser.parse_args()

    frame = filter_frame(
        runs_frame(collect_runs(load_que_jobs())),
        split=args.split,
        model=args.model,
        group=args.group,
        active=args.active,
    )
    print_runs(frame)
    if args.csv is not None:
        frame.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
