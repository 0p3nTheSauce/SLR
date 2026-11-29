from pathlib import Path

import pandas as pd
import pytest

from src.configs import load_config
from src.experiments import QueJob, collect_runs, filter_frame, job_run_dir, runs_frame
from src.run_types import (
    CONFIGS_PATH,
    BaseRes,
    CompExpInfo,
    CompRes,
    ExpInfo,
    TopKRes,
    WandbInfo,
)
from src.train_and_test import (
    RESUME_INFO_FNAME,
    RUN_INFO_FNAME,
    build_admin,
    get_parser,
)

CONFIG = CONFIGS_PATH / "asl100/MViTv2_S_e/exp000.toml"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "src/runs").mkdir(parents=True)
    return tmp_path


def _runs(repo: Path) -> Path:
    return repo / "src/runs"


def _exp_info(repo: Path, run_name: str) -> ExpInfo:
    args = get_parser().parse_args(["MViTv2_S_e", "asl100", str(CONFIG), "-n", run_name])
    config = load_config(build_admin(args, runs_path=_runs(repo)))
    return ExpInfo(**config.model_dump(), wandb=WandbInfo(entity="e", project="p", run_id="r1"))


def _results() -> CompRes:
    res = BaseRes(
        top_k_average_per_class_acc=TopKRes(top1=0.5, top5=0.8, top10=0.9),
        top_k_per_instance_acc=TopKRes(top1=0.6, top5=0.85, top10=0.95),
        average_loss=1.0,
    )
    return CompRes(check_name="best_val", best_val_acc=60, best_val_loss=0.9, test=res, val=res)


def _start_run(repo: Path, run_name: str, epoch: int | None = None) -> Path:
    """A run dir as `train_and_test` leaves it after `epoch` epochs (no checkpoint if None)."""
    info = _exp_info(repo, run_name)
    run_dir = Path(info.admin.save_path).parent
    (run_dir / RESUME_INFO_FNAME).write_text(info.model_dump_json())
    if epoch is not None:
        (run_dir / "checkpoints" / f"checkpoint_{epoch:03d}.pth").touch()
    return run_dir


def _finish_run(run_dir: Path) -> None:
    info = ExpInfo.model_validate_json((run_dir / RESUME_INFO_FNAME).read_text())
    done = CompExpInfo(**info.model_dump(), results=_results())
    (run_dir / RUN_INFO_FNAME).write_text(done.model_dump_json())


def _job(
    job_id: int, run_name: str, state: str = "succeeded", template: str = "train", **args: str
) -> QueJob:
    outputs = [] if template == "sweep" else [f"src/runs/asl100/MViTv2_S_e/{run_name}"]
    return QueJob.model_validate(
        {
            "id": job_id,
            "project": "base",
            "template": template,
            "group": "g",
            "state": state,
            "args": args,
            "outputs": outputs,
        }
    )


def test_finished_and_running_runs(repo: Path) -> None:
    _finish_run(_start_run(repo, "done", epoch=12))
    _start_run(repo, "going", epoch=3)
    jobs = [_job(1, "done"), _job(2, "going", state="running")]

    frame = runs_frame(collect_runs(jobs, _runs(repo), repo), _runs(repo))

    done, going = frame.iloc[0], frame.iloc[1]
    assert (done["job"], done["state"], done["epoch"]) == (1, "succeeded", 12)
    assert done["test_top1"] == pytest.approx(60)
    assert done["test_class_top1"] == pytest.approx(50)
    assert (going["job"], going["state"], going["epoch"]) == (2, "running", 3)
    assert going["max_epoch"] > 0
    assert pd.isna(going["test_top1"])


def test_queued_job_without_dir_is_listed(repo: Path) -> None:
    frame = runs_frame(collect_runs([_job(5, "later", state="queued")], _runs(repo), repo), _runs(repo))

    assert list(frame["run"]) == ["later"]
    assert pd.isna(frame.iloc[0]["epoch"])


def test_resubmitted_run_uses_newest_job(repo: Path) -> None:
    _start_run(repo, "retry", epoch=1)
    jobs = [_job(9, "retry", state="succeeded"), _job(4, "retry", state="cancelled")]

    runs = collect_runs(jobs, _runs(repo), repo)

    assert len(runs) == 1
    assert runs[0].job is not None and runs[0].job.id == 9


def test_run_without_job_reports_its_files(repo: Path) -> None:
    _start_run(repo, "orphan")

    frame = runs_frame(collect_runs(None, _runs(repo), repo), _runs(repo))

    assert list(frame["state"]) == ["unfinished"]
    assert pd.isna(frame.iloc[0]["job"])


def test_sweep_job_found_by_trial_dir(repo: Path) -> None:
    job = _job(7, "", template="sweep", sweep_id="abc")
    assert job_run_dir(job, _runs(repo), repo) is None

    trial = _runs(repo) / "asl100/MViTv2_S_e/sweep_abc/job7"
    trial.mkdir(parents=True)

    assert job_run_dir(job, _runs(repo), repo) == trial


def test_filter_frame(repo: Path) -> None:
    _start_run(repo, "a")
    jobs = [_job(1, "a", state="running"), _job(2, "b", state="failed")]
    frame = runs_frame(collect_runs(jobs, _runs(repo), repo), _runs(repo))

    assert list(filter_frame(frame, active=True)["run"]) == ["a"]
    assert list(filter_frame(frame, split="asl1")["run"]) == ["a", "b"]
    assert filter_frame(frame, model="S3D").empty

