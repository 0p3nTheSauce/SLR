import io
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from src.que import shell as shell_module
from src.que.core import ServerState
from src.que.shell import (
    QueShell,
    _join_criterion_tokens,
    get_filters_drop_keys,
    parse_criterion,
    unpack_filters,
)


def _criterion(tokens: list[str]) -> Any:
    return parse_criterion(_join_criterion_tokens(tokens))


class TestParseCriterion:
    def test_bareword_becomes_string(self) -> None:
        crit = _criterion(["x", "==", "S3D"])
        assert crit("S3D")
        assert not crit("R3D")

    @pytest.mark.parametrize("exp_no", ["000", "001", "010", "00"])
    def test_zfilled_number_matches_as_string(self, exp_no: str) -> None:
        crit = _criterion(["x", "==", exp_no])
        assert crit(exp_no)
        assert not crit(0)

    def test_plain_numbers_stay_numeric(self) -> None:
        assert _criterion(["x", ">", "0"])(1)
        assert _criterion(["x", "==", "0.5"])(0.5)


class TestUnpackFilters:
    def test_flattens_single_level(self) -> None:
        is_pos = lambda x: x > 0
        key_sets, criterions = unpack_filters({"a": is_pos})
        assert key_sets == [["a"]]
        assert criterions == [is_pos]

    def test_flattens_nested_dict(self) -> None:
        is_a = lambda x: x == "a"
        is_b = lambda x: x == "b"
        key_sets, criterions = unpack_filters({"outer": {"inner": is_a, "other": is_b}})
        assert key_sets == [["outer", "inner"], ["outer", "other"]]
        assert criterions == [is_a, is_b]

    def test_rejects_non_dict_non_callable_leaf(self) -> None:
        with pytest.raises(TypeError):
            unpack_filters({"a": 5})  # type: ignore[dict-item]

    def test_empty_filters(self) -> None:
        assert unpack_filters({}) == ([], [])


class TestGetFiltersDropKeys:
    def test_loads_filters_and_drop_keys(self, tmp_path: Path) -> None:
        filters_file = tmp_path / "filters.py"
        filters_file.write_text(
            "filters = {'admin': {'model': lambda x: x == 'S3D'}}\n"
            "drop_keys = [['results', 'check_name']]\n"
        )

        filters, drop_keys = get_filters_drop_keys(filters_file)

        assert drop_keys == [["results", "check_name"]]
        assert filters["admin"]["model"]("S3D") is True
        assert filters["admin"]["model"]("MViTv2_S") is False

    def test_missing_required_attribute_raises(self, tmp_path: Path) -> None:
        filters_file = tmp_path / "filters.py"
        filters_file.write_text("filters = {}\n")  # missing drop_keys

        with pytest.raises(AttributeError):
            get_filters_drop_keys(filters_file)


# Plain dicts stand in for runs (see tests/que/test_core.py).
RUNS: list[Any] = [
    {"model": "S3D", "acc": 0.5},
    {"model": "R3D", "acc": 0.9},
    {"model": "S3D", "acc": 0.7},
    {"model": "MVIT", "acc": 0.1},
    {"model": "S3D", "acc": 0.2},
]
S3D_BY_ACC = "-s acc -f model -c x == S3D"  # filtered+sorted view: orig [4, 0, 2]


class FakeQue:
    """Records the mutating calls the shell sends to the Que proxy."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def list_runs(self, loc: str) -> list[Any]:
        return list(RUNS)

    def edit_run(self, *args: Any) -> None:
        self.calls.append(("edit", *args))

    def place_runs(self, loc: str, runs: list[Any], index: int = 0) -> None:
        self.calls.append(("place", loc, runs, index))


class FakeServer:
    def __init__(self) -> None:
        self.que = FakeQue()

    def get_que(self) -> FakeQue:
        return self.que

    def get_daemon(self) -> None: ...
    def get_worker(self) -> None: ...
    def get_server_context(self) -> None: ...


class ShellHarness:
    def __init__(self, shell: QueShell, que: FakeQue, out: io.StringIO) -> None:
        self.shell = shell
        self.que = que
        self.out = out

    def run(self, cmd: str, arg: str) -> str:
        """Run `do_<cmd>(arg)` and return the console output."""
        self.que.calls.clear()
        self.out.seek(0)
        self.out.truncate()
        getattr(self.shell, f"do_{cmd}")(arg)
        return self.out.getvalue()


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> ShellHarness:
    # Skip the constructor's side effects: banner, the real ~/.que_shell_history
    # (plus its atexit save hook) and tmux.
    monkeypatch.setattr(QueShell, "_show_banner", lambda self: None)
    monkeypatch.setattr(QueShell, "_setup_history", lambda self: None)
    monkeypatch.setattr(shell_module, "tmux_manager", lambda: None)
    server = FakeServer()
    shell = QueShell(server)  # type: ignore[arg-type]
    out = io.StringIO()
    shell.console = Console(file=out, width=300)
    return ShellHarness(shell, server.que, out)


@pytest.fixture
def s3d_filters(tmp_path: Path) -> Path:
    filters_file = tmp_path / "filters.py"
    filters_file.write_text(
        "filters = {'model': lambda x: x == 'S3D'}\ndrop_keys = []\n"
    )
    return filters_file


class TestIndirectIndexing:
    """edit/display/copy/to_config index into the filtered/sorted view, but must
    act on the matching run in the underlying location."""

    def test_edit_maps_to_original_index(self, harness: ShellHarness) -> None:
        harness.run("edit", f"to_run 1 0.99 -de -ek acc {S3D_BY_ACC}")
        assert harness.que.calls == [("edit", "to_run", 0, ["acc"], "0.99", True)]

    def test_edit_negative_index_with_reverse(self, harness: ShellHarness) -> None:
        harness.run("edit", "to_run -1 0.99 -r -ek acc")
        assert [c[2] for c in harness.que.calls] == [0]

    def test_edit_merges_file_and_cli_filters(
        self, harness: ShellHarness, s3d_filters: Path
    ) -> None:
        harness.run("edit", f"to_run 0 1 -ek acc -ip {s3d_filters} -f acc -c x > 0.6")
        assert [c[2] for c in harness.que.calls] == [2]

    def test_edit_out_of_range(self, harness: ShellHarness) -> None:
        out = harness.run("edit", "to_run 3 0.99 -ek acc -f model -c x == S3D")
        assert harness.que.calls == []
        assert "Index 3 is out of range for to_run after filtering (length: 3)" in out

    def test_display_picks_from_view(self, harness: ShellHarness) -> None:
        out = harness.run("display", f"to_run 2 {S3D_BY_ACC}")
        assert '"acc": 0.7' in out

    def test_display_with_filter_file(
        self, harness: ShellHarness, s3d_filters: Path
    ) -> None:
        out = harness.run("display", f"to_run -1 -ip {s3d_filters} -s acc")
        assert '"acc": 0.7' in out

    def test_display_out_of_range(self, harness: ShellHarness) -> None:
        out = harness.run("display", "to_run 7")
        assert "Index 7 is out of range for to_run (length: 5)" in out

    def test_copy_places_runs_from_view(self, harness: ShellHarness) -> None:
        harness.run("copy", f"to_run old_runs -i 0 2 {S3D_BY_ACC}")
        assert harness.que.calls == [("place", "old_runs", [RUNS[4], RUNS[2]], 0)]

    def test_copy_with_filter_file(
        self, harness: ShellHarness, s3d_filters: Path
    ) -> None:
        harness.run("copy", f"to_run old_runs -i 0 -ip {s3d_filters} -r")
        assert harness.que.calls == [("place", "old_runs", [RUNS[4]], 0)]

    def test_copy_out_of_range_places_nothing(self, harness: ShellHarness) -> None:
        out = harness.run("copy", "to_run old_runs -i 0 5 -f model -c x == S3D")
        assert harness.que.calls == []
        assert "Index 5 is out of range" in out

    def test_to_config_writes_run_from_view(
        self, harness: ShellHarness, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        written: list[Any] = []
        fake_module = types.SimpleNamespace(
            write_config_file=lambda run, output=None: written.append(run)
        )
        monkeypatch.setitem(sys.modules, "src.que.runs_to_configs", fake_module)

        harness.run("to_config", f"to_run 0 {S3D_BY_ACC}")
        assert written == [RUNS[4]]

        out = harness.run("to_config", "to_run 3 -f model -c x == S3D")
        assert written == [RUNS[4]]
        assert "after filtering" in out


class FakeServerContext:
    """Mimics ServerContext.set_sweep_max_runs/get_state for the set_max_runs command."""

    def __init__(self, base_config: Path) -> None:
        self.sweep: dict[str, Any] = {
            "sweep_id": "abc",
            "sweep_project": "p",
            "sweep_entity": "e",
            "model": "S3D",
            "dataset": "WLASL",
            "split": "asl100",
            "base_config": str(base_config),
            "max_runs": 50,
        }
        self.completed = 48

    def set_sweep_max_runs(self, max_runs: int | None) -> int | None:
        previous = self.sweep["max_runs"]
        self.sweep["max_runs"] = max_runs
        return previous

    def get_state(self) -> ServerState:
        return ServerState(sweep=self.sweep, sweep_progress={"completed_runs": self.completed})  # type: ignore[arg-type]


class TestSetMaxRuns:
    @pytest.fixture
    def context(
        self, harness: ShellHarness, tmp_path: Path
    ) -> FakeServerContext:
        context = FakeServerContext(tmp_path / "base.py")
        harness.shell.server_context = context  # type: ignore[assignment]
        return context

    def test_sets_cap_and_records_metadata(
        self, harness: ShellHarness, context: FakeServerContext, tmp_path: Path
    ) -> None:
        out = harness.run("daemon", "set_max_runs 60")
        assert context.sweep["max_runs"] == 60
        assert "50 → 60 (progress: 48/60)" in out
        [entry] = json.loads((tmp_path / "sweep_meta.json").read_text())
        assert entry | {"recorded": None} == {
            "recorded": None,
            "event": "set_max_runs",
            "sweep_id": "abc",
            "previous_max_runs": 50,
            "max_runs": 60,
            "completed_runs": 48,
        }

    def test_unlimited(self, harness: ShellHarness, context: FakeServerContext) -> None:
        out = harness.run("daemon", "set_max_runs -u")
        assert context.sweep["max_runs"] is None
        assert "50 → unlimited" in out

    def test_cap_at_completed_reports_complete(
        self, harness: ShellHarness, context: FakeServerContext
    ) -> None:
        out = harness.run("daemon", "set_max_runs 48")
        assert context.sweep["max_runs"] == 48
        assert "(progress: 48/48 (complete))" in out

    @pytest.mark.parametrize("arg", ["", "60 -u", "0", "-3"])
    def test_rejects_missing_conflicting_or_non_positive(
        self, harness: ShellHarness, context: FakeServerContext, arg: str
    ) -> None:
        harness.run("daemon", f"set_max_runs {arg}")
        assert context.sweep["max_runs"] == 50


class FakeStateSaver:
    """Records save_state/load_state calls, as the Que and ServerContext proxies receive them."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def save_state(self, **kwargs: Any) -> None:
        self.calls.append(("save", kwargs))

    def load_state(self, in_path: Any = None) -> None:
        self.calls.append(("load", {"in_path": in_path}))


class TestSaveLoad:
    """Paths default to None -- the server's own files -- since over the SSH tunnel this
    machine's RUN_PATH/SERVER_STATE_PATH aren't the server's."""

    @pytest.fixture
    def savers(self, harness: ShellHarness) -> tuple[FakeStateSaver, FakeStateSaver]:
        que, ctx = FakeStateSaver(), FakeStateSaver()
        harness.shell.que = que  # type: ignore[assignment]
        harness.shell.server_context = ctx  # type: ignore[assignment]
        return que, ctx

    def test_save_server_defaults_to_servers_file(
        self, harness: ShellHarness, savers: tuple[FakeStateSaver, FakeStateSaver]
    ) -> None:
        harness.run("save", "server")
        assert savers[1].calls == [("save", {"out_path": None, "timestamp": None})]

    def test_save_server_timestamped(
        self, harness: ShellHarness, savers: tuple[FakeStateSaver, FakeStateSaver],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(shell_module, "make_timestamp", lambda: "T")
        harness.run("save", "server -t -op snap.json")
        assert savers[1].calls == [("save", {"out_path": Path("snap.json"), "timestamp": "T"})]

    def test_save_all_timestamps_both_files_alike(
        self, harness: ShellHarness, savers: tuple[FakeStateSaver, FakeStateSaver]
    ) -> None:
        harness.run("save", "all -t")
        [(_, que_kwargs)], [(_, ctx_kwargs)] = savers[0].calls, savers[1].calls
        assert que_kwargs["timestamp"] is not None
        assert que_kwargs == ctx_kwargs

    def test_load_server_from_path(
        self, harness: ShellHarness, savers: tuple[FakeStateSaver, FakeStateSaver]
    ) -> None:
        harness.run("load", "server -ip snap.json")
        assert savers[1].calls == [("load", {"in_path": Path("snap.json")})]


class FakeLogContext:
    """Serves `chunks` from read_log, then raises KeyboardInterrupt (the user's Ctrl+C)."""

    def __init__(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self.reads: list[tuple[str, Any]] = []
        self.cleared: list[str] = []

    def read_log(self, log: str, start: Any = None, n: int = 10) -> tuple[str, int]:
        self.reads.append((log, start))
        if not self.chunks:
            raise KeyboardInterrupt
        return self.chunks.pop(0), len(self.reads)

    def clear_log(self, log: str) -> None:
        self.cleared.append(log)


class TestLogs:
    """Logs are read through the server, so they're the server's even over the SSH tunnel."""

    @pytest.fixture
    def context(self, harness: ShellHarness, monkeypatch: pytest.MonkeyPatch) -> FakeLogContext:
        monkeypatch.setattr(shell_module.time, "sleep", lambda s: None)
        context = FakeLogContext(["a\n", "", "b\n"])
        harness.shell.server_context = context  # type: ignore[assignment]
        return context

    @pytest.mark.parametrize("flag", ["-t", "--worker"])
    def test_follows_training_log(
        self, harness: ShellHarness, context: FakeLogContext, flag: str
    ) -> None:
        out = harness.run("logs", flag)
        assert out.startswith("a\nb\n")
        assert "Stopped following the training log" in out
        assert context.reads == [("training", None), ("training", 1), ("training", 2), ("training", 3)]

    def test_clear_server_log(
        self, harness: ShellHarness, context: FakeLogContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(shell_module.sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(shell_module.Confirm, "ask", lambda *a, **kw: True)
        harness.run("logs", "-s -c")
        assert context.cleared == ["server"]
        assert context.reads == []


class FailingSaver:
    def save_state(self, **kwargs: Any) -> None:
        raise RuntimeError("disk full")


class TestRunOnce:
    """A single command run from the terminal (`que <command> ...`): its exit status says
    whether it worked."""

    def run_once(self, harness: ShellHarness, *argv: str) -> tuple[int, str]:
        harness.out.seek(0)
        harness.out.truncate()
        return harness.shell.run_once(list(argv)), harness.out.getvalue()

    def test_success(self, harness: ShellHarness) -> None:
        status, out = self.run_once(harness, "display", "to_run", "2", *S3D_BY_ACC.split())
        assert status == 0
        assert '"acc": 0.7' in out

    def test_arguments_with_spaces_survive(
        self, harness: ShellHarness, s3d_filters: Path, tmp_path: Path
    ) -> None:
        spaced = tmp_path / "with space.py"
        spaced.write_text(s3d_filters.read_text())
        status, out = self.run_once(harness, "display", "to_run", "-1", "-ip", str(spaced), "-s", "acc")
        assert status == 0
        assert '"acc": 0.7' in out

    def test_unknown_command(self, harness: ShellHarness) -> None:
        status, out = self.run_once(harness, "bogus", "x")
        assert status == 1
        assert "Unknown command: bogus" in out

    def test_bad_arguments(self, harness: ShellHarness) -> None:
        assert self.run_once(harness, "display")[0] == 1

    def test_help_is_not_a_failure(self, harness: ShellHarness) -> None:
        assert self.run_once(harness, "display", "-h")[0] == 0

    def test_exception_fails_without_claiming_success(self, harness: ShellHarness) -> None:
        harness.shell.server_context = FailingSaver()  # type: ignore[assignment]
        status, out = self.run_once(harness, "save", "server")
        assert status == 1
        assert "disk full" in out
        assert "✓" not in out

    def test_failure_does_not_carry_over(self, harness: ShellHarness) -> None:
        assert self.run_once(harness, "bogus")[0] == 1
        assert self.run_once(harness, "display", "to_run", "0")[0] == 0


class TestConfirm:
    @pytest.fixture
    def context(self, harness: ShellHarness) -> FakeLogContext:
        context = FakeLogContext([])
        harness.shell.server_context = context  # type: ignore[assignment]
        return context

    def test_refuses_without_a_terminal(
        self, harness: ShellHarness, context: FakeLogContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(shell_module.sys.stdin, "isatty", lambda: False)
        assert harness.shell.run_once(["logs", "-s", "-c"]) == 1
        assert context.cleared == []
        assert "pass --yes" in harness.out.getvalue()

    def test_assume_yes(self, harness: ShellHarness, context: FakeLogContext) -> None:
        harness.shell.assume_yes = True
        assert harness.shell.run_once(["logs", "-s", "-c"]) == 0
        assert context.cleared == ["server"]

    def test_declined_is_a_failure(
        self, harness: ShellHarness, context: FakeLogContext, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(shell_module.sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(shell_module.Confirm, "ask", lambda *a, **kw: False)
        assert harness.shell.run_once(["logs", "-s", "-c"]) == 1
        assert context.cleared == []


class TestMain:
    def test_options_before_the_command_are_que_options(self) -> None:
        args = shell_module.get_queshell_parser().parse_args(
            ["--host", "h", "-y", "logs", "-s", "--host", "x"]
        )
        assert (args.host, args.yes) == ("h", True)
        assert args.command == ["logs", "-s", "--host", "x"]

    def test_runs_one_command_non_interactively(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def no_side_effects(self: QueShell) -> None:
            raise AssertionError("one-shot mode must not show the banner or touch history")

        monkeypatch.setattr(QueShell, "_show_banner", no_side_effects)
        monkeypatch.setattr(QueShell, "_setup_history", no_side_effects)
        monkeypatch.setattr(shell_module, "tmux_manager", lambda: None)
        connected: list[dict[str, Any]] = []

        def fake_connect(**kwargs: Any) -> FakeServer:
            connected.append(kwargs)
            return FakeServer()

        monkeypatch.setattr(shell_module, "connect_manager", fake_connect)

        assert shell_module.main(["--port_server", "50001", "display", "to_run", "1"]) == 0
        assert '"acc": 0.9' in capsys.readouterr().out
        assert connected == [{"port": 50001, "max_retries": 5, "retry_delay": 2}]
        assert shell_module.main(["display", "to_run", "7"]) == 1


class TestSshTunnelMaker:
    """The tunnel is a background `ssh -N`; one that has already exited after the start-up wait
    (bad host, auth failure) is reported instead of being returned as if it were up."""

    @pytest.fixture(autouse=True)
    def _no_wait(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(shell_module.time, "sleep", lambda s: None)

    def _popen(
        self, monkeypatch: pytest.MonkeyPatch, cmd: list[str], wait: bool = False
    ) -> list[list[str]]:
        """Run `cmd` in place of ssh (waiting for it to exit if `wait`); returns the ssh commands."""
        real_popen = shell_module.subprocess.Popen
        calls: list[list[str]] = []

        def fake_popen(ssh_cmd: list[str], *args: Any, **kwargs: Any) -> Any:
            calls.append(ssh_cmd)
            proc = real_popen(cmd)
            if wait:
                proc.wait()
            return proc

        monkeypatch.setattr(shell_module.subprocess, "Popen", fake_popen)
        return calls

    def test_exited_ssh_raises_connection_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._popen(monkeypatch, [sys.executable, "-c", "raise SystemExit(255)"], wait=True)
        with pytest.raises(ConnectionError, match="code 255"):
            shell_module.ssh_tunnel_maker("host")

    def test_running_ssh_is_returned(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = self._popen(monkeypatch, [sys.executable, "-c", "import time; time.sleep(30)"])
        tunnel = shell_module.ssh_tunnel_maker("host", ssh_user="u")
        try:
            assert tunnel.poll() is None
            assert calls[0][0] == "ssh" and calls[0][-1] == "u@host"
        finally:
            tunnel.kill()
            tunnel.wait()
