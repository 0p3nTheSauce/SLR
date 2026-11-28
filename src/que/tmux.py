import inspect
import subprocess
from contextlib import contextmanager
from logging import ERROR, INFO, Logger

SESH_NAME = "train"


class tmux_manager:
    def __init__(
        self,
        sesh_name: str = SESH_NAME,
        logger: Logger | None = None,
        init_lazy: bool = True,
    ) -> None:
        self.sesh_name = sesh_name
        self.logger = logger

        if init_lazy:
            self.initialized = False
        else:            
            self.init_sesssion()
            self.initialized = True
                    
                    
    def print_logger(self, msg: str, level: int = INFO, include_caller: bool = False) -> None:
        """Print to logger if exists, else print to console

        Args:
            msg (str): Message to print
            level (int): Logging level (default: INFO)
            include_caller (bool): Whether to prepend caller function name
        """
        if include_caller:
            caller = inspect.currentframe()
            assert caller is not None
            caller = caller.f_back
            assert caller is not None
            caller = caller.f_code.co_name
            msg = f"[{caller}] {msg}"
        
        if self.logger is not None:
            self.logger.log(level, msg)
        else:
            print(msg)
            
    @contextmanager
    def subprocess_error_handler(self, cmd: str):
        """Context manager to handle subprocess errors

        Args:
            cmd (str): The command being run
        """
        try:
            yield
        except subprocess.CalledProcessError as e:
            self.print_logger(f"Error occurred while running command: {cmd}", ERROR, include_caller=True)
            self.print_logger(f"Error details: {e.stderr}", ERROR, include_caller=True)

    def setup_tmux_session(self) -> subprocess.CompletedProcess[bytes] | None:
        """
        Create the train tmux session
        
        :return: CompletedProcess if successful, None if failed
        :rtype: CompletedProcess[bytes] | None
        """
        #tmux new-session \; split-window -h
        create_sesh_cmd = [
            "tmux", 
            "new",
            "-d",
            "-s",
            self.sesh_name
        ]
            
        with self.subprocess_error_handler(" ".join(create_sesh_cmd)):
            return subprocess.run(create_sesh_cmd, check=True)

    def check_tmux_session(self) -> subprocess.CompletedProcess[bytes] | None:
        """
        Check if the tmux session exists

        :return: CompletedProcess if successful, None if failed
        :rtype: CompletedProcess[bytes] | None
        """
        tmux_cmd = ["tmux", "has-session", "-t", f"{self.sesh_name}"]
        with self.subprocess_error_handler(" ".join(tmux_cmd)):
            return subprocess.run(tmux_cmd, check=True)
    
    def init_sesssion(self) -> None:
        """Check if tmux session exists, if not create it. Should be called before any other method."""
        with self.subprocess_error_handler("Initial tmux session check"):
            res = self.check_tmux_session()
            if res is None:
                self.print_logger("Tmux session not found, creating new session...")
                res = self.setup_tmux_session()
                if res is not None:
                    self.print_logger("Tmux session created.")
    
    
    def join_session(self) -> subprocess.CompletedProcess[bytes] | None:
        """
        Join the tmux session

        :return: CompletedProcess if successful, None if failed
        :rtype: CompletedProcess[bytes] | None
        """
        if not self.initialized:
            self.init_sesssion()
            self.initialized = True

        tmux_cmd = ["tmux", "attach-session", "-t", f"{self.sesh_name}"]
    
        with self.subprocess_error_handler(" ".join(tmux_cmd)):
            return subprocess.run(tmux_cmd, check=True)
