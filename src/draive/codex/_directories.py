from pathlib import Path
from typing import NamedTuple, final

from draive.utils._files import remove_tree


@final
class Directories(NamedTuple):
    workspace: str
    home: str
    config: str
    temporary: str
    shell_home: str
    shell_temporary: str

    @staticmethod
    def prepare(root: Path, configured: str | None, /) -> Directories:
        # the commands get a home and a temporary directory of their own - the app-server runs
        # outside of the sandbox and reads files of its home (git configuration, shell startup
        # files) and of its temporary directory, commands must not write them
        home, config, temporary, shell_home, shell_temporary = (
            root / name for name in ("home", "codex", "tmp", "shell-home", "shell-tmp")
        )
        # nothing of a previous run may be found in the temporary directories
        for path in (temporary, shell_temporary):
            if not remove_tree(path):
                raise OSError("Unable to clear the Codex temporary directory")
        for path in (home, config, temporary, shell_home, shell_temporary):
            private_directory(path)
        if configured is None:
            workspace = root / "workspace"
            workspace.mkdir(mode=0o700, exist_ok=True)
        else:
            workspace = Path(configured).expanduser().resolve()
            if not workspace.is_dir():
                raise ValueError("The Codex working directory does not exist")
        return Directories(
            workspace=str(workspace),
            home=str(home),
            config=str(config),
            temporary=str(temporary),
            shell_home=str(shell_home),
            shell_temporary=str(shell_temporary),
        )


def private_directory(path: Path, *, parents: bool = False, enforce: bool = True) -> None:
    path.mkdir(mode=0o700, parents=parents, exist_ok=True)
    if enforce:
        path.chmod(0o700)  # reused directories stay private as well
