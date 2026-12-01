import shutil
from collections.abc import Callable
from pathlib import Path


def remove_tree(root: Path) -> bool:
    def writable(function: Callable[[str], object], path: str, error: BaseException) -> None:
        # commands can leave read-only directories behind; grant owner access and retry
        if not isinstance(error, PermissionError) or Path(path) == root:
            raise error
        target = Path(path)
        target.parent.chmod(0o700)
        if target.is_dir() and not target.is_symlink():
            target.chmod(0o700)
        function(path)

    try:
        shutil.rmtree(root, onexc=writable)
    except OSError:
        return False
    return True
