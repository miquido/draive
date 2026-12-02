import os
import shutil
from collections.abc import Callable
from pathlib import Path


def remove_tree(root: Path) -> bool:
    def writable(function: Callable[..., object], path: str, error: BaseException) -> None:
        # commands can leave unreadable or read-only entries behind; grant owner access
        # and remove the entry again instead of retrying the failed call as it was
        if not isinstance(error, PermissionError):
            raise error
        target = Path(path)
        if target != root and target.parent.is_relative_to(root):
            target.parent.chmod(0o700)
        if target.is_dir() and not target.is_symlink():
            target.chmod(0o700)
            if function is os.rmdir:
                target.rmdir()
            else:
                shutil.rmtree(target, onexc=writable)
        else:
            target.unlink()

    try:
        shutil.rmtree(root, onexc=writable)
    except Exception:
        return False
    return True
