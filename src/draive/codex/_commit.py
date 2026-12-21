import asyncio
import os
import threading
from pathlib import Path
from typing import final


@final
class Commit:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._abandoned = False
        self._replaced = False

    def abandon(self) -> bool:
        if not self._lock.acquire(blocking=False):
            return False  # the record is being replaced

        try:
            if self._replaced:
                return False  # already replaced, the record is not the one of the caller anymore

            self._abandoned = True
            return True

        finally:
            self._lock.release()

    def replace(self, source: str, destination: Path) -> bool:
        with self._lock:
            if self._abandoned:
                return False

            os.replace(source, destination)
            self._replaced = True
            return True


def discard_outcome(task: asyncio.Task[None]) -> None:
    # the worker of an abandoned commit ends however it ends, a failure is of no concern then -
    # retrieved so that it is not reported as never retrieved
    if not task.cancelled():
        task.exception()
