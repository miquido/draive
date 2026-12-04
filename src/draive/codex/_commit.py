import os
import threading
from pathlib import Path
from typing import final


@final
class Commit:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._abandoned = False

    def abandon(self) -> bool:
        if not self._lock.acquire(blocking=False):
            return False  # the record is being replaced

        try:
            self._abandoned = True
            return True

        finally:
            self._lock.release()

    def replace(self, source: str, destination: Path) -> bool:
        with self._lock:
            if self._abandoned:
                return False

            os.replace(source, destination)
            return True
