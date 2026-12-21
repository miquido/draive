import asyncio
from typing import NamedTuple, final

__all__ = ("Deadline",)


@final
class Deadline(NamedTuple):
    at: float  # on the clock of the running event loop

    @staticmethod
    def after(seconds: float, /) -> Deadline:
        return Deadline(asyncio.get_running_loop().time() + seconds)

    def remaining(self) -> float:
        return max(0.0, self.at - asyncio.get_running_loop().time())

    def expired(self) -> bool:
        return asyncio.get_running_loop().time() >= self.at
