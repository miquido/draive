import shutil
from collections.abc import Iterable
from os.path import abspath
from types import TracebackType
from typing import final

from haiway import State, getenv_str

from draive.codex.credentials import CodexApiKey, CodexCredential
from draive.codex.runtime import run
from draive.codex.types import CodexApprovalHandling, CodexRunner, CodexUnavailable

__all__ = ("Codex",)


@final
class Codex:
    """Install scoped access to the Codex app-server executable.

    Each consumed agent call owns a fresh process. The disposable installs its
    capability in ``ctx.scope``; it does not start a shared background server.
    The private credential store is ephemeral unless raw configuration overrides it.

    Parameters
    ----------
    credential : CodexCredential | None, default=None
        Explicit API key or externally managed ChatGPT token. Defaults to
        ``CODEX_API_KEY``, then ``OPENAI_API_KEY``. User logins are never inherited.
    binary : str | None, default=None
        Executable path, resolved from ``CODEX_BINARY`` and PATH when omitted.
    handling : CodexApprovalHandling | None, default=None
        Optional handler for command and file change approvals. It runs in Python with
        the scope's permissions and can approve sandbox escalation. Without it, approval
        requests are declined. Other server requests get built-in replies, and unknown
        methods are rejected.

    Raises
    ------
    CodexUnavailable
        When entering the scope without an executable or credential.
    """

    __slots__ = ("_binary", "_credential", "_handling")

    def __init__(
        self,
        *,
        credential: CodexCredential | None = None,
        binary: str | None = None,
        handling: CodexApprovalHandling | None = None,
    ) -> None:
        self._credential = credential
        self._binary = binary
        self._handling = handling

    def __repr__(self) -> str:
        return "Codex()"

    async def __aenter__(self) -> Iterable[State]:
        """Resolve access and install the scoped execution capability.

        Returns
        -------
        Iterable[State]
            A ``CodexRunner`` binding for calls made within the scope.

        Raises
        ------
        CodexUnavailable
            When the executable cannot be resolved or credentials are missing.
        """
        binary = shutil.which(self._binary or getenv_str("CODEX_BINARY", default="codex"))
        if binary is None:
            raise CodexUnavailable("Codex executable not found; configure binary or CODEX_BINARY")
        credential = self._credential
        if credential is None:
            key = getenv_str("CODEX_API_KEY", default="") or getenv_str(
                "OPENAI_API_KEY", default=""
            )
            if not key:
                raise CodexUnavailable("Provide a Codex credential or set CODEX_API_KEY")
            credential = CodexApiKey(value=key)
        return (
            CodexRunner(
                binary=abspath(binary), credential=credential, running=run, handling=self._handling
            ),
        )

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Release the disposable's scope; execution streams own process cleanup.

        Parameters
        ----------
        exc_type : type[BaseException] | None
            Exception type passed by the context manager.
        exc_val : BaseException | None
            Exception instance passed by the context manager.
        exc_tb : TracebackType | None
            Exception traceback passed by the context manager.
        """
        pass  # execution streams own the processes and their cleanup
