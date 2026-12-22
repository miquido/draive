import os
from typing import Annotated, Final, final

from haiway import Sensitive, State, Verifier

__all__ = (
    "MAX_CREDENTIAL_BYTES",
    "ClaudeCodeApiKey",
    "ClaudeCodeCredential",
    "ClaudeCodeLocalLogin",
    "ClaudeCodeOAuthToken",
)

# a credential is written to a pipe before the process which reads it exists, it has to fit the
# capacity of a pipe, which POSIX requires to be larger than that
MAX_CREDENTIAL_BYTES: Final[int] = 4096

# every kind of OAuth credential is reported the same way
_OAUTH_REPORTED_SOURCE: Final[str] = "none"  # a token is not reported as an API key


def _credential(
    value: str,
) -> str:
    if not value or len(value.encode()) > MAX_CREDENTIAL_BYTES:
        raise ValueError(f"A credential has to have between 1 and {MAX_CREDENTIAL_BYTES} bytes")

    return value


def _directory(
    value: str | None,
) -> str | None:
    if value == "":
        raise ValueError("A configuration directory can not be empty, None is the default one")

    # policy: Claude Code would resolve a relative directory against the working directory of
    # the run, not the one draive protects - the spelling is kept as it is
    if value is not None and not os.path.isabs(os.path.expanduser(value)):
        raise ValueError("A configuration directory has to be absolute after `~` expansion")

    return value


@final
class ClaudeCodeApiKey(State):
    """Anthropic API key, the credential of runs which are billed to an API account.

    Attributes
    ----------
    value
        Value of the key, never a part of the representation of the state.
    """

    value: Annotated[str, Sensitive(), Verifier(_credential)]

    @property
    def descriptor(self) -> str:
        """Variable pointing Claude Code to the file descriptor holding the key."""
        return "CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR"

    @property
    def reported_source(self) -> str:
        """Authentication source Claude Code reports when this key is the only credential."""
        return "ANTHROPIC_API_KEY"

    @property
    def label(self) -> str:
        return "API key"


@final
class ClaudeCodeOAuthToken(State):
    """Claude Code OAuth token, the credential of runs which use a subscription.

    Attributes
    ----------
    value
        Value of the token, never a part of the representation of the state.
    """

    value: Annotated[str, Sensitive(), Verifier(_credential)]

    @property
    def descriptor(self) -> str:
        """Variable pointing Claude Code to the file descriptor holding the token."""
        return "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR"

    @property
    def reported_source(self) -> str:
        """Authentication source Claude Code reports when this token is the only credential."""
        return _OAUTH_REPORTED_SOURCE

    @property
    def label(self) -> str:
        return "OAuth token"


@final
class ClaudeCodeLocalLogin(State):
    """Credential of a local Claude Code login - a claude.ai account logged in with
    ``claude /login`` on this machine, as the user the process runs as.

    It is a pointer to the login, not a value: draive never reads, validates, copies nor watches
    it, no token of it is ever within draive. Every run points its Claude Code at the store of
    the login with ``CLAUDE_SECURESTORAGE_CONFIG_DIR``, while it keeps its own home and
    configuration directory, and Claude Code uses and renews the login there as the one of the
    user does - under the refresh lock of the store, which concurrent runs share. On macOS the
    home of the run gets links to ``~/Library/Keychains`` of the user, and to ``~/.claude`` for
    the default store, removed after the run, and the run gets ``USER``, the account of the
    keychain item. The directory of the login, and the keychains on
    macOS, are denied to the sandbox of ``Bash`` and to the file tools, under their real paths
    and the links alike - unsandboxed commands, the excluded ones as well, run as the user and
    can reach the login.

    A login which is missing, expired and not renewable, or rejected fails the run with
    ``ClaudeCodeLoginUnusable`` once Claude Code reports it, log in again with ``claude /login``.
    It is the only credential which can use the connectors of the account, Claude Code reports
    those it can not use after the run started.

    Attributes
    ----------
    config_directory
        Configuration directory of the login, ``None`` for the one the Claude Code of the user
        uses by default - ``CLAUDE_CONFIG_DIR`` of the environment when it is set and not empty,
        ``~/.claude`` otherwise. Only ``~`` is expanded, the path is used exactly as spelled: on
        macOS it selects the keychain item by its spelling, which has to be the one the Claude
        Code of the user gets as ``CLAUDE_CONFIG_DIR`` - an explicit ``~/.claude`` does not
        select the default item. It has to be absolute once ``~`` is expanded, a relative one
        fails the validation of the state; a relative ``CLAUDE_CONFIG_DIR`` fails the run with
        ``ClaudeCodeUnavailable`` before it starts.
    """

    config_directory: Annotated[str | None, Verifier(_directory)] = None

    @property
    def reported_source(self) -> str:
        """Authentication source Claude Code reports when this login is the only credential."""
        return _OAUTH_REPORTED_SOURCE

    @property
    def label(self) -> str:
        return "local login"


type ClaudeCodeCredential = ClaudeCodeApiKey | ClaudeCodeOAuthToken | ClaudeCodeLocalLogin
