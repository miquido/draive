from collections.abc import Sequence
from datetime import datetime
from typing import Annotated, Final, final

from haiway import Sensitive, State, Verifier

__all__ = (
    "MAX_CREDENTIAL_BYTES",
    "ClaudeCodeAccessToken",
    "ClaudeCodeApiKey",
    "ClaudeCodeCredential",
    "ClaudeCodeLocalLogin",
    "ClaudeCodeOAuthToken",
    "ClaudeCodeResolvedCredential",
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

    return value


def _aware(
    value: datetime,
) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("A moment has to carry its timezone")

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
class ClaudeCodeAccessToken(State):
    """Short-lived OAuth access token of a ``ClaudeCodeLocalLogin``, as read when a run starts.

    The run reads it from the credentials file draive writes into its private launch directory,
    never from a file descriptor, and its configuration directory links that file. The file is
    rewritten whenever the stored login of the user changes, so the token the run uses can differ
    from this one later on.

    Attributes
    ----------
    value
        Value of the token, never a part of the representation of the state.
    scopes
        Scopes the token was granted, i.e. ``user:inference`` and ``user:mcp_servers``.
    expires_at
        Moment the token expires, timezone-aware.
    """

    value: Annotated[str, Sensitive(), Verifier(_credential)]
    scopes: Sequence[str]
    expires_at: Annotated[datetime, Verifier(_aware)]

    @property
    def reported_source(self) -> str:
        """Authentication source Claude Code reports when this token is the only credential."""
        return _OAUTH_REPORTED_SOURCE

    @property
    def label(self) -> str:
        return "access token of a login"


@final
class ClaudeCodeLocalLogin(State):
    """Credential of a local Claude Code login - a claude.ai account logged in with
    ``claude /login`` on this machine, as the user the process runs as.

    It is a source of credentials, not a value. Every run reads the access token of the login
    from where Claude Code stores it - the keychain on macOS,
    ``<config directory>/.credentials.json`` elsewhere - and writes only the access token, its
    expiry and its scopes, never the refresh token, to a credentials file in its private launch
    directory (mode ``0600``), which the configuration directory of the run links. While the run
    lasts the stored login is read again every 15 seconds, and at once when the API rejects the
    token, and the file is rewritten when the token changed - the running Claude Code reads the
    file before every request, so a login renewed meanwhile is picked up without restarting the
    run.

    draive never renews the login itself: a run which starts with an expired token fails with
    ``ClaudeCodeLoginUnusable``, log in again with ``claude /login`` or open Claude Code so it
    renews the login. A run whose token expires while it lasts fails once the API rejects it,
    unless the login is renewed in time. It is the only credential with the ``user:mcp_servers``
    scope the connectors of the account need, ``claude setup-token`` tokens are inference only.

    Attributes
    ----------
    config_directory
        Configuration directory of the login, ``None`` for the one the Claude Code of the user
        uses by default - ``CLAUDE_CONFIG_DIR`` of the environment when it is set, ``~/.claude``
        otherwise. On macOS it selects the keychain item: without a directory and without
        ``CLAUDE_CONFIG_DIR`` the default item of Claude Code, otherwise the item of the given
        directory, which has to be the same string (after ``~`` expansion) the Claude Code of
        the user gets as ``CLAUDE_CONFIG_DIR`` - an explicit ``~/.claude`` does not select the
        default item. The directory is never readable by the run.
    """

    config_directory: Annotated[str | None, Verifier(_directory)] = None


type ClaudeCodeCredential = ClaudeCodeApiKey | ClaudeCodeOAuthToken | ClaudeCodeLocalLogin
type ClaudeCodeResolvedCredential = ClaudeCodeApiKey | ClaudeCodeOAuthToken | ClaudeCodeAccessToken
