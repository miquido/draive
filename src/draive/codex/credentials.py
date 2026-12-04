from typing import Annotated, Protocol, final

from haiway import Sensitive, State, Verifier

from draive.codex._validation import nonempty

__all__ = ("CodexApiKey", "CodexChatGPTToken", "CodexCredential", "CodexTokenRefreshing")


@final
class CodexApiKey(State):
    """Explicit OpenAI API credential, omitted from representations.

    Attributes
    ----------
    value : str
        Nonempty API key sent over the private app-server input stream. It is not
        placed in command arguments or inherited from the interactive user's login.

    Raises
    ------
    ValidationError
        When the key is empty or contains only whitespace.
    """

    value: Annotated[str, Sensitive(), Verifier(nonempty)]


class CodexTokenRefreshing(Protocol):
    """Application refresh of an expired ChatGPT access token.

    Called when Codex receives ``401 Unauthorized``. Calls run inside the agent context and
    share the invocation deadline, a failing or slower call fails the invocation as
    ``CodexFailed`` or ``CodexTimedOut`` without exposing the exception text. Cancelled calls
    get up to ``stop_grace`` seconds to finish cleanup, as other application callbacks do.
    """

    async def __call__(self, reason: str, previous_account_id: str | None, /) -> CodexChatGPTToken:
        """Provide a fresh token.

        Parameters
        ----------
        reason : str
            Native reason of the refresh, currently ``unauthorized``.
        previous_account_id : str | None
            Account Codex was using, a hint for applications managing multiple accounts.

        Returns
        -------
        CodexChatGPTToken
            Replacement credential. Its own ``refreshing`` is not used.
        """
        ...


@final
class CodexChatGPTToken(State):
    """Externally managed ChatGPT authentication for an isolated Codex process.

    Attributes
    ----------
    access_token : str
        Nonempty current access token, excluded from representations. The application
        owns refresh; the adapter does not read or refresh the interactive login.
    account_id : str
        Nonempty ChatGPT account identifier associated with the token.
    plan_type : str | None, default=None
        Optional subscription plan reported by the application. Using this credential
        automatically enables the experimental app-server API capability.
    refreshing : CodexTokenRefreshing | None, default=None
        Optional application refresh answering the app-server when the token is rejected.
        Without it the refresh request is rejected as unsupported.

    Raises
    ------
    ValidationError
        When the access token or account identifier is empty or only whitespace.
    """

    access_token: Annotated[str, Sensitive(), Verifier(nonempty)]
    account_id: Annotated[str, Verifier(nonempty)]
    plan_type: str | None = None
    refreshing: CodexTokenRefreshing | None = None


type CodexCredential = CodexApiKey | CodexChatGPTToken
"""Explicit authentication for an isolated Codex invocation."""
