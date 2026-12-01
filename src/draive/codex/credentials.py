from typing import Annotated, final

from haiway import Sensitive, State, Verifier

__all__ = ("CodexApiKey", "CodexChatGPTToken", "CodexCredential")


def _nonempty(value: str) -> str:
    if not value.strip():
        raise ValueError("A credential value cannot be empty")
    return value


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

    value: Annotated[str, Sensitive(), Verifier(_nonempty)]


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

    Raises
    ------
    ValidationError
        When the access token or account identifier is empty or only whitespace.
    """

    access_token: Annotated[str, Sensitive(), Verifier(_nonempty)]
    account_id: Annotated[str, Verifier(_nonempty)]
    plan_type: str | None = None


type CodexCredential = CodexApiKey | CodexChatGPTToken
"""Explicit authentication for an isolated Codex invocation."""
