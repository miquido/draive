from collections.abc import Awaitable, Callable

from draive.guardrails.types import GuardrailsException, GuardrailsFailure

__all__ = ("translated",)


async def translated[Result, Verdict: GuardrailsException](
    call: Awaitable[Result],
    /,
    *,
    verdict: type[Verdict],
    blocked: Callable[[GuardrailsException], Verdict],
    failure: str,
) -> Result:
    # a guardrails implementation may raise its verdict directly, report its own failure,
    # block with any other guardrails exception or fail with an arbitrary error
    try:
        return await call

    except verdict, GuardrailsFailure:
        raise

    except GuardrailsException as exc:
        raise blocked(exc) from exc

    except Exception as exc:
        raise GuardrailsFailure(
            f"{failure}: {exc}",
            cause=exc,
            meta={"error_type": exc.__class__.__name__},
        ) from exc
