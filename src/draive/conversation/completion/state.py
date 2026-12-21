from collections.abc import Iterable, Sequence
from typing import Any, final, overload

from haiway import State, ctx, statemethod

from draive.conversation.completion.default import conversation_completion
from draive.conversation.completion.types import ConversationCompleting
from draive.conversation.state import ConversationMemory
from draive.conversation.types import ConversationOutputStream, ConversationTurn
from draive.models import (
    ModelInstructions,
)
from draive.multimodal import (
    Multimodal,
    Template,
    TemplatesRepository,
)
from draive.tools import Tool, Toolbox
from draive.utils.limits import DEFAULT_MAX_ITERATIONS, verify_max_iterations

__all__ = ("Conversation",)


@final
class Conversation(State):
    @overload
    @classmethod
    def completion(  # pyright: ignore[reportInconsistentOverload]
        # it seems to be pyright limitation and false positive
        cls,
        *,
        instructions: Template | ModelInstructions = "",
        tools: Toolbox | Iterable[Tool] = Toolbox.empty,
        memory: Sequence[ConversationTurn] | ConversationMemory = ConversationMemory.disabled,
        message: Template | Multimodal,
        max_iterations: int | None = DEFAULT_MAX_ITERATIONS,
        **extra: Any,
    ) -> ConversationOutputStream: ...

    @overload
    def completion(
        self,
        *,
        instructions: Template | ModelInstructions = "",
        tools: Toolbox | Iterable[Tool] = Toolbox.empty,
        memory: Sequence[ConversationTurn] | ConversationMemory = ConversationMemory.disabled,
        message: Template | Multimodal,
        max_iterations: int | None = DEFAULT_MAX_ITERATIONS,
        **extra: Any,
    ) -> ConversationOutputStream: ...

    @statemethod
    async def completion(
        self,
        *,
        instructions: Template | ModelInstructions = "",
        tools: Toolbox | Iterable[Tool] = Toolbox.empty,
        memory: Sequence[ConversationTurn] | ConversationMemory = ConversationMemory.disabled,
        message: Template | Multimodal,
        max_iterations: int | None = DEFAULT_MAX_ITERATIONS,
        **extra: Any,
    ) -> ConversationOutputStream:
        """Stream a conversation completion for a message, running requested tools.

        Completion and tool execution alternate until the model answers without
        requesting tools, or a tool with ``handling="output"`` provides the output
        directly. The user message and the assistant turn are remembered once the
        stream is fully consumed.

        Parameters
        ----------
        instructions : Template | ModelInstructions, default=""
            Static instructions or a template resolved before the completion.
        tools : Toolbox | Iterable[Tool], default=Toolbox.empty
            Tools available to the model.
        memory : Sequence[ConversationTurn] | ConversationMemory
            Conversation memory, or constant turns used as its context.
            Defaults to ``ConversationMemory.disabled``.
        message : Template | Multimodal
            User message, or a template resolved before the completion.
        max_iterations : int | None, default=32
            Safety limit of completion rounds, ``None`` disables it.
        **extra : Any
            Additional options forwarded to the completion.

        Returns
        -------
        ConversationOutputStream
            Stream of content and reasoning chunks and tool events. Consumers
            stopping before its end should close it, i.e. through ``ctx.closing``.

        Raises
        ------
        ValueError
            When ``max_iterations`` is lower than 1, as the stream starts.
        ConversationException
            When the model keeps requesting tools after ``max_iterations`` rounds.
        Exception
            Propagates model, tool and memory failures.
        """
        verify_max_iterations(max_iterations)
        async with ctx.scope("conversation"):
            if isinstance(instructions, Template):
                ctx.record_info(
                    attributes={"instructions.template": instructions.identifier},
                )
                instructions = await TemplatesRepository.resolve_str(instructions)

            if isinstance(message, Template):
                ctx.record_info(
                    attributes={"message.template": message.identifier},
                )
                message = await TemplatesRepository.resolve(message)

            if not isinstance(memory, ConversationMemory):
                memory = ConversationMemory.constant(memory)

            completion_stream: ConversationOutputStream = self._completing(
                instructions=instructions,
                toolbox=Toolbox.of(tools),
                memory=memory,
                message=message,
                max_iterations=max_iterations,
                **extra,
            )
            try:
                async for chunk in completion_stream:
                    yield chunk

            finally:
                # release the completion when the consumer stops before its end
                await completion_stream.aclose()

    _completing: ConversationCompleting

    def __init__(
        self,
        completing: ConversationCompleting = conversation_completion,
    ) -> None:
        super().__init__(_completing=completing)
