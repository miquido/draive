from asyncio import CancelledError, Event, Task, create_task
from collections.abc import MutableSequence, Sequence
from types import TracebackType
from typing import Any
from uuid import UUID, uuid4

import pytest
from haiway import State, ctx

import draive
import draive.agents
from draive.agents import (
    AgentException,
    AgentMailboxFull,
    AgentMemory,
    AgentMemoryTurns,
    AgentMessage,
    AgentMessageHandled,
    AgentReentrant,
    AgentThread,
    AgentThreadBusy,
    AgentTurnLost,
    AgentUnavailable,
    AgentUnsupported,
)
from draive.models import ModelContext, ModelInput, ModelOutput, ModelToolResponse
from draive.multimodal import MultimodalContent


class _Marker(State):
    label: str


class _Resource(State):
    label: str


class _Turns:
    """Records calls of turn callables, optionally failing or blocking one of them."""

    def __init__(
        self,
        *,
        failing: str | None = None,
        blocking: str | None = None,
    ) -> None:
        self.failing: str | None = failing
        self.blocking: str | None = blocking
        self.entered: Event = Event()
        self.unblocked: Event = Event()
        self.calls: MutableSequence[str] = []
        self.extras: MutableSequence[object] = []
        self.states: MutableSequence[tuple[str | None, str | None]] = []

    def _called(
        self,
        name: str,
        extra: dict[str, Any],
    ) -> None:
        self.calls.append(name)
        self.extras.append(extra.get("extra"))
        self.states.append(
            (
                ctx.state(_Marker, default=_Marker(label="")).label or None,
                ctx.state(_Resource, default=_Resource(label="")).label or None,
            )
        )

    async def _call(
        self,
        name: str,
        extra: dict[str, Any],
    ) -> None:
        self._called(name, extra)
        if name == self.blocking:
            self.entered.set()
            await self.unblocked.wait()

        if name == self.failing:
            raise RuntimeError(name)

    def memory(self) -> AgentMemory:
        async def acquiring(thread: AgentThread, **extra: Any) -> None:
            await self._call("acquiring", extra)

        def releasing(thread: AgentThread, **extra: Any) -> None:
            self._called("releasing", extra)

        async def beginning(
            thread: AgentThread, message: ModelInput | None, **extra: Any
        ) -> ModelContext:
            await self._call("beginning", extra)
            return () if message is None else (message,)

        async def receiving(thread: AgentThread, **extra: Any) -> Sequence[ModelInput]:
            await self._call("receiving", extra)
            return (_input("received"),)

        async def recording(
            thread: AgentThread, *items: ModelOutput | ModelToolResponse, **extra: Any
        ) -> None:
            await self._call(f"recording:{len(items)}", extra)

        async def finishing(
            thread: AgentThread, context: ModelContext, **extra: Any
        ) -> Sequence[ModelInput]:
            await self._call("finishing", extra)
            return (_input("handed over"),)

        async def enqueuing(thread: AgentThread, message: ModelInput, **extra: Any) -> None:
            await self._call("enqueuing", extra)

        async def discarding(thread: AgentThread, **extra: Any) -> None:
            await self._call("discarding", extra)

        return AgentMemory(
            recalling=_unexpected,
            remembering=_unexpected,
            turns=AgentMemoryTurns(
                acquiring=acquiring,
                releasing=releasing,
                beginning=beginning,
                receiving=receiving,
                recording=recording,
                finishing=finishing,
                enqueuing=enqueuing,
                discarding=discarding,
            ),
        )


async def _unexpected(thread: AgentThread, context: ModelContext, **extra: Any) -> Any:
    raise AssertionError("turns must not use plain recall and remember")


class _Disposable:
    def __init__(
        self,
        *,
        enter_error: Exception | None = None,
        exit_error: Exception | None = None,
    ) -> None:
        self.enter_error: Exception | None = enter_error
        self.exit_error: Exception | None = exit_error
        self.entered: int = 0
        self.exited: int = 0

    async def __aenter__(self) -> State:
        self.entered += 1
        if self.enter_error is not None:
            raise self.enter_error

        return _Resource(label="resource")

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.exited += 1
        if self.exit_error is not None:
            raise self.exit_error


def _thread() -> AgentThread:
    return AgentThread.of(uuid4(), agent_uri="agent://agent")


def _input(text: str) -> ModelInput:
    return ModelInput.of(MultimodalContent.of(text))


def test_thread_and_message_have_unique_identifiers() -> None:
    thread, other = _thread(), _thread()
    assert isinstance(thread.execution, UUID)
    assert thread.execution != other.execution
    assert thread.enclosing == ()

    message = AgentMessage.of("message")
    assert message.identifier != AgentMessage.of("message").identifier
    assert AgentMessage.from_json(message.to_json()).identifier == message.identifier


@pytest.mark.parametrize(
    "error",
    [
        AgentMailboxFull,
        AgentMessageHandled,
        AgentReentrant,
        AgentThreadBusy,
        AgentTurnLost,
        AgentUnsupported,
    ],
)
def test_turn_errors_are_exported_as_their_siblings(error: type[AgentException]) -> None:
    assert issubclass(error, AgentException)
    assert getattr(draive, error.__name__) is error
    assert error.__name__ in draive.__all__
    assert AgentUnavailable.__name__ in draive.__all__


def test_turn_protocols_are_exported_from_agents_only() -> None:
    assert draive.AgentMemoryTurns is AgentMemoryTurns
    for name in (
        "Acquiring",
        "Beginning",
        "Discarding",
        "Enqueuing",
        "Finishing",
        "Receiving",
        "Recording",
        "Releasing",
    ):
        assert f"AgentMemory{name}" in draive.agents.__all__
        assert hasattr(draive.agents, f"AgentMemory{name}")
        assert f"AgentMemory{name}" not in draive.__all__


@pytest.mark.asyncio
async def test_operations_use_turns() -> None:
    turns = _Turns()
    memory = turns.memory()
    assert memory.supports_turns
    thread = _thread()
    message = _input("message")

    assert await memory.begin(thread, message, extra=1) == (message,)
    assert await memory.begin(thread, None, extra=2) == ()
    assert await memory.receive(thread, extra=3) == (_input("received"),)
    await memory.record(
        thread,
        ModelOutput.of(MultimodalContent.of("a")),
        ModelOutput.of(MultimodalContent.of("b")),
        extra=4,
    )
    assert await memory.finish(thread, (message,), extra=5) == (_input("handed over"),)
    await memory.enqueue(thread, message, extra=6)
    memory.release(thread, extra=7)
    await memory.discard(thread, extra=8)

    assert list(zip(turns.calls, turns.extras, strict=True)) == [
        ("acquiring", 1),
        ("beginning", 1),
        ("acquiring", 2),
        ("beginning", 2),
        ("receiving", 3),
        ("recording:2", 4),
        ("finishing", 5),
        ("enqueuing", 6),
        ("releasing", 7),
        ("acquiring", 8),
        ("discarding", 8),
        ("releasing", 8),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_ctx", [False, True])
async def test_memory_without_turns_uses_recall_and_remember(with_ctx: bool) -> None:
    calls: MutableSequence[tuple[str, ModelContext, object]] = []
    stored = _input("stored")

    async def recalling(thread: AgentThread, context: ModelContext, **extra: Any) -> ModelContext:
        calls.append(("recall", context, extra.get("extra")))
        return (stored, *context)

    async def remembering(thread: AgentThread, context: ModelContext, **extra: Any) -> None:
        calls.append(("remember", context, extra.get("extra")))

    memory = AgentMemory(recalling=recalling, remembering=remembering)
    if with_ctx:
        memory = memory.with_ctx(_Marker(label="marker"))

    assert not memory.supports_turns
    thread = _thread()
    message = _input("message")
    # turns are not exclusive - a second one begins while the first is not finished
    assert await memory.begin(thread, message, extra=1) == (stored, message)
    assert await memory.begin(_thread(), message, extra=2) == (stored, message)
    assert await memory.receive(thread) == ()
    await memory.record(thread, ModelOutput.of(MultimodalContent.of("output")))
    assert await memory.finish(thread, (stored, message), extra=3) == ()
    memory.release(thread)
    assert calls == [
        ("recall", (message,), 1),
        ("recall", (message,), 2),
        ("remember", (stored, message), 3),
    ]

    with pytest.raises(AgentUnsupported):
        await memory.begin(thread, None)

    with pytest.raises(AgentUnsupported):
        await memory.enqueue(thread, message)

    with pytest.raises(AgentUnsupported):
        await memory.discard(thread)

    assert len(calls) == 3


@pytest.mark.asyncio
async def test_disabled_memory_has_no_turns() -> None:
    assert not AgentMemory.disabled.supports_turns
    with pytest.raises(AgentUnsupported):
        await AgentMemory.disabled.begin(_thread(), None)

    with pytest.raises(AgentUnsupported):
        await AgentMemory.disabled.enqueue(_thread(), _input("message"))

    with pytest.raises(AgentUnsupported):
        await AgentMemory.disabled.discard(_thread())


@pytest.mark.asyncio
async def test_begin_releases_when_beginning_fails() -> None:
    turns = _Turns(failing="beginning")
    with pytest.raises(RuntimeError, match="beginning"):
        await turns.memory().begin(_thread(), None, extra=1)

    assert turns.calls == ["acquiring", "beginning", "releasing"]
    assert turns.extras == [1, 1, 1]


# a refused call does not own the turn, so it must not release it
@pytest.mark.asyncio
async def test_failing_acquire_releases_nothing() -> None:
    turns = _Turns(failing="acquiring")
    memory = turns.memory()
    with pytest.raises(RuntimeError, match="acquiring"):
        await memory.begin(_thread(), None)

    with pytest.raises(RuntimeError, match="acquiring"):
        await memory.discard(_thread())

    assert turns.calls == ["acquiring", "acquiring"]


@pytest.mark.asyncio
async def test_begin_releases_when_beginning_is_cancelled() -> None:
    turns = _Turns(blocking="beginning")
    task: Task[ModelContext] = create_task(turns.memory().begin(_thread(), None))
    await turns.entered.wait()
    task.cancel()
    with pytest.raises(CancelledError):
        await task

    assert turns.calls == ["acquiring", "beginning", "releasing"]


@pytest.mark.asyncio
async def test_discard_releases_when_discarding_fails() -> None:
    turns = _Turns(failing="discarding")
    with pytest.raises(RuntimeError, match="discarding"):
        await turns.memory().discard(_thread())

    assert turns.calls == ["acquiring", "discarding", "releasing"]


@pytest.mark.asyncio
async def test_discard_releases_when_discarding_is_cancelled() -> None:
    turns = _Turns(blocking="discarding")
    task: Task[None] = create_task(turns.memory().discard(_thread()))
    await turns.entered.wait()
    task.cancel()
    with pytest.raises(CancelledError):
        await task

    assert turns.calls == ["acquiring", "discarding", "releasing"]


@pytest.mark.asyncio
async def test_with_ctx_binds_state_everywhere_and_disposables_around_storage_only() -> None:
    turns = _Turns()
    disposable = _Disposable()
    memory = turns.memory().with_ctx(_Marker(label="marker"), disposables=(disposable,))
    thread = _thread()

    async with ctx.scope("test"):
        await memory.begin(thread, None)
        await memory.receive(thread)
        await memory.record(thread)
        await memory.finish(thread, ())
        await memory.enqueue(thread, _input("message"))
        await memory.discard(thread)

    # acquiring and releasing run without resources, the state is there regardless
    assert list(zip(turns.calls, turns.states, strict=True)) == [
        ("acquiring", ("marker", None)),
        ("beginning", ("marker", "resource")),
        ("receiving", ("marker", "resource")),
        ("recording:0", ("marker", "resource")),
        ("finishing", ("marker", "resource")),
        ("enqueuing", ("marker", "resource")),
        ("acquiring", ("marker", None)),
        ("discarding", ("marker", "resource")),
        ("releasing", ("marker", None)),
    ]
    assert disposable.entered == disposable.exited == 6


# cleanup can run out of any scope
def test_with_ctx_releases_outside_of_scope() -> None:
    turns = _Turns()
    turns.memory().with_ctx(_Marker(label="marker"), disposables=(_Disposable(),)).release(
        _thread()
    )
    assert turns.calls == ["releasing"]
