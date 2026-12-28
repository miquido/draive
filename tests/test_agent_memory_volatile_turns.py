import logging
from asyncio import (
    CancelledError,
    Event,
    Task,
    create_task,
    gather,
    get_running_loop,
    sleep,
)
from collections.abc import Callable, Coroutine, Iterator, Mapping, MutableSequence, Sequence
from itertools import product
from types import TracebackType
from typing import Any
from uuid import UUID, uuid4

import pytest
from haiway import Meta, State, ctx

from draive.agents import (
    AgentMailboxFull,
    AgentMemory,
    AgentMemoryTurns,
    AgentMessageHandled,
    AgentReentrant,
    AgentRequestAccepted,
    AgentRequestRejected,
    AgentThread,
    AgentThreadBusy,
    AgentTurnLost,
)
from draive.agents._turns import (
    AgentTurnsGate,
    BackgroundStart,
    JournalItem,
    answered_split,
)
from draive.agents._volatile import VolatileThreads
from draive.models import (
    ModelContext,
    ModelInput,
    ModelOutput,
    ModelToolRequest,
    ModelToolResponse,
)
from draive.models._context import ContextItem, context_merged, interruption_response
from draive.multimodal import MultimodalContent
from tests._agent_memory import direct_output as _direct_output
from tests._agent_memory import message as _message
from tests._agent_memory import output as _output
from tests._agent_memory import requesting as _requesting
from tests._agent_memory import response as _response
from tests._agent_memory import thread_of as _thread
from tests._agent_turns import CLOSED_OUTPUT, REFUSED_ANSWER, refused


def _threads(memory: AgentMemory) -> VolatileThreads:
    assert memory._turns is not None
    return memory._turns.releasing.__self__


def _stored(
    memory: AgentMemory,
    thread: AgentThread,
) -> tuple[ModelContext, Sequence[JournalItem], Sequence[ModelInput]]:
    """Snapshot, journal and queue of the thread."""
    threads = _threads(memory)
    stored = threads._threads.get((thread.agent_uri, thread.identifier), threads._initial)
    return (stored.snapshot, stored.journal, stored.queue)


def _completed_at_once[Result](coroutine: Coroutine[Any, Any, Result]) -> Result:
    try:
        coroutine.send(None)

    except StopIteration as result:
        return result.value

    coroutine.close()
    raise AssertionError("suspended")


def _assert_idle(
    memory: AgentMemory,
    thread: AgentThread,
) -> None:
    assert _threads(memory)._gate._turns == {}
    assert memory._turns is not None
    probe = _thread(thread)
    _completed_at_once(memory._turns.acquiring(probe))
    memory.release(probe)
    assert _threads(memory)._gate._turns == {}


async def _waiting[Result](coroutine: Coroutine[Any, Any, Result]) -> Task[Result]:
    """Start the call and let it reach its wait for the turn."""
    task = create_task(coroutine)
    await sleep(0)
    assert not task.done()
    return task


class _Clock:
    def __init__(self) -> None:
        self.now: float = 1000.0

    async def advance(self, seconds: float) -> None:
        self.now += seconds
        for _ in range(4):  # run due timers, then the tasks they wake
            await sleep(0)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], _Clock]]:
    def install() -> _Clock:
        clock = _Clock()
        monkeypatch.setattr(get_running_loop(), "time", lambda: clock.now)
        return clock

    yield install


# IF
@pytest.mark.parametrize(
    "arguments",
    [
        {"queue_limit": 0},
        {"queue_limit": -1},
        {"turn_timeout": 0},
        {"turn_timeout": -1.0},
        {"turn_timeout": float("nan")},
        {"turn_timeout": float("inf")},
        {"turn_timeout": float("-inf")},
    ],
)
def test_limits_are_validated(arguments: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        AgentMemory.volatile(**arguments)


@pytest.mark.asyncio
async def test_second_turn_waits_for_the_first_to_end() -> None:
    memory = AgentMemory.volatile()
    first = _thread()
    a, b = _message("a"), _message("b")
    context = await memory.begin(first, a)
    second = _thread(first)
    waiting = await _waiting(memory.begin(second, b))

    assert await memory.finish(first, (*context, _output("answer a"))) == ()
    context = await waiting
    assert context == (a, _output("answer a"), b)
    assert await memory.finish(second, (*context, _output("answer b"))) == ()

    assert _stored(memory, first) == ((a, _output("answer a"), b, _output("answer b")), (), ())
    _assert_idle(memory, first)


@pytest.mark.asyncio
async def test_turns_of_different_threads_do_not_wait() -> None:
    memory = AgentMemory.volatile()
    first = _thread()
    other_agent = AgentThread.of(first.identifier, agent_uri="agent://other")
    _completed_at_once(memory.begin(first, _message("a")))
    _completed_at_once(memory.begin(_thread(), _message("b")))
    _completed_at_once(memory.begin(other_agent, _message("c")))


@pytest.mark.asyncio
async def test_turns_are_granted_in_order_of_waits() -> None:
    memory = AgentMemory.volatile()
    owner = _thread()
    granted: MutableSequence[str] = []

    async def respond(name: str, message: ModelInput | None) -> None:
        thread = _thread(owner)
        await memory.begin(thread, message)
        granted.append(name)
        await sleep(0)
        memory.release(thread)

    async def discard() -> None:
        await memory.discard(_thread(owner))
        granted.append("discard")

    await memory.begin(owner, None)
    tasks = [
        await _waiting(respond("respond", _message("a"))),
        await _waiting(respond("resume", None)),
        await _waiting(discard()),
        await _waiting(respond("last", None)),
    ]
    memory.release(owner)
    await gather(*tasks)

    assert granted == ["respond", "resume", "discard", "last"]
    _assert_idle(memory, owner)


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["finish", "release"])
async def test_call_arriving_when_a_turn_ends_queues_behind_waiters(ending: str) -> None:
    memory = AgentMemory.volatile()
    owner = _thread()
    second, late = _thread(owner), _thread(owner)
    await memory.begin(owner, None)
    waiting = await _waiting(memory.begin(second, None))

    # the waiter was granted the turn, although it did not run yet
    if ending == "finish":
        _completed_at_once(memory.finish(owner, ()))

    else:
        memory.release(owner)

    arriving = memory.begin(late, None)
    arriving.send(None)  # suspended - it has to wait
    await waiting
    arriving.close()
    memory.release(second)
    _assert_idle(memory, owner)


@pytest.mark.asyncio
async def test_waiting_for_a_turn_is_limited() -> None:
    memory = AgentMemory.volatile(turn_timeout=0.05)
    owner = _thread()
    await memory.begin(owner, None)
    stored = _stored(memory, owner)
    loop = get_running_loop()

    async def elapsed(call: Coroutine[Any, Any, Any]) -> float:
        started = loop.time()
        with pytest.raises(AgentThreadBusy):
            await call

        return loop.time() - started

    durations = await gather(
        elapsed(memory.begin(_thread(owner), _message("a"))),
        elapsed(memory.begin(_thread(owner), None)),
        elapsed(memory.discard(_thread(owner))),
    )
    assert all(duration >= 0.049 for duration in durations)  # timers have a clock resolution
    assert _stored(memory, owner) == stored
    await memory.receive(owner)  # still owned

    memory.release(owner)
    _assert_idle(memory, owner)


# counted for each waiter from the start of its wait
@pytest.mark.asyncio
async def test_default_limit_of_waiting(clock: Callable[[], _Clock]) -> None:
    time = clock()
    memory = AgentMemory.volatile()
    owner = _thread()
    await memory.begin(owner, None)
    first = await _waiting(memory.begin(_thread(owner), None))
    await time.advance(300)
    second = await _waiting(memory.begin(_thread(owner), None))

    await time.advance(299)
    assert not first.done()
    await time.advance(1)
    assert isinstance(first.exception(), AgentThreadBusy)

    await time.advance(299)
    assert not second.done()
    await time.advance(1)
    assert isinstance(second.exception(), AgentThreadBusy)

    memory.release(owner)
    _assert_idle(memory, owner)


@pytest.mark.asyncio
async def test_unlimited_waiting(clock: Callable[[], _Clock]) -> None:
    time = clock()
    memory = AgentMemory.volatile(turn_timeout=None)
    owner = _thread()
    await memory.begin(owner, None)
    second = _thread(owner)
    waiting = await _waiting(memory.begin(second, None))
    await time.advance(10_000_000)
    assert not waiting.done()

    memory.release(owner)
    await waiting
    memory.release(second)
    _assert_idle(memory, owner)


# the limit is for waiting only
@pytest.mark.asyncio
async def test_granted_turn_is_not_limited(clock: Callable[[], _Clock]) -> None:
    time = clock()
    memory = AgentMemory.volatile()
    owner = _thread()
    second = _thread(owner)
    await memory.begin(owner, None)
    waiting = await _waiting(memory.begin(second, None))
    memory.release(owner)
    await waiting

    await time.advance(10_000)
    await memory.receive(second)
    memory.release(second)
    _assert_idle(memory, owner)


# whichever comes first in an event loop iteration wins, never both
@pytest.mark.asyncio
@pytest.mark.parametrize("granted", [True, False])
@pytest.mark.parametrize("following", [True, False])
async def test_timeout_and_end_of_turn_at_once(
    caplog: pytest.LogCaptureFixture,
    clock: Callable[[], _Clock],
    granted: bool,
    following: bool,
) -> None:
    time = clock()
    memory = AgentMemory.volatile(turn_timeout=10)
    owner = _thread()
    second, third = _thread(owner), _thread(owner)
    await memory.begin(owner, None)
    waiting = await _waiting(memory.begin(second, None))
    # both timers are due in the same iteration, before the waiter can run
    get_running_loop().call_later(9.9 if granted else 10.1, memory.release, owner)
    await time.advance(5)  # the following one starts later, so it does not time out
    last = await _waiting(memory.begin(third, None)) if following else None
    await time.advance(6)

    if granted:
        await waiting
        memory.release(second)

    else:
        with pytest.raises(AgentThreadBusy):
            await waiting

    if last is not None:
        await last
        memory.release(third)

    # neither a false timeout nor a failure within the event loop
    assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == (not granted)
    _assert_idle(memory, owner)


# the wait times out and is cancelled before the waiter runs
@pytest.mark.asyncio
async def test_timeout_and_cancellation_at_once(clock: Callable[[], _Clock]) -> None:
    time = clock()
    memory = AgentMemory.volatile(turn_timeout=10)
    owner = _thread()
    await memory.begin(owner, None)
    waiting = await _waiting(memory.begin(_thread(owner), None))
    get_running_loop().call_later(10.1, waiting.cancel)
    await time.advance(11)
    with pytest.raises(CancelledError):
        await waiting

    memory.release(owner)
    _assert_idle(memory, owner)


@pytest.mark.asyncio
async def test_cancelled_waiter_leaves_the_line_without_a_trace() -> None:
    memory = AgentMemory.volatile()
    owner = _thread()
    await memory.begin(owner, None)
    first = await _waiting(memory.begin(_thread(owner), _message("dropped")))
    second_thread = _thread(owner)
    second = await _waiting(memory.begin(second_thread, None))

    first.cancel()
    with pytest.raises(CancelledError):
        await first

    assert not second.done()
    memory.release(owner)
    assert await second == ()
    memory.release(second_thread)
    assert _stored(memory, owner) == ((), (), ())
    _assert_idle(memory, owner)


@pytest.mark.asyncio
async def test_cancelled_waiter_in_the_middle_of_the_line() -> None:
    memory = AgentMemory.volatile()
    owner = _thread()
    threads = [_thread(owner) for _ in range(3)]
    await memory.begin(owner, None)
    tasks = [await _waiting(memory.begin(thread, None)) for thread in threads]

    tasks[1].cancel()
    with pytest.raises(CancelledError):
        await tasks[1]

    memory.release(owner)
    await tasks[0]
    assert not tasks[2].done()
    memory.release(threads[0])
    await tasks[2]
    memory.release(threads[2])
    _assert_idle(memory, owner)


# in both orders within one event loop iteration
@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["finish", "release"])
@pytest.mark.parametrize("cancelled_first", [True, False])
@pytest.mark.parametrize("following", [True, False])
@pytest.mark.parametrize("operation", ["begin", "discard"])
async def test_turn_ends_and_next_waiter_is_cancelled_at_once(
    ending: str,
    cancelled_first: bool,
    following: bool,
    operation: str,
) -> None:
    memory = AgentMemory.volatile()
    owner = _thread()
    second, third = _thread(owner), _thread(owner)
    await memory.begin(owner, None)
    waiting: Task[Any] = await _waiting(
        memory.begin(second, _message("dropped"))
        if operation == "begin"
        else memory.discard(second)
    )
    last = await _waiting(memory.begin(third, None)) if following else None

    if cancelled_first:
        waiting.cancel()

    if ending == "finish":
        _completed_at_once(memory.finish(owner, ()))

    else:
        memory.release(owner)

    if not cancelled_first:
        waiting.cancel()

    with pytest.raises(CancelledError):
        await waiting

    if last is not None:
        assert await last == ()
        memory.release(third)

    assert _stored(memory, owner) == ((), (), ())
    _assert_idle(memory, owner)


# a waiter closed instead of being cancelled
@pytest.mark.asyncio
@pytest.mark.parametrize("granted", [True, False])
async def test_closed_waiter_leaves_the_line(granted: bool) -> None:
    memory = AgentMemory.volatile()
    owner = _thread()
    await memory.begin(owner, None)
    waiting = memory.begin(_thread(owner), None)
    waiting.send(None)
    if granted:
        memory.release(owner)
        waiting.close()

    else:
        waiting.close()
        memory.release(owner)

    _assert_idle(memory, owner)


# no turn is lost or granted twice however calls end
@pytest.mark.asyncio
async def test_turns_stay_exclusive_under_cancellations() -> None:
    memory = AgentMemory.volatile(turn_timeout=None)
    thread = _thread()
    active: MutableSequence[UUID] = []
    completed: MutableSequence[int] = []

    async def turn(index: int) -> None:
        execution = _thread(thread)
        await memory.begin(execution, None)
        try:
            active.append(execution.execution)
            for _ in range(index % 3):
                assert active == [execution.execution]
                await sleep(0)

            completed.append(index)

        finally:
            active.remove(execution.execution)
            memory.release(execution)

    tasks = [create_task(turn(index)) for index in range(200)]
    for step, index in enumerate(range(0, 200, 3)):
        if step % 2:
            await sleep(0)

        tasks[index].cancel()

    await gather(*tasks, return_exceptions=True)
    assert set(completed) >= {index for index in range(200) if index % 3}
    assert completed == sorted(completed)
    _assert_idle(memory, thread)


@pytest.mark.asyncio
async def test_agent_reaching_itself_is_refused() -> None:
    memory = AgentMemory.volatile()
    owner = _thread()
    message = _message("a")
    await memory.begin(owner, message)
    waiter = _thread(owner)
    waiting = await _waiting(memory.begin(waiter, None))

    # through any depth of nested calls
    nested = _thread(owner, enclosing=(uuid4(), owner.execution, uuid4()))
    for reentering in (nested, owner):
        with pytest.raises(AgentReentrant):
            _completed_at_once(memory.begin(reentering, _message("b")))

        with pytest.raises(AgentReentrant):
            _completed_at_once(memory.discard(reentering))

    # the outer turn is not affected
    assert not waiting.done()
    assert _stored(memory, owner) == ((), (message,), ())
    await memory.finish(owner, (message, _output("answer")))
    await waiting
    memory.release(waiter)

    # out of the turn it waits as any other caller
    _completed_at_once(memory.begin(nested, None))
    memory.release(nested)
    _assert_idle(memory, owner)


@pytest.mark.asyncio
async def test_agent_reaching_itself_in_another_thread_is_not_refused() -> None:
    memory = AgentMemory.volatile()
    owner = _thread()
    await memory.begin(owner, None)
    _completed_at_once(memory.begin(_thread(enclosing=(owner.execution,)), None))


@pytest.mark.asyncio
async def test_queuing_does_not_wait_for_the_turn() -> None:
    memory = AgentMemory.volatile()
    owner = _thread()
    message, sent, nested = _message("a"), _message("sent"), _message("nested")
    context = await memory.begin(owner, message)
    requesting = _requesting("x")
    await memory.record(owner, requesting)

    _completed_at_once(memory.enqueue(_thread(owner), sent))
    _completed_at_once(memory.enqueue(_thread(owner, enclosing=(owner.execution,)), nested))
    assert _stored(memory, owner)[2] == (sent, nested)

    await memory.record(owner, _response("x"))
    received = await memory.receive(owner)
    assert received == (sent, nested)
    assert await memory.receive(owner) == ()
    assert context_merged(context, (requesting, _response("x"), *received)) == (
        message,
        requesting,
        ModelInput.of(_response("x")),
        sent,
        nested,
    )


class _Disposable:
    def __init__(self) -> None:
        self.enter_error: Exception | None = None
        self.exit_error: Exception | None = None
        self.blocking_enter: bool = False
        self.blocking_exit: bool = False
        self.reached: Event = Event()
        self.unblocked: Event = Event()

    async def __aenter__(self) -> Sequence[State]:
        if self.blocking_enter:
            self.reached.set()
            await self.unblocked.wait()

        if self.enter_error is not None:
            raise self.enter_error

        return ()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self.blocking_exit:
            self.reached.set()
            await self.unblocked.wait()

        if self.exit_error is not None:
            raise self.exit_error


# begin fails or is cancelled while its beginning runs
@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [True, False])
@pytest.mark.parametrize("following", [True, False])
async def test_failing_or_cancelled_begin_releases_the_turn(
    cancelled: bool,
    following: bool,
) -> None:
    inner = AgentMemory.volatile()
    turns = inner._turns
    assert turns is not None
    started, proceed = Event(), Event()

    async def beginning(
        thread: AgentThread,
        message: ModelInput | None,
    ) -> ModelContext:
        if message is None:
            return await turns.beginning(thread, message)

        started.set()
        await proceed.wait()
        raise RuntimeError("storage")

    memory = AgentMemory(
        recalling=inner._recalling,
        remembering=inner._remembering,
        turns=AgentMemoryTurns(
            acquiring=turns.acquiring,
            releasing=turns.releasing,
            beginning=beginning,
            receiving=turns.receiving,
            recording=turns.recording,
            finishing=turns.finishing,
            enqueuing=turns.enqueuing,
            discarding=turns.discarding,
        ),
    )
    thread = _thread()
    next_thread = _thread(thread)
    task = create_task(memory.begin(thread, _message("a")))
    await started.wait()
    waiting = await _waiting(memory.begin(next_thread, None)) if following else None
    if cancelled:
        task.cancel()
        with pytest.raises(CancelledError):
            await task

    else:
        proceed.set()
        with pytest.raises(RuntimeError, match="storage"):
            await task

    if waiting is not None:
        assert await waiting == ()
        memory.release(next_thread)

    assert _stored(inner, thread) == ((), (), ())
    _assert_idle(inner, thread)


# every operation with a failing resource
@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["enter", "exit"])
@pytest.mark.parametrize(
    "operation",
    ["begin", "receive", "record", "finish", "finish with queue", "enqueue", "discard"],
)
async def test_failing_disposable_leaves_no_owner(
    failing: str,
    operation: str,
) -> None:
    async with ctx.scope("test"):
        disposable = _Disposable()
        inner = AgentMemory.volatile()
        memory = inner.with_ctx(disposables=(disposable,))
        thread = _thread()
        message, sent = _message("a"), _message("sent")
        owning = operation not in ("begin", "enqueue", "discard")
        if owning:
            await memory.begin(thread, message)

        if operation == "finish with queue":
            await memory.enqueue(thread, sent)

        stored = _stored(inner, thread)
        if failing == "enter":
            disposable.enter_error = RuntimeError(failing)

        else:
            disposable.exit_error = RuntimeError(failing)

        operations: Mapping[str, Callable[[], Coroutine[Any, Any, Any]]] = {
            "begin": lambda: memory.begin(thread, message),
            "receive": lambda: memory.receive(thread),
            "record": lambda: memory.record(thread, _output("answer")),
            "finish": lambda: memory.finish(thread, (message, _output("answer"))),
            "finish with queue": lambda: memory.finish(thread, (message, _output("answer"))),
            "enqueue": lambda: memory.enqueue(thread, message),
            "discard": lambda: memory.discard(thread),
        }
        with pytest.raises(RuntimeError, match=failing):
            await operations[operation]()

        if failing == "enter":  # the operation did not run
            assert _stored(inner, thread) == stored

        if owning:  # the loop releases on every exit
            memory.release(thread)

        _assert_idle(inner, thread)


@pytest.mark.asyncio
@pytest.mark.parametrize("point", ["enter", "exit"])
@pytest.mark.parametrize("operation", ["begin", "discard"])
async def test_cancelled_in_a_disposable_leaves_no_owner(
    point: str,
    operation: str,
) -> None:
    async with ctx.scope("test"):
        disposable = _Disposable()
        inner = AgentMemory.volatile()
        memory = inner.with_ctx(disposables=(disposable,))
        thread = _thread()
        await memory.begin(thread, _message("a"))
        memory.release(thread)
        stored = _stored(inner, thread)

        disposable.blocking_enter = point == "enter"
        disposable.blocking_exit = point == "exit"
        next_thread = _thread(thread)
        task: Task[Any] = create_task(
            memory.begin(next_thread, None) if operation == "begin" else memory.discard(next_thread)
        )
        await disposable.reached.wait()
        task.cancel()
        await sleep(0)
        # entering and leaving a disposable complete before the cancellation is raised
        disposable.unblocked.set()
        with pytest.raises(CancelledError):
            await task

        if point == "enter":
            assert _stored(inner, thread) == stored

        _assert_idle(inner, thread)


# releasing without owning, twice included
@pytest.mark.asyncio
async def test_release_of_another_execution_does_nothing() -> None:
    memory = AgentMemory.volatile()
    owner = _thread()
    second = _thread(owner)
    memory.release(owner)
    await memory.begin(owner, None)
    memory.release(second)
    waiting = await _waiting(memory.begin(second, None))

    memory.release(owner)
    memory.release(owner)  # the turn belongs to the second one already
    await waiting
    memory.release(owner)
    await memory.receive(second)
    memory.release(second)
    memory.release(second)
    _assert_idle(memory, owner)


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False])
@pytest.mark.parametrize(
    "operation", ["beginning", "receiving", "recording", "finishing", "discarding"]
)
async def test_operations_require_owning_the_turn(
    owned: bool,
    operation: str,
) -> None:
    memory = AgentMemory.volatile()
    turns = memory._turns
    assert turns is not None
    owner = _thread()
    stray = _thread(owner)
    await memory.begin(owner, _message("a"))
    await memory.record(owner, _output("answer"))
    await memory.enqueue(owner, _message("b"))
    if not owned:
        memory.release(owner)

    stored = _stored(memory, owner)
    with pytest.raises(AgentTurnLost):
        match operation:
            case "beginning":
                await turns.beginning(stray, _message("c"))

            case "receiving":
                await turns.receiving(stray)

            case "recording":
                await turns.recording(stray, _output("stray"))

            case "finishing":
                await turns.finishing(stray, (_message("stray"),))

            case _:
                await turns.discarding(stray)

    assert _stored(memory, owner) == stored
    if owned:
        await memory.receive(owner)
        memory.release(owner)

    _assert_idle(memory, owner)


@pytest.mark.asyncio
async def test_queued_messages_precede_the_new_one() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    messages = [_message(str(index)) for index in range(3)]
    for message in messages:
        await memory.enqueue(_thread(thread), message)

    assert _stored(memory, thread) == ((), (), tuple(messages))
    new = _message("new")
    assert await memory.begin(thread, new) == (*messages, new)
    assert _stored(memory, thread) == ((), (*messages, new), ())


# those of the closed work are the older ones
@pytest.mark.asyncio
async def test_messages_of_closed_work_return_ahead_of_the_queue() -> None:
    memory = AgentMemory.volatile(queue_limit=1)
    thread = _thread()
    taken, queued, new = _message("taken"), _message("queued"), _message("new")
    await memory.enqueue(thread, taken)
    await memory.begin(thread, _message("a"))
    memory.release(thread)
    await memory.enqueue(thread, queued)
    context = await memory.begin(thread, new)
    assert context[-3:] == (taken, queued, new)
    assert _stored(memory, thread) == (context[:-3], (taken, queued, new), ())


@pytest.mark.asyncio
async def test_repeated_pending_message_is_stored_once() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    message = _message("m")
    for _ in range(2):  # both attempts fail in the model
        thread = _thread(thread)
        assert await memory.begin(thread, message) == (message,)
        assert _stored(memory, thread) == ((), (message,), ())
        memory.release(thread)
        assert _stored(memory, thread) == ((), (message,), ())


@pytest.mark.asyncio
async def test_repeated_queued_message_keeps_its_place() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    m, n = _message("m"), _message("n")
    await memory.enqueue(thread, m)
    await memory.enqueue(thread, n)
    assert await memory.begin(thread, m) == (m, n)
    assert _stored(memory, thread) == ((), (m, n), ())


# repeats are recognized ahead of the limit
@pytest.mark.asyncio
async def test_repeated_queuing_stores_nothing() -> None:
    memory = AgentMemory.volatile(queue_limit=1)
    thread = _thread()
    m, n = _message("m"), _message("n")
    await memory.enqueue(thread, m)
    await memory.enqueue(thread, m)
    assert _stored(memory, thread) == ((), (), (m,))

    context = await memory.begin(thread, None)
    await memory.enqueue(thread, m)  # pending in the journal
    assert _stored(memory, thread) == ((), (m,), ())

    await memory.finish(thread, (*context, _output("answer")))
    await memory.enqueue(thread, n)
    await memory.enqueue(thread, m)  # in the snapshot, with a full queue
    assert _stored(memory, thread) == ((m, _output("answer")), (), (n,))


@pytest.mark.asyncio
async def test_message_removed_from_history_is_new_again() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    message, summary = _message("m"), _message("summary")
    context = await memory.begin(thread, message)
    await memory.finish(thread, (*context, _output("answer")))
    await memory.remember(thread, (summary, _output("ok")))

    assert await memory.begin(thread, message) == (summary, _output("ok"), message)


@pytest.mark.asyncio
async def test_queue_is_limited() -> None:
    memory = AgentMemory.volatile(queue_limit=2)
    thread = _thread()
    a, b, c = _message("a"), _message("b"), _message("c")
    await memory.enqueue(thread, a)
    await memory.enqueue(thread, b)
    with pytest.raises(AgentMailboxFull):
        await memory.enqueue(thread, c)

    assert _stored(memory, thread) == ((), (), (a, b))
    assert await memory.begin(thread, None) == (a, b)
    await memory.enqueue(thread, c)  # the journal does not count
    assert _stored(memory, thread) == ((), (a, b), (c,))


@pytest.mark.asyncio
@pytest.mark.parametrize("unlimited", [True, False])
async def test_default_queue_limit(unlimited: bool) -> None:
    memory = AgentMemory.volatile(queue_limit=None) if unlimited else AgentMemory.volatile()
    thread = _thread()
    for index in range(128):
        await memory.enqueue(thread, _message(str(index)))

    if unlimited:
        await memory.enqueue(thread, _message("129th"))
        assert len(_stored(memory, thread)[2]) == 129

    else:
        with pytest.raises(AgentMailboxFull):
            await memory.enqueue(thread, _message("129th"))

        assert len(_stored(memory, thread)[2]) == 128


@pytest.mark.asyncio
async def test_repeating_a_pending_message_leaves_the_queue_alone() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    m, c = _message("m"), _message("c")
    await memory.begin(thread, m)
    memory.release(thread)
    await memory.enqueue(thread, c)

    assert await memory.begin(thread, m) == (m,)
    assert _stored(memory, thread) == ((), (m,), (c,))
    assert await memory.receive(thread) == (c,)  # ahead of the completion
    assert _stored(memory, thread) == ((), (m, c), ())


@pytest.mark.asyncio
async def test_finish_hands_over_queued_messages() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    a, b, c = _message("a"), _message("b"), _message("c")
    context = await memory.begin(thread, a)
    assert await memory.receive(thread) == ()
    await memory.record(thread, _output("answer a"))
    context = (*context, _output("answer a"))
    await memory.enqueue(thread, b)
    await memory.enqueue(thread, c)
    waiting = await _waiting(memory.begin(_thread(thread), None))

    assert await memory.finish(thread, context) == (b, c)
    assert _stored(memory, thread) == (context, (b, c), ())
    await sleep(0)
    assert not waiting.done()  # the turn goes on
    waiting.cancel()

    context = (*context, b, c, _output("answer both"))
    await memory.record(thread, _output("answer both"))
    assert await memory.finish(thread, context) == ()
    assert _stored(memory, thread) == (context, (), ())
    await gather(waiting, return_exceptions=True)
    _assert_idle(memory, thread)


@pytest.mark.asyncio
async def test_released_turn_keeps_its_work() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    message, sent = _message("a"), _message("sent")
    items = (_requesting("x"), _response("x"), _requesting("y"), _response("y"))
    await memory.begin(thread, message)
    for item in items:
        await memory.record(thread, item)

    await memory.enqueue(thread, sent)
    memory.release(thread)
    assert _stored(memory, thread) == ((), (message, *items), (sent,))

    assert await memory.begin(_thread(thread), None) == (
        message,
        _requesting("x"),
        ModelInput.of(_response("x")),
        _requesting("y"),
        ModelInput.of(_response("y")),
        sent,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("discarded", [True, False])
async def test_failing_turns_are_closed(discarded: bool) -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    stored = (_message("before"), _output("before"))
    await memory.remember(thread, stored)
    messages = [_message(str(index)) for index in range(11)]
    for message in messages:
        thread = _thread(thread)
        await memory.begin(thread, message)
        memory.release(thread)

    # each of them closed the one before
    snapshot, journal, _ = _stored(memory, thread)
    texts = [element.content.to_str() for element in snapshot[2:]]
    note = "[Stopped before this request was answered]"
    assert snapshot[:2] == stored
    assert texts == [text for index in range(10) for text in (str(index), note)]
    assert journal == (messages[-1],)
    if discarded:
        await memory.discard(thread)
        new = _message("new")
        assert await memory.begin(thread, new) == (*snapshot, new)

    else:
        assert await memory.begin(thread, None) == (*snapshot, messages[-1])


# a message of the history can be the one which is asked, there is nothing to drop then
@pytest.mark.asyncio
async def test_rejected_message_of_the_history_stays() -> None:
    memory, thread, asked, new = AgentMemory.volatile(), _thread(), _message("m"), _message("n")
    await memory.remember(thread, (asked,))
    assert await memory.begin(thread, asked) == (asked,)
    await memory.record(thread, AgentRequestRejected())
    assert _stored(memory, thread) == ((asked,), (AgentRequestRejected(),), ())
    memory.release(thread)
    assert await memory.begin(thread, new) == (asked, new)
    assert _stored(memory, thread) == ((asked,), (new,), ())


# a request stored by the application has no output in the unfinished work
@pytest.mark.asyncio
async def test_rejected_result_of_a_request_in_the_history_is_withheld() -> None:
    memory, thread, asked, new = AgentMemory.volatile(), _thread(), _message("m"), _message("n")
    await memory.remember(thread, (asked, _requesting("a")))
    await memory.begin(thread, None)
    await memory.record(thread, _response("a"), AgentRequestRejected())
    memory.release(thread)
    context = await memory.begin(thread, new)
    (withheld,) = context[2].input[:1]
    assert isinstance(withheld, ModelToolResponse)
    assert (withheld.identifier, withheld.tool, withheld.status) == ("a", "tool", "error")
    assert "refused its result" in withheld.content.to_str()
    assert "result of a" not in str(context)
    assert context[-1] == new


async def _after_a_rejection(
    history: ModelContext,
    given: ModelInput | None,
    *,
    accepted: bool = False,
) -> ModelContext:
    """What is stored in place of the history when the message follows a rejected one.

    Without a message the rejected one is discarded.
    """
    memory, thread = AgentMemory.volatile(), _thread()
    await memory.remember(thread, history)
    await memory.begin(thread, None)
    await memory.enqueue(thread, _message("rejected"))
    await memory.receive(thread)
    await memory.record(thread, *((AgentRequestAccepted(),) if accepted else ()))
    await memory.record(thread, AgentRequestRejected())
    memory.release(thread)
    if given is None:
        await memory.discard(thread)
        snapshot, *work = _stored(memory, thread)
        assert work == [(), ()]
        return snapshot

    context = await memory.begin(thread, given)
    snapshot, journal, _ = _stored(memory, thread)
    assert context == (*snapshot, *journal)
    assert journal == (() if given in history else (given,))
    return snapshot


_A = ModelToolRequest.of("a", tool="tool")
_B = ModelToolRequest.of("b", tool="tool")
_EXTRA = MultimodalContent.of("extra")


# whatever else is placed in the round stays, an interrupted call had no result to refuse, and
# closed work behind the answer does not make it another one
@pytest.mark.parametrize("given", [_message("new"), None], ids=["another message", "discarded"])
@pytest.mark.parametrize("behind", [(), (_message("closed"), CLOSED_OUTPUT) * 2])
@pytest.mark.asyncio
async def test_refused_direct_output_is_replaced_within_its_round(
    behind: ModelContext,
    given: ModelInput | None,
) -> None:
    earlier = (
        *(_message("early"), _requesting("a"), ModelInput.of(_response("a")), _direct_output("a")),
        *(_message("m"), _requesting("a", "b")),
    )
    waiting = _message("waiting")
    history = (
        *earlier,
        ModelInput.of(interruption_response(_A), _response("b"), _EXTRA, meta={"kept": 1}),
        _direct_output("b"),
        waiting,
        *behind,
    )
    expected = (
        *earlier,
        ModelInput.of(interruption_response(_A), refused(_B), _EXTRA, meta={"kept": 1}),
        REFUSED_ANSWER,
        waiting,
        *behind,
    )
    assert await _after_a_rejection(history, given) == expected
    assert await _after_a_rejection(expected, given) == expected
    assert await _after_a_rejection(history, given, accepted=True) == history


_ROUND = (_message("m"), _requesting("a"), ModelInput.of(_response("a")))
_REPEATED = _message("repeated")


@pytest.mark.parametrize("given", [_message("new"), None], ids=["another message", "discarded"])
@pytest.mark.parametrize(
    "history",
    [
        (),
        (*_ROUND, _output("answer")),
        (_message("n"), CLOSED_OUTPUT),
        (*_ROUND, _direct_output("a"), _message("n"), _requesting("b")),
        (*_ROUND, _direct_output("a"), _message("n"), _requesting("b"), CLOSED_OUTPUT),
    ],
)
@pytest.mark.asyncio
async def test_other_history_of_a_rejected_request_is_not_edited(
    history: ModelContext,
    given: ModelInput | None,
) -> None:
    assert await _after_a_rejection(history, given) == history


# it was a part of the rejected request, so that request is repeated
@pytest.mark.asyncio
async def test_repeated_message_of_the_history_does_not_edit_it() -> None:
    history = (*_ROUND, _direct_output("a"), _REPEATED)
    assert await _after_a_rejection(history, _REPEATED) == history


def _is_accepted(memory: AgentMemory, thread: AgentThread) -> bool:
    return _threads(memory).stored(thread).accepted


# it is not a part of the work or of a context, and outlives both
@pytest.mark.asyncio
async def test_acceptance_is_kept_until_the_next_answer() -> None:
    memory, thread, n = AgentMemory.volatile(), _thread(), _message("n")
    history = (*_ROUND, ModelInput.of(_response("a")), _direct_output("a"))
    await memory.remember(thread, history)
    await memory.begin(thread, n)
    assert not _is_accepted(memory, thread)
    await memory.record(thread, AgentRequestAccepted())
    once = _threads(memory).stored(thread)
    assert (_stored(memory, thread), _is_accepted(memory, thread)) == ((history, (n,), ()), True)
    await memory.record(thread, AgentRequestAccepted())
    assert _threads(memory).stored(thread) == once

    await memory.record(thread, _requesting("b"))  # no answer yet, it can still be discarded
    memory.release(thread)
    await memory.discard(thread)
    assert (_stored(memory, thread), _is_accepted(memory, thread)) == ((history, (), ()), True)

    context = await memory.begin(thread, None)
    assert context == history
    assert await memory.finish(thread, context) == ()  # a turn with nothing to do
    assert (_stored(memory, thread), _is_accepted(memory, thread)) == ((history, (), ()), True)

    await memory.begin(thread, n)
    await memory.record(thread, _direct_output("c"))
    assert not _is_accepted(memory, thread)
    await memory.record(thread, AgentRequestAccepted(), _output("answer"))
    assert not _is_accepted(memory, thread)
    await memory.record(thread, _output("answer"), AgentRequestAccepted())
    assert _is_accepted(memory, thread)


@pytest.mark.asyncio
async def test_acceptance_does_not_prevent_eviction() -> None:
    memory, thread, other = AgentMemory.volatile(threads_limit=1), _thread(), _thread()
    await memory.remember(thread, (_direct_output("a"),))
    await memory.begin(thread, _message("m"))
    await memory.record(thread, AgentRequestAccepted())
    memory.release(thread)
    await memory.remember(other, (_message("other"),))
    assert len(_threads(memory)._threads) == 2  # it has unfinished work

    await memory.discard(thread)
    await memory.remember(other, (_message("other"),))
    assert _is_accepted(memory, thread) is False
    assert await memory.recall(thread, ()) == ()


# neither the rejection nor the acceptance is an item of the work
@pytest.mark.asyncio
async def test_records_of_requests_are_not_logged_as_work(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    async with ctx.scope("test"):
        memory, thread = AgentMemory.volatile(), _thread()
        await memory.begin(thread, _message("m"))
        await memory.record(thread, AgentRequestAccepted(), AgentRequestRejected())
        memory.release(thread)
        await memory.discard(thread)
        await memory.begin(thread, None)
        memory.release(thread)
        await memory.discard(thread)

    (record,) = _assert_logged(caplog, thread, logging.INFO)
    assert "Discarded 1 items" in record.getMessage()


@pytest.mark.parametrize("answered", [False, True])
@pytest.mark.asyncio
async def test_background_start_without_its_message_changes_nothing(answered: bool) -> None:
    async with ctx.scope("test"):
        memory, thread, queued = AgentMemory.volatile(), _thread(), _message("queued")
        taken = _message("taken")
        await memory.enqueue(thread, taken)
        await memory.begin(thread, None)
        await memory.record(thread, _output("answer") if answered else AgentRequestRejected())
        memory.release(thread)
        await memory.enqueue(thread, queued)
        before = _stored(memory, thread)
        started = _thread(thread)
        with ctx.updating(
            BackgroundStart(execution=started.execution, message=UUID(str(taken.meta.identifier)))
        ):
            assert await memory.begin(started, None) == ()
            assert _stored(memory, thread) == before
            memory.release(started)
            # any other execution only continues
            assert await memory.begin(_thread(thread), None) == (
                *((taken, _output("answer")) if answered else (taken,)),
                queued,
            )


@pytest.mark.asyncio
async def test_discard_drops_a_rejected_message() -> None:
    memory, thread, queued = AgentMemory.volatile(), _thread(), _message("queued")
    await memory.begin(thread, _message("m"))
    await memory.record(thread, AgentRequestRejected())
    memory.release(thread)
    await memory.enqueue(thread, queued)
    await memory.discard(thread)
    assert _stored(memory, thread) == ((), (), (queued,))


@pytest.mark.asyncio
async def test_discard_keeps_the_queue() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    taken, sent = _message("taken"), _message("sent")
    await memory.enqueue(thread, taken)
    await memory.begin(thread, _message("a"))
    memory.release(thread)
    await memory.enqueue(thread, sent)

    await memory.discard(_thread(thread))
    assert _stored(memory, thread) == ((), (), (sent,))
    await memory.discard(_thread(thread))  # nothing left to drop
    assert _stored(memory, thread) == ((), (), (sent,))
    assert await memory.begin(thread, None) == (sent,)


# an unknown thread is not created
@pytest.mark.asyncio
async def test_operations_with_nothing_to_store_do_not_affect_other_threads() -> None:
    memory = AgentMemory.volatile(threads_limit=1)
    stored, unknown = _thread(), _thread()
    await memory.remember(stored, (_message("a"),))
    await memory.discard(unknown)
    assert await memory.begin(unknown, None) == ()
    await memory.record(unknown)
    assert await memory.receive(unknown) == ()
    assert await memory.finish(unknown, ()) == ()
    assert len(_threads(memory)._threads) == 1
    assert len(await memory.recall(stored, ())) == 1


@pytest.mark.asyncio
async def test_discard_keeps_an_answered_message() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    m, c = _message("m"), _message("c")
    await memory.begin(thread, m)
    await memory.record(thread, _output("answer"))
    memory.release(thread)
    await memory.enqueue(thread, c)

    await memory.discard(thread)
    assert _stored(memory, thread) == ((m, _output("answer")), (), (c,))


@pytest.mark.asyncio
async def test_discard_drops_a_round_without_its_direct_output() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    c = _message("c")
    await memory.begin(thread, _message("m"))
    await memory.record(thread, _requesting("x"), _response("x"))
    memory.release(thread)
    await memory.enqueue(thread, c)

    await memory.discard(thread)
    assert _stored(memory, thread) == ((), (), (c,))


@pytest.mark.asyncio
async def test_waiting_holds_no_resource() -> None:
    class Exclusive:
        entered: int = 0
        used: bool = False

        async def __aenter__(self) -> Sequence[State]:
            assert not self.used
            self.used = True
            self.entered += 1
            await sleep(0)
            return ()

        async def __aexit__(self, *_: object) -> None:
            self.used = False

    async with ctx.scope("test"):
        resource = Exclusive()
        inner = AgentMemory.volatile()
        memory = inner.with_ctx(disposables=(resource,))
        owner = _thread()
        await memory.begin(owner, None)
        waiting = [await _waiting(memory.discard(_thread(owner))) for _ in range(3)]
        assert resource.entered == 1

        await memory.record(owner, _requesting("x"))
        assert _stored(inner, owner)[1] == (_requesting("x"),)
        memory.release(owner)
        await gather(*waiting)
        _assert_idle(inner, owner)


@pytest.mark.asyncio
async def test_threads_with_queued_messages_are_not_evicted() -> None:
    memory = AgentMemory.volatile(threads_limit=1)
    first, second = _thread(), _thread()
    message, sent = _message("a"), _message("sent")
    await memory.enqueue(first, sent)
    await memory.prepare(second, "")
    context = await memory.begin(second, message)
    await memory.finish(second, (*context, _output("answer")))
    assert len(_threads(memory)._threads) == 2

    await memory.prepare(first, "")
    context = await memory.begin(first, None)
    assert context == (sent,)
    await memory.finish(first, (*context, _output("answer")))
    assert len(_threads(memory)._threads) == 1
    assert await memory.recall(second, ()) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("kept_by", ["owner", "journal", "queue"])
async def test_least_recently_used_idle_threads_are_evicted(kept_by: str) -> None:
    memory = AgentMemory.volatile(threads_limit=2)
    kept, idle, recent = _thread(), _thread(), _thread()
    for thread in (kept, idle):
        await memory.remember(thread, (_message("stored"),))

    match kept_by:
        case "owner":
            await memory.begin(kept, None)

        case "journal":
            await memory.begin(kept, _message("pending"))
            memory.release(kept)

        case _:
            await memory.enqueue(kept, _message("pending"))
            await memory.remember(idle, (_message("stored"),))  # make the kept one the oldest

    await memory.recall(kept, ())  # does not refresh
    await memory.remember(recent, (_message("stored"),))
    assert list(_threads(memory)._threads) == [
        (thread.agent_uri, thread.identifier) for thread in (kept, recent)
    ]


# releasing evicts when it ended a turn, neither it nor discarding refresh recency
@pytest.mark.asyncio
async def test_eviction_by_ending_a_turn() -> None:
    memory = AgentMemory.volatile(threads_limit=1)
    first, second, third = _thread(), _thread(), _thread()
    await memory.remember(first, (_message("a"),))
    await memory.begin(first, None)
    await memory.begin(second, None)
    await memory.remember(second, (_message("b"),))
    assert len(_threads(memory)._threads) == 2

    memory.release(first)  # never the thread it is on
    assert len(_threads(memory)._threads) == 2
    memory.release(third)  # did not own a turn
    assert len(_threads(memory)._threads) == 2
    memory.release(second)
    assert list(_threads(memory)._threads) == [(second.agent_uri, second.identifier)]

    await memory.enqueue(third, _message("c"))
    await memory.discard(second)
    assert list(_threads(memory)._threads) == [(third.agent_uri, third.identifier)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "refreshing"),
    [
        ("prepare", True),
        ("remember", True),
        ("enqueue", True),
        ("finish", True),
        ("release", False),
        ("discard", False),
        ("recall", False),
    ],
)
async def test_recency_of_threads(operation: str, refreshing: bool) -> None:
    memory = AgentMemory.volatile(threads_limit=2)
    used, other = _thread(), _thread()
    message = _message("stored")
    for thread in (used, other):
        await memory.remember(thread, (message,))

    match operation:
        case "prepare":
            await memory.prepare(used, "")

        case "remember":
            await memory.remember(used, (message,))

        case "enqueue":
            await memory.enqueue(used, message)  # a repeated one

        case "finish":
            await memory.finish(used, await memory.begin(used, None))

        case "release":
            await memory.begin(used, None)
            memory.release(used)

        case "discard":
            await memory.discard(used)

        case _:
            await memory.recall(used, ())

    order = (other, used) if refreshing else (used, other)
    assert list(_threads(memory)._threads) == [
        (thread.agent_uri, thread.identifier) for thread in order
    ]


@pytest.mark.asyncio
async def test_answered_message_is_refused_after_failed_hand_over() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    a, c = _message("a"), _message("c")
    await memory.begin(thread, a)
    await memory.enqueue(thread, c)
    await memory.record(thread, _output("answer"))
    assert await memory.finish(thread, (a, _output("answer"))) == (c,)
    memory.release(thread)  # completion of c failed

    with pytest.raises(AgentMessageHandled):
        await memory.begin(_thread(thread), a)

    _assert_idle(memory, thread)
    assert await memory.begin(thread, None) == (a, _output("answer"), c)


@pytest.mark.asyncio
async def test_message_answered_by_another_turn_is_refused() -> None:
    memory = AgentMemory.volatile()
    first = _thread()
    second = _thread(first)
    a = _message("a")
    await memory.begin(first, a)
    waiting = await _waiting(memory.begin(second, None))
    memory.release(first)
    context = await waiting
    assert context == (a,)
    history = (*context, _output("answer"))
    await memory.finish(second, history)

    with pytest.raises(AgentMessageHandled):
        await memory.begin(_thread(first), a)

    await memory.enqueue(first, a)
    assert _stored(memory, first) == (history, (), ())
    _assert_idle(memory, first)


@pytest.mark.asyncio
async def test_answered_pending_message_joins_the_history() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    m, c = _message("m"), _message("c")
    history = (m, _output("answer"))
    await memory.begin(thread, m)
    await memory.record(thread, _output("answer"))
    memory.release(thread)
    await memory.enqueue(thread, c)

    with pytest.raises(AgentMessageHandled):
        await memory.begin(_thread(thread), m)

    assert _stored(memory, thread) == (history, (), (c,))
    _assert_idle(memory, thread)

    assert await memory.begin(thread, None) == (*history, c)
    memory.release(thread)
    await memory.discard(thread)
    assert _stored(memory, thread) == (history, (), ())


@pytest.mark.asyncio
async def test_repeating_a_message_with_direct_output_due() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    m, c = _message("m"), _message("c")
    await memory.begin(thread, m)
    await memory.record(thread, _requesting("x"), _response("x"))
    memory.release(thread)
    await memory.enqueue(thread, c)

    context = await memory.begin(thread, m)
    assert context == (m, _requesting("x"), ModelInput.of(_response("x")))
    await memory.record(thread, _direct_output("x"))
    memory.release(thread)
    assert _stored(memory, thread)[2] == (c,)

    await memory.discard(thread)
    assert _stored(memory, thread) == ((*context, _direct_output("x")), (), (c,))


@pytest.mark.asyncio
async def test_unanswered_message_of_the_history_is_not_stored_again() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    m, sent = _message("m"), _message("sent")
    await memory.remember(thread, (_output("before"), m))
    await memory.enqueue(thread, sent)
    assert await memory.begin(thread, m) == (_output("before"), m, sent)


# an output requesting tools does not answer
@pytest.mark.asyncio
async def test_message_of_an_unfinished_round_is_not_answered() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    m = _message("m")
    await memory.remember(thread, (m, _requesting("x")))
    assert await memory.begin(thread, m) == (m, _requesting("x"))


@pytest.mark.asyncio
async def test_recall_ignores_the_open_turn() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    stored, given = _message("stored"), _message("given")
    await memory.remember(thread, (stored,))
    await memory.begin(thread, _message("pending"))
    await memory.enqueue(thread, _message("queued"))
    assert _completed_at_once(memory.recall(_thread(thread), (given,))) == (stored, given)


@pytest.mark.asyncio
async def test_remember_replaces_the_snapshot_only() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    pending, queued, stored = _message("pending"), _message("queued"), _message("stored")
    await memory.begin(thread, pending)
    await memory.enqueue(thread, queued)
    _completed_at_once(memory.remember(_thread(thread), (stored,)))
    await memory.receive(thread)  # still owned
    memory.release(thread)
    assert await memory.begin(_thread(thread), None) == (stored, pending, queued)


@pytest.mark.asyncio
async def test_new_message_follows_the_answered_work() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    m, c, n = _message("m"), _message("c"), _message("n")
    history = (m, _output("answer"))
    await memory.begin(thread, m)
    await memory.record(thread, _output("answer"))
    memory.release(thread)
    await memory.enqueue(thread, c)

    assert await memory.begin(thread, n) == (*history, c, n)
    assert _stored(memory, thread) == (history, (c, n), ())
    memory.release(thread)
    await memory.discard(thread)
    assert _stored(memory, thread) == (history, (), ())


@pytest.mark.asyncio
async def test_discard_after_a_refused_message_keeps_the_queue() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    m, c = _message("m"), _message("c")
    history = (m, _output("answer"))
    await memory.remember(thread, history)
    await memory.enqueue(thread, c)
    with pytest.raises(AgentMessageHandled):
        await memory.begin(thread, m)

    await memory.discard(thread)
    assert _stored(memory, thread) == (history, (), (c,))
    assert await memory.begin(thread, None) == (*history, c)


@pytest.mark.asyncio
@pytest.mark.parametrize("discarded", [True, False])
async def test_message_behind_a_direct_output_stays_pending(discarded: bool) -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    m, n = _message("m"), _message("n")
    await memory.begin(thread, m)
    await memory.record(thread, _requesting("a"))
    await memory.enqueue(thread, n)
    await memory.receive(thread)
    await memory.record(thread, _response("a"), _response("unknown"), _direct_output("a"))
    memory.release(thread)

    history = (m, _requesting("a"), ModelInput.of(_response("a")), _direct_output("a"))
    if discarded:
        await memory.discard(thread)
        assert _stored(memory, thread) == (history, (), ())

    else:
        assert await memory.begin(thread, None) == (*history, n)
        assert _stored(memory, thread) == (history, (n,), ())
        memory.release(thread)
        with pytest.raises(AgentMessageHandled):  # unlike n, m is answered
            await memory.begin(thread, m)


@pytest.mark.asyncio
async def test_nothing_moves_without_an_answer_in_the_journal() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    history = (_message("m"), _output("answer"))
    journal = (_message("n"), _requesting("a"), _response("a"), _response("unknown"))
    await memory.remember(thread, history)
    await memory.begin(thread, journal[0])
    await memory.record(thread, *journal[1:])
    memory.release(thread)
    await memory.begin(thread, None)
    assert _stored(memory, thread) == (history, journal, ())


# a message of the snapshot ends up behind the output, it must not be dropped
@pytest.mark.asyncio
async def test_message_of_the_history_behind_a_direct_output_is_not_lost() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    m, n = _message("m"), _message("n")
    await memory.remember(thread, (_requesting("a"), m))
    await memory.begin(thread, n)
    await memory.record(thread, _response("a"), _direct_output("a"))
    memory.release(thread)

    answered = (_requesting("a"), ModelInput.of(_response("a")), _direct_output("a"))
    assert await memory.begin(thread, None) == (*answered, m, n)
    memory.release(thread)
    await memory.discard(thread)
    assert _stored(memory, thread) == ((*answered, m), (), ())


@pytest.mark.parametrize("discarded", [False, True])
@pytest.mark.asyncio
async def test_message_of_the_history_joins_the_answered_part(discarded: bool) -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    s, n = _message("s"), _message("n")
    await memory.remember(thread, (_requesting("a"), s))
    await memory.begin(thread, None)
    await memory.record(thread, _response("a"), _direct_output("a"))
    await memory.enqueue(thread, n)
    assert await memory.receive(thread) == (n,)
    memory.release(thread)

    snapshot = (_requesting("a"), ModelInput.of(_response("a")), _direct_output("a"), s)
    if discarded:
        await memory.discard(thread)
        assert _stored(memory, thread) == (snapshot, (), ())

    else:
        assert await memory.begin(thread, None) == (*snapshot, n)
        assert _stored(memory, thread) == (snapshot, (n,), ())


# exact for every short sequence of items
@pytest.mark.parametrize(
    "snapshot",
    [
        (),
        (_message("s"),),
        (_message("s"), _output("s")),
        (_message("s"), _requesting("a", "b")),
        (_requesting("a", "b"), _message("s"), _message("t")),
        (_requesting("a", "b"), ModelInput.of(_response("a")), _message("s")),
        (_requesting("a"), ModelInput.of(_response("a")), _direct_output("a"), _message("s")),
    ],
)
def test_answered_split_is_exact(snapshot: ModelContext) -> None:
    kinds: Sequence[Callable[[int], JournalItem]] = (
        lambda index: _message(f"m{index}"),
        lambda index: ModelInput.of(meta=Meta.empty.with_identifier(uuid4())),  # falsy
        lambda index: ModelInput.of(_response("b"), MultimodalContent.of(f"mixed{index}")),
        lambda _: _requesting("a", "b"),
        lambda _: _response("a"),
        lambda _: _response("b"),
        lambda _: _direct_output("a"),
        lambda index: _output(f"o{index}"),
        lambda _: ModelOutput.of(),  # falsy
        lambda _: AgentRequestRejected(),
    )
    for length in range(5):
        for selected in product(kinds, repeat=length):
            journal = tuple(kind(index) for index, kind in enumerate(selected))
            merged = context_merged(snapshot, _items(journal))
            moved, remaining = answered_split(snapshot, journal)
            # nothing the merge kept is lost, reordered or duplicated
            assert context_merged(moved, _items(remaining)) == merged

            final = [
                index
                for index, element in enumerate(merged)
                if isinstance(element, ModelOutput) and not element.tool_requests
            ]
            if not any(isinstance(i, ModelOutput) and not i.tool_requests for i in journal):
                assert (moved, remaining) == (snapshot, journal)
                continue

            # the answered part, followed at most by messages which already were in the snapshot
            behind = moved[final[-1] + 1 :]
            assert moved == merged[: final[-1] + 1 + len(behind)]
            assert all(any(element is stored for stored in snapshot) for element in behind)
            assert not any(
                isinstance(item, ModelOutput) and not item.tool_requests for item in remaining
            )
            # remaining messages are those of the journal the merge has behind the output
            assert [item for item in remaining if _is_plain_message(item)] == [
                element
                for element in merged[final[-1] + 1 :]
                if _is_plain_message(element) and any(element is item for item in journal)
            ]


def _items(journal: Sequence[JournalItem]) -> Sequence[ContextItem]:
    return [item for item in journal if not isinstance(item, AgentRequestRejected)]


def _is_plain_message(item: JournalItem) -> bool:
    return isinstance(item, ModelInput) and not item.contains_tools


@pytest.mark.asyncio
async def test_identifiers_which_are_not_uuids() -> None:
    initial = (
        ModelInput.of(MultimodalContent.of("text"), meta={"identifier": "order-17"}),
        ModelInput.of(MultimodalContent.of("number"), meta={"identifier": 17}),
        ModelInput.of(MultimodalContent.of("none")),
    )
    memory = AgentMemory.volatile(initial=initial)
    thread = _thread()
    message, sent = _message("m"), _message("sent")
    await memory.enqueue(thread, sent)
    assert await memory.begin(thread, message) == (*initial, sent, message)
    await memory.finish(thread, (*initial, sent, message, _output("answer")))
    assert await memory.begin(thread, None) == (*initial, sent, message, _output("answer"))
    memory.release(thread)
    await memory.discard(thread)
    with pytest.raises(AgentMessageHandled):
        await memory.begin(thread, message)

    assert _stored(memory, thread)[0][:3] == initial


# given messages without a UUID can't be recognized
@pytest.mark.asyncio
@pytest.mark.parametrize("meta", [{}, {"identifier": "order-17"}, {"identifier": 17}])
async def test_message_without_uuid_is_always_stored(meta: dict[str, Any]) -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    message = ModelInput.of(MultimodalContent.of("m"), meta=meta)
    await memory.enqueue(thread, message)
    await memory.enqueue(thread, message)
    assert await memory.begin(thread, message) == (message, message, message)
    memory.release(thread)
    closed, note, *waiting = await memory.begin(thread, message)
    assert isinstance(closed, ModelInput)
    assert "identifier" not in closed.meta  # it is new, also when it is the same object
    assert note.meta == {"closed": True}
    assert waiting == [message] * 3


# only messages match
@pytest.mark.asyncio
async def test_output_with_the_identifier_is_not_the_message() -> None:
    memory = AgentMemory.volatile()
    thread = _thread()
    message = _message("m")
    output = ModelOutput.of(MultimodalContent.of("o"), meta=message.meta)
    await memory.remember(thread, (output, _output("answer")))
    assert await memory.begin(thread, message) == (output, _output("answer"), message)


@pytest.mark.asyncio
async def test_waiting_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    async with ctx.scope("test"):
        memory = AgentMemory.volatile(turn_timeout=0.001)
        thread = _thread()
        await memory.begin(thread, None)
        _assert_logged(caplog, thread)
        with pytest.raises(AgentThreadBusy):
            await memory.begin(_thread(thread), _message("secret"))

        memory.release(thread)

    _assert_logged(caplog, thread, logging.DEBUG, logging.WARNING)


@pytest.mark.asyncio
async def test_discarding_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    async with ctx.scope("test"):
        memory = AgentMemory.volatile()
        thread = _thread()
        await memory.discard(thread)
        await memory.begin(thread, _message("secret"))
        await memory.record(thread, _output("secret"), _requesting("x"), _response("x"))
        memory.release(thread)
        _assert_logged(caplog, thread)
        await memory.discard(thread)

    (record,) = _assert_logged(caplog, thread, logging.INFO)
    assert " 2 items" in record.getMessage()  # the answered part is kept


def _assert_logged(
    caplog: pytest.LogCaptureFixture,
    thread: AgentThread,
    *levels: int,
) -> Sequence[logging.LogRecord]:
    records = [record for record in caplog.records if str(thread.identifier) in record.getMessage()]
    assert [record.levelno for record in records] == list(levels)
    assert all(thread.agent_uri in record.getMessage() for record in records)
    assert all("secret" not in record.getMessage() for record in caplog.records)
    return records


# an entry exists only as long as the turn is owned
@pytest.mark.asyncio
async def test_gate_keeps_entries_of_owned_turns_only() -> None:
    gate = AgentTurnsGate(timeout=None)
    thread = _thread()
    second = _thread(thread)
    key = (thread.agent_uri, thread.identifier)
    assert not gate.is_active(key)
    assert not gate.release(thread)
    await gate.acquire(thread)
    assert gate.is_active(key)
    waiting = await _waiting(gate.acquire(second))
    assert gate.release(thread)
    assert gate.is_active(key)
    await waiting
    assert not gate.release(thread)
    assert gate.release(second)
    assert not gate.is_active(key)
