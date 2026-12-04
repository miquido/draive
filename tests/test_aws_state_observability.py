import asyncio
import json
from uuid import UUID, uuid4

import pytest
from haiway import ObservabilityLevel, ObservabilityLink, ctx

from draive.aws import observability as aws_observability
from draive.aws.observability import ScopeStore
from draive.aws.state import AWSCloudwatch


class _FakeIdentifier:
    def __init__(
        self,
        name: str,
        scope_id: UUID,
        parent_id: UUID,
        *,
        is_root: bool = False,
    ) -> None:
        self.name = name
        self.scope_id = scope_id
        self.parent_id = parent_id
        self.is_root = is_root
        self.unique_name = f"{name}:{scope_id}"


def test_cloudwatch_observability_trace_id_uses_generated_uuid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_id = uuid4()

    class _FakeSession:
        def __init__(self, **kwargs: object) -> None:
            _ = kwargs

        def client(self, service_name: str) -> object:
            _ = service_name
            return object()

    monkeypatch.setattr(aws_observability, "uuid4", lambda: trace_id)
    monkeypatch.setattr(aws_observability, "Session", _FakeSession)
    monkeypatch.setattr(aws_observability, "_put", lambda function, kwargs: None)

    observability = aws_observability.CloudwatchObservability(
        log_level=ObservabilityLevel.INFO,
        log_group="group",
        log_stream="stream",
        event_bus="default",
        event_source="draive",
        metrics_namespace="metrics",
    )

    root_id = uuid4()
    root_scope = _FakeIdentifier(
        "root",
        scope_id=root_id,
        parent_id=root_id,
        is_root=True,
    )
    observability.scope_entering(root_scope, links=())

    assert observability.trace_identifying(root_scope) == trace_id


@pytest.mark.asyncio
async def test_scope_emits_span_start_end_events(monkeypatch: pytest.MonkeyPatch) -> None:
    tasks: list[asyncio.Task[None]] = []
    events: list[dict[str, object]] = []

    def put(function, kwargs) -> None:
        tasks.append(asyncio.create_task(function(**kwargs)))

    async def event_putting(
        *,
        event_bus: str,
        event_source: str,
        detail_type: str,
        detail: str,
    ) -> None:
        events.append(
            {
                "event_bus": event_bus,
                "event_source": event_source,
                "detail_type": detail_type,
                "detail": json.loads(detail),
            }
        )

    async def log_putting(*, log_group: str, log_stream: str, message: str) -> None:
        _ = (log_group, log_stream, message)

    async def metric_putting(
        *,
        namespace: str,
        metric: str,
        value: float | int,
        unit: str | None,
        attributes: dict[str, object],
    ) -> None:
        _ = (namespace, metric, value, unit, attributes)

    monkeypatch.setattr(aws_observability, "_put", put)
    trace_id = uuid4()
    identifier = _FakeIdentifier("work", scope_id=uuid4(), parent_id=trace_id)
    scope = ScopeStore(
        identifier,
        trace_id=trace_id,
        log_group="group",
        log_stream="stream",
        event_bus="default",
        event_source="draive",
        metrics_namespace="metrics",
        log_putting=log_putting,
        metric_putting=metric_putting,
        event_putting=event_putting,
    )

    async with ctx.scope(
        "test",
        AWSCloudwatch(
            log_putting=log_putting,
            metric_putting=metric_putting,
            event_putting=event_putting,
        ),
    ):
        scope.record_scope_start()
        scope.record_scope_end(None)
        await asyncio.gather(*tasks)

    assert len(events) == 2
    detail_types = {event["detail_type"] for event in events}
    assert detail_types == {"event"}

    for event in events:
        detail = event["detail"]
        assert detail["trace_id"] == str(trace_id)
        assert detail["span_id"] == identifier.scope_id.hex[-16:]
        assert "time_unix_nano" in detail


@pytest.mark.asyncio
async def test_record_attributes_emit_event_and_metrics_are_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks: list[asyncio.Task[None]] = []
    recorded_metrics: list[dict[str, object]] = []
    recorded_events: list[dict[str, object]] = []

    def put(function, kwargs) -> None:
        tasks.append(asyncio.create_task(function(**kwargs)))

    async def event_putting(
        *,
        event_bus: str,
        event_source: str,
        detail_type: str,
        detail: str,
    ) -> None:
        recorded_events.append(
            {
                "event_bus": event_bus,
                "event_source": event_source,
                "detail_type": detail_type,
                "detail": json.loads(detail),
            }
        )

    async def log_putting(*, log_group: str, log_stream: str, message: str) -> None:
        _ = (log_group, log_stream, message)

    async def metric_putting(
        *,
        namespace: str,
        metric: str,
        value: float | int,
        unit: str | None,
        attributes: dict[str, object],
    ) -> None:
        recorded_metrics.append(
            {
                "namespace": namespace,
                "metric": metric,
                "value": value,
                "unit": unit,
                "attributes": attributes,
            }
        )

    monkeypatch.setattr(aws_observability, "_put", put)
    trace_id = uuid4()
    identifier = _FakeIdentifier("work", scope_id=uuid4(), parent_id=trace_id)
    scope = ScopeStore(
        identifier,
        trace_id=trace_id,
        log_group="group",
        log_stream="stream",
        metrics_namespace="metrics",
        event_bus="default",
        event_source="draive",
        log_putting=log_putting,
        metric_putting=metric_putting,
        event_putting=event_putting,
    )

    async with ctx.scope(
        "test",
        AWSCloudwatch(
            log_putting=log_putting,
            metric_putting=metric_putting,
            event_putting=event_putting,
        ),
    ):
        scope.record_attributes({"user": "alice"}, level=ObservabilityLevel.INFO)
        scope.record_metric(
            "latency",
            value=1,
            unit=None,
            kind="gauge",
            attributes={"service": "draive"},
        )
        await asyncio.gather(*tasks)

    assert recorded_metrics
    assert recorded_metrics[0]["attributes"] == {
        "service": "draive",
        "otel.metric.kind": "gauge",
    }

    assert recorded_events
    attribute_events = [
        event for event in recorded_events if event["detail"]["name"] == "attributes"
    ]
    assert attribute_events
    attributes = attribute_events[0]["detail"]["attributes"]
    assert attributes["scope.name"] == "work"
    assert attributes["scope.id"] == str(identifier.scope_id)
    assert attributes["user"] == "alice"


@pytest.mark.asyncio
async def test_scope_exception_emitted_once_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks: list[asyncio.Task[None]] = []
    recorded_events: list[dict[str, object]] = []

    def put(function, kwargs) -> None:
        tasks.append(asyncio.create_task(function(**kwargs)))

    async def event_putting(
        *,
        event_bus: str,
        event_source: str,
        detail_type: str,
        detail: str,
    ) -> None:
        recorded_events.append(
            {
                "event_bus": event_bus,
                "event_source": event_source,
                "detail_type": detail_type,
                "detail": json.loads(detail),
            }
        )

    async def log_putting(*, log_group: str, log_stream: str, message: str) -> None:
        _ = (log_group, log_stream, message)

    async def metric_putting(
        *,
        namespace: str,
        metric: str,
        value: float | int,
        unit: str | None,
        attributes: dict[str, object],
    ) -> None:
        _ = (namespace, metric, value, unit, attributes)

    monkeypatch.setattr(aws_observability, "_put", put)
    trace_id = uuid4()
    identifier = _FakeIdentifier("work", scope_id=uuid4(), parent_id=trace_id)
    scope = ScopeStore(
        identifier,
        trace_id=trace_id,
        log_group="group",
        log_stream="stream",
        event_bus="default",
        event_source="draive",
        metrics_namespace="metrics",
        log_putting=log_putting,
        metric_putting=metric_putting,
        event_putting=event_putting,
    )

    async with ctx.scope(
        "test",
        AWSCloudwatch(
            log_putting=log_putting,
            metric_putting=metric_putting,
            event_putting=event_putting,
        ),
    ):
        error = RuntimeError("boom")
        scope.record_log("failed", level=ObservabilityLevel.ERROR, exception=error)
        scope.record_scope_end(error)
        await asyncio.gather(*tasks)

    exception_events = [event for event in recorded_events if event["detail_type"] == "exception"]
    assert len(exception_events) == 1


@pytest.mark.asyncio
async def test_cloudwatch_observability_supports_concurrent_root_scopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeSession:
        def __init__(self, **kwargs: object) -> None:
            _ = kwargs

        def client(self, service_name: str) -> object:
            _ = service_name
            return object()

    monkeypatch.setattr(aws_observability, "Session", _FakeSession)
    monkeypatch.setattr(aws_observability, "_put", lambda function, kwargs: None)

    observability = aws_observability.CloudwatchObservability(
        log_level=ObservabilityLevel.INFO,
        log_group="group",
        log_stream="stream",
        event_bus="default",
        event_source="draive",
        metrics_namespace="metrics",
    )

    def root(name: str) -> _FakeIdentifier:
        identifier = uuid4()
        scope = _FakeIdentifier(name, scope_id=identifier, parent_id=identifier, is_root=True)
        scope.path = (identifier,)  # type: ignore[attr-defined]
        return scope

    first = root("first")
    second = root("second")
    observability.scope_entering(first, links=())
    observability.scope_entering(second, links=())  # used to fail while the first root was running

    assert observability.trace_identifying(first) != observability.trace_identifying(second)

    observability.scope_exiting(first, exception=None)
    # the second root keeps working after the first one completed
    assert observability.trace_identifying(second)
    observability.scope_exiting(second, exception=None)


@pytest.mark.asyncio
async def test_cloudwatch_observability_starts_new_trace_for_linked_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeSession:
        def __init__(self, **kwargs: object) -> None:
            _ = kwargs

        def client(self, service_name: str) -> object:
            _ = service_name
            return object()

    events: list[tuple[str, dict[str, object]]] = []

    def put(function, kwargs) -> None:
        _ = function
        if kwargs.get("detail_type") == "event":
            events.append(("event", json.loads(kwargs["detail"])))

    monkeypatch.setattr(aws_observability, "Session", _FakeSession)
    monkeypatch.setattr(aws_observability, "_put", put)

    observability = aws_observability.CloudwatchObservability(
        log_level=ObservabilityLevel.INFO,
        log_group="group",
        log_stream="stream",
        event_bus="default",
        event_source="draive",
        metrics_namespace="metrics",
    )

    root_id = uuid4()
    root = _FakeIdentifier("root", scope_id=root_id, parent_id=root_id, is_root=True)
    root.path = (root_id,)  # type: ignore[attr-defined]
    nested_id = uuid4()
    nested = _FakeIdentifier("job", scope_id=nested_id, parent_id=root_id)
    nested.path = (root_id, nested_id)  # type: ignore[attr-defined]
    link = ObservabilityLink(trace_id=uuid4(), scope_id=uuid4(), trace_context={})

    root_trace = observability.scope_entering(root, links=())
    nested_trace = observability.scope_entering(nested, links=(link,))

    assert root_trace == observability.trace_identifying(root).hex
    assert nested_trace == observability.trace_identifying(nested).hex
    assert nested_trace != root_trace

    start = next(
        detail
        for _, detail in events
        if detail["name"] == "span.start" and detail["attributes"]["span.name"] == "job"
    )
    assert start["attributes"]["span.links.trace_id"] == [str(link.trace_id)]
    assert start["attributes"]["span.links.span_id"] == [link.scope_id.hex[-16:]]

    # the linked scope belongs to the tree of its parent, completing it releases both
    observability.scope_exiting(nested, exception=None)
    observability.scope_exiting(root, exception=None)
    with pytest.raises(AssertionError):
        observability.trace_identifying(nested)
