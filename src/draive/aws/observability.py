import asyncio
import json
import traceback
from collections.abc import Mapping, MutableMapping, MutableSequence, Sequence
from datetime import UTC, datetime
from time import monotonic, time_ns
from typing import Any, Self, cast
from uuid import UUID, uuid4

from boto3 import Session
from botocore.exceptions import ClientError
from haiway import (
    ContextIdentifier,
    Missing,
    Observability,
    ObservabilityAttribute,
    ObservabilityLevel,
    ObservabilityLink,
)
from haiway.context import ObservabilityMetricKind

from draive.aws.cloudwatch import (
    format_metric_dimensions,
    format_metric_unit,
    translate_cloudwatch_error,
)
from draive.aws.types import (
    AWSCloudwatchEventPutting,
    AWSCloudwatchLogPutting,
    AWSCloudwatchMetricPutting,
)
from draive.utils._tasks import detached

__all__ = ("CloudwatchObservability",)


def CloudwatchObservability(  # noqa: C901, PLR0915
    *,
    region_name: str | None = None,
    access_key_id: str | None = None,
    secret_access_key: str | None = None,
    profile_name: str | None = None,
    log_level: ObservabilityLevel,
    log_group: str,
    log_stream: str,
    event_bus: str,
    event_source: str,
    metrics_namespace: str,
) -> Observability:
    # scopes of all concurrently running root scopes, each root has its own trace,
    # a root is derived from the scope path - there is no separate registry of them
    scopes: MutableMapping[UUID, ScopeStore] = {}

    session_kwargs: MutableMapping[str, object] = {}
    if access_key_id:
        session_kwargs["aws_access_key_id"] = access_key_id

    if secret_access_key:
        session_kwargs["aws_secret_access_key"] = secret_access_key

    if region_name:
        session_kwargs["region_name"] = region_name

    if profile_name:
        session_kwargs["profile_name"] = profile_name

    session: Session = Session(**session_kwargs)
    cloudwatch_client: Any = session.client(  # pyright: ignore[reportUnknownMemberType,  reportUnknownVariableType]
        "cloudwatch",
    )
    cloudwatch_logs_client: Any = session.client(  # pyright: ignore[reportUnknownMemberType,  reportUnknownVariableType]
        "logs",
    )
    eventbridge_client: Any = session.client(  # pyright: ignore[reportUnknownMemberType,  reportUnknownVariableType]
        "events",
    )

    async def log_putting(
        *,
        log_group: str,
        log_stream: str,
        message: str,
    ) -> None:
        try:
            await asyncio.to_thread(
                cloudwatch_logs_client.put_log_events,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                logGroupName=log_group,
                logStreamName=log_stream,
                logEvents=[
                    {
                        "timestamp": time_ns() // 1_000_000,
                        "message": message,
                    }
                ],
            )

        except ClientError as exc:
            raise translate_cloudwatch_error(
                error=exc,
                service="logs",
                operation="put_log",
                resource=f"{log_group}/{log_stream}",
            ) from exc

    async def metric_putting(
        *,
        namespace: str,
        metric: str,
        value: float | int,
        unit: str | None,
        attributes: Mapping[str, ObservabilityAttribute],
    ) -> None:
        try:
            dimensions = format_metric_dimensions(attributes)
            metric_data: dict[str, object] = {
                "MetricName": metric,
                "Value": value,
            }

            if dimensions:
                metric_data["Dimensions"] = dimensions

            if metric_unit := format_metric_unit(unit):
                metric_data["Unit"] = metric_unit

            await asyncio.to_thread(
                cloudwatch_client.put_metric_data,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                Namespace=namespace,
                MetricData=[metric_data],
            )

        except ClientError as exc:
            raise translate_cloudwatch_error(
                error=exc,
                service="cloudwatch",
                operation="put_metric_data",
                resource=namespace,
            ) from exc

    async def event_putting(
        *,
        event_bus: str,
        event_source: str,
        detail_type: str,
        detail: str,
    ) -> None:
        try:
            await asyncio.to_thread(
                eventbridge_client.put_events,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                Entries=[
                    {
                        "EventBusName": event_bus,
                        "Source": event_source,
                        "DetailType": detail_type,
                        "Detail": detail,
                        "Time": datetime.now(tz=UTC),
                    }
                ],
            )

        except ClientError as exc:
            raise translate_cloudwatch_error(
                error=exc,
                service="events",
                operation="put_events",
                resource=event_bus,
            ) from exc

    def trace_identifying(
        scope: ContextIdentifier,
        /,
    ) -> UUID:
        assert scope.scope_id in scopes  # nosec: B101

        return scopes[scope.scope_id].trace_id

    def log_recording(
        scope: ContextIdentifier,
        /,
        level: ObservabilityLevel,
        message: str,
        *args: Any,
        exception: BaseException | None,
    ) -> None:
        assert scope.scope_id in scopes  # nosec: B101

        if level < log_level:
            return

        formatted_message: str = message
        if args:
            try:
                formatted_message = message % args

            except Exception:
                formatted_message = message

        scopes[scope.scope_id].record_log(
            formatted_message,
            level=level,
            exception=exception,
        )

    def event_recording(
        scope: ContextIdentifier,
        /,
        level: ObservabilityLevel,
        *,
        event: str,
        attributes: Mapping[str, ObservabilityAttribute],
    ) -> None:
        assert scope.scope_id in scopes  # nosec: B101

        if level < log_level:
            return

        scopes[scope.scope_id].record_event(
            event,
            level=level,
            attributes=attributes,
        )

    def metric_recording(
        scope: ContextIdentifier,
        /,
        level: ObservabilityLevel,
        *,
        metric: str,
        value: float | int,
        unit: str | None,
        kind: ObservabilityMetricKind,
        attributes: Mapping[str, ObservabilityAttribute],
    ) -> None:
        assert scope.scope_id in scopes  # nosec: B101

        if level < log_level:
            return

        scopes[scope.scope_id].record_metric(
            metric,
            value=value,
            unit=unit,
            kind=kind,
            attributes=attributes,
        )

    def attributes_recording(
        scope: ContextIdentifier,
        /,
        level: ObservabilityLevel,
        attributes: Mapping[str, ObservabilityAttribute],
    ) -> None:
        assert scope.scope_id in scopes  # nosec: B101

        if level < log_level:
            return

        if not attributes:
            return

        scopes[scope.scope_id].record_attributes(
            attributes,
            level=level,
        )

    def scope_entering(
        scope: ContextIdentifier,
        /,
        *,
        links: Sequence[ObservabilityLink],
    ) -> str:
        assert scope.scope_id not in scopes  # nosec: B101

        scope_store: ScopeStore
        if links and not scope.is_root:
            # a linked scope starts a trace of its own, its tree still completes with the parent
            assert scope.parent_id in scopes  # nosec: B101
            scope_store = scopes[scope.parent_id].linked(scope, trace_id=uuid4(), links=links)

        elif scope.is_root:
            scope_store = ScopeStore(
                scope,
                trace_id=uuid4(),
                links=links,
                log_group=log_group,
                log_stream=log_stream,
                event_bus=event_bus,
                event_source=event_source,
                metrics_namespace=metrics_namespace,
                log_putting=log_putting,
                metric_putting=metric_putting,
                event_putting=event_putting,
                loop=_running_loop(),
            )

        else:
            assert scope.parent_id in scopes  # nosec: B101
            scope_store = scopes[scope.parent_id].child(scope)

        scopes[scope.scope_id] = scope_store

        scope_store.record_scope_start()

        return scope_store.trace_id.hex

    def scope_exiting(
        scope: ContextIdentifier,
        /,
        *,
        exception: BaseException | None,
    ) -> None:
        assert scope.scope_id in scopes  # nosec: B101

        scope_store: ScopeStore = scopes[scope.scope_id]
        scope_store.exit()
        scope_store.record_scope_end(exception)

        if not scope_store.try_complete():
            return  # not completed yet or already completed

        root_id: UUID = scope.path[0]
        # try complete parent scopes
        if not scope.is_root:
            parent_id: UUID = scope.parent_id
            while scopes[parent_id].try_complete():
                if parent_id == root_id:
                    break

                parent_id = scopes[parent_id].identifier.parent_id

        # check for root completion, releasing only the scopes of its own tree
        if scopes[root_id].completed:
            finished: list[UUID] = [
                scope_id
                for scope_id, store in scopes.items()
                if store.identifier.path[0] == root_id
            ]
            for scope_id in finished:
                del scopes[scope_id]

    return Observability(
        trace_identifying=trace_identifying,
        log_recording=log_recording,
        metric_recording=metric_recording,
        event_recording=event_recording,
        attributes_recording=attributes_recording,
        scope_entering=scope_entering,
        scope_exiting=scope_exiting,
    )


class ScopeStore:
    __slots__ = (
        "_completion_time",
        "_end_time",
        "_start_time",
        "event_bus",
        "event_putting",
        "event_source",
        "identifier",
        "links",
        "log_group",
        "log_putting",
        "log_stream",
        "loop",
        "metric_putting",
        "metrics_namespace",
        "nested",
        "trace_id",
    )

    def __init__(
        self,
        identifier: ContextIdentifier,
        /,
        *,
        trace_id: UUID,
        log_group: str,
        log_stream: str,
        event_bus: str,
        event_source: str,
        metrics_namespace: str,
        log_putting: AWSCloudwatchLogPutting,
        metric_putting: AWSCloudwatchMetricPutting,
        event_putting: AWSCloudwatchEventPutting,
        loop: asyncio.AbstractEventLoop | None = None,
        links: Sequence[ObservabilityLink] = (),
    ) -> None:
        self.identifier: ContextIdentifier = identifier
        # scopes of other traces this one refers to, a linked scope starts a trace of its own
        self.links: Sequence[ObservabilityLink] = links
        # loop running the scopes, records made from worker threads are scheduled onto it
        self.loop: asyncio.AbstractEventLoop | None = loop
        self.trace_id: UUID = trace_id
        self.log_group: str = log_group
        self.log_stream: str = log_stream
        self.event_bus: str = event_bus
        self.event_source: str = event_source
        self.metrics_namespace: str = metrics_namespace
        self.log_putting: AWSCloudwatchLogPutting = log_putting
        self.metric_putting: AWSCloudwatchMetricPutting = metric_putting
        self.event_putting: AWSCloudwatchEventPutting = event_putting
        self.nested: MutableSequence[ScopeStore] = []
        self._start_time: float = monotonic()
        self._end_time: float | None = None
        self._completion_time: float | None = None

    def child(
        self,
        identifier: ContextIdentifier,
        /,
    ) -> Self:
        child: Self = self.__class__(
            identifier,
            trace_id=self.trace_id,
            log_group=self.log_group,
            log_stream=self.log_stream,
            event_bus=self.event_bus,
            event_source=self.event_source,
            metrics_namespace=self.metrics_namespace,
            log_putting=self.log_putting,
            metric_putting=self.metric_putting,
            event_putting=self.event_putting,
            loop=self.loop,
        )
        self.nested.append(child)
        return child

    def linked(
        self,
        identifier: ContextIdentifier,
        /,
        *,
        trace_id: UUID,
        links: Sequence[ObservabilityLink],
    ) -> Self:
        linked: Self = self.__class__(
            identifier,
            trace_id=trace_id,
            log_group=self.log_group,
            log_stream=self.log_stream,
            event_bus=self.event_bus,
            event_source=self.event_source,
            metrics_namespace=self.metrics_namespace,
            log_putting=self.log_putting,
            metric_putting=self.metric_putting,
            event_putting=self.event_putting,
            loop=self.loop,
            links=links,
        )
        self.nested.append(linked)
        return linked

    @property
    def exited(self) -> bool:
        return self._end_time is not None

    def exit(self) -> None:
        assert self._end_time is None  # nosec: B101
        self._end_time = monotonic()

    @property
    def completed(self) -> bool:
        return self._completion_time is not None and all(nested.completed for nested in self.nested)

    def try_complete(self) -> bool:
        if self._end_time is None:
            return False  # not elegible for completion yet

        if self._completion_time is not None:
            return False  # already completed

        if not all(nested.completed for nested in self.nested):
            return False  # nested not completed

        self._completion_time = monotonic()
        return True  # successfully completed

    def record_log(
        self,
        message: str,
        /,
        *,
        level: ObservabilityLevel,
        exception: BaseException | None,
    ) -> None:
        attributes: MutableMapping[str, Any] = {
            "scope.name": self.identifier.name,
            "scope.id": str(self.identifier.scope_id),
        }
        parent_span_id: str | None = None if self.links else _parent_span_id(self.identifier)
        if parent_span_id is not None:
            attributes["span.parent_id"] = parent_span_id

        if exception is not None:
            attributes["exception.type"] = exception.__class__.__name__
            attributes["exception.message"] = str(exception)

        _deliver(
            self.loop,
            self.log_putting,
            log_stream=self.log_stream,
            log_group=self.log_group,
            message=_json_dumps(
                {
                    "time_unix_nano": time_ns(),
                    "severity_text": level.name,
                    "severity_number": level.value,
                    "body": message,
                    "trace_id": str(self.trace_id),
                    "span_id": _span_id(self.identifier),
                    "attributes": _sanitized_attributes(attributes),
                }
            ),
        )

    def record_exception(
        self,
        exception: BaseException,
        /,
    ) -> None:
        _deliver(
            self.loop,
            self.event_putting,
            event_bus=self.event_bus,
            event_source=self.event_source,
            detail_type="exception",
            detail=_json_dumps(
                {
                    "time_unix_nano": time_ns(),
                    "trace_id": str(self.trace_id),
                    "span_id": _span_id(self.identifier),
                    "name": "exception",
                    "attributes": _sanitized_attributes(
                        {
                            "scope.name": self.identifier.name,
                            "scope.id": str(self.identifier.scope_id),
                            "exception.type": exception.__class__.__name__,
                            "exception.message": str(exception),
                            "exception.stacktrace": "".join(
                                traceback.format_exception(
                                    exception.__class__,
                                    exception,
                                    exception.__traceback__,
                                )
                            ),
                        }
                    ),
                }
            ),
        )

    def record_event(
        self,
        event: str,
        /,
        *,
        level: ObservabilityLevel,
        attributes: Mapping[str, ObservabilityAttribute],
    ) -> None:
        _deliver(
            self.loop,
            self.event_putting,
            event_bus=self.event_bus,
            event_source=self.event_source,
            detail_type="event",
            detail=_json_dumps(
                {
                    "time_unix_nano": time_ns(),
                    "trace_id": str(self.trace_id),
                    "span_id": _span_id(self.identifier),
                    "severity_text": level.name,
                    "severity_number": level.value,
                    "name": event,
                    "attributes": _sanitized_attributes(
                        {
                            "scope.name": self.identifier.name,
                            "scope.id": str(self.identifier.scope_id),
                            **attributes,
                        }
                    ),
                }
            ),
        )

    def record_metric(
        self,
        name: str,
        /,
        *,
        value: float | int,
        unit: str | None,
        kind: ObservabilityMetricKind,
        attributes: Mapping[str, ObservabilityAttribute],
    ) -> None:
        metric_attributes: dict[str, ObservabilityAttribute] = dict(
            _sanitized_attributes(attributes)
        )
        metric_attributes.setdefault("otel.metric.kind", kind)
        _deliver(
            self.loop,
            self.metric_putting,
            namespace=self.metrics_namespace,
            metric=name,
            value=value,
            unit=unit,
            attributes=metric_attributes,
        )

    def record_attributes(
        self,
        attributes: Mapping[str, ObservabilityAttribute],
        /,
        *,
        level: ObservabilityLevel,
    ) -> None:
        if not attributes:
            return

        self.record_event(
            "attributes",
            level=level,
            attributes=attributes,
        )

    def record_scope_start(self) -> None:
        attributes: dict[str, ObservabilityAttribute] = {"span.name": self.identifier.name}
        if self.links:
            attributes["span.links.trace_id"] = tuple(str(link.trace_id) for link in self.links)
            attributes["span.links.span_id"] = tuple(link.scope_id.hex[-16:] for link in self.links)

        self.record_event(
            "span.start",
            level=ObservabilityLevel.INFO,
            attributes=attributes,
        )

    def record_scope_end(
        self,
        exception: BaseException | None,
        /,
    ) -> None:
        if exception is not None:
            self.record_exception(exception)

        self.record_event(
            "span.end",
            level=ObservabilityLevel.INFO,
            attributes={
                "span.name": self.identifier.name,
                "status.code": "ERROR" if exception is not None else "OK",
            },
        )


def _span_id(
    identifier: ContextIdentifier,
    /,
) -> str:
    return identifier.scope_id.hex[-16:]


def _parent_span_id(
    identifier: ContextIdentifier,
    /,
) -> str | None:
    if identifier.is_root:
        return None

    return identifier.parent_id.hex[-16:]


def _sanitized_attributes(
    attributes: Mapping[str, Any],
    /,
) -> Mapping[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in attributes.items():
        if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
            elements: tuple[Any, ...] = tuple(
                element
                for element in map(_attribute_value, cast(Sequence[Any], value))
                if element is not None
            )
            if elements:
                sanitized[key] = elements

        elif isinstance(value, Mapping):
            for name, item in cast(Mapping[str, Any], value).items():
                if (element := _attribute_value(item)) is not None:
                    sanitized[f"{key}.{name}"] = element

        elif (element := _attribute_value(value)) is not None:
            sanitized[key] = element

    return sanitized


def _attribute_value(
    value: Any,
    /,
) -> str | float | int | bool | None:
    if value is None or value is Missing:
        return None  # skip missing/empty

    if isinstance(value, str | float | int | bool):
        return value

    # unsupported values may hold secrets or huge payloads, only their type is reported
    return _type_label(value)


def _type_label(
    value: Any,
    /,
) -> str:
    return f"<{type(value).__name__}>"


def _json_dumps(
    payload: Mapping[str, Any],
    /,
) -> str:
    return json.dumps(
        payload,
        ensure_ascii=True,
        separators=(",", ":"),
        default=_type_label,
    )


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()

    except RuntimeError:
        return None


def _deliver(
    loop: asyncio.AbstractEventLoop | None,
    function: Any,
    /,
    **kwargs: Any,
) -> None:
    if _running_loop() is not None:
        _put(function, kwargs)
        return

    # called from a worker thread, tasks can be created only on the loop
    if loop is None or loop.is_closed():
        return  # nothing to deliver the record to

    loop.call_soon_threadsafe(_put, function, kwargs)


def _put(
    function: Any,
    kwargs: Mapping[str, Any],
    /,
) -> None:
    # delivery outlives the scope which recorded it, each record is put on its own
    detached(
        function(**kwargs),
        failure="Cloudwatch observability failed to deliver a record",
    )
