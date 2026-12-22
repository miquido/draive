import json
import re
import unicodedata
from base64 import b64decode
from collections.abc import Callable, Collection, Iterable, MutableSequence, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Final, NoReturn, cast, final

from haiway import (
    AttributePath,
    AttributeRequirement,
    RequirementAnd,
    RequirementContainedIn,
    RequirementContains,
    RequirementContainsAny,
    RequirementEqual,
    RequirementNotEqual,
    RequirementOr,
    RequirementTextMatch,
    State,
    ctx,
)
from haiway.postgres import Postgres, PostgresRow, PostgresValue
from haiway.types.basic import basic_value

from draive.embedding import (
    Embedded,
    ImageEmbedding,
    TextEmbedding,
    VectorIndex,
    mmr_vector_similarity_search,
)
from draive.multimodal import TextContent
from draive.postgres._transaction import postgres_transaction
from draive.resources import ResourceContent
from draive.resources._mime import is_text_mime_type

__all__ = (
    "PostgresVectorIndex",
    "postgres_identifier",
)

_IDENTIFIER_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PATH_SEGMENT_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_]+")
_WORD_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"\b\w+\b", re.UNICODE)


@final
class PostgresVectorIndex:
    """Factory namespace for Postgres-backed vector index implementations.

    Public API is provided through :meth:`prepare`, which builds and returns a
    :class:`VectorIndex` implementation using Postgres for persistence and search.

    Parameters
    ----------
    None
        This class is used as a static factory and does not accept initialization
        arguments.

    Returns
    -------
    PostgresVectorIndex
        A utility class representing the Postgres vector index factory API.
        Use :meth:`prepare` to obtain a runtime :class:`VectorIndex` instance:
        ``prepare(*, mmr_multiplier: int = 8) -> VectorIndex``.

    Raises
    ------
    AssertionError
        Raised by :meth:`prepare` when ``mmr_multiplier`` is less than ``1``.
    """

    @staticmethod
    def prepare(  # noqa: C901, PLR0915
        *,
        mmr_multiplier: int = 8,
    ) -> VectorIndex:
        """Create a Postgres-backed implementation of :class:`VectorIndex`.

        Parameters
        ----------
        mmr_multiplier
            Multiplier applied to ``limit`` to determine how many database rows are
            fetched before applying Maximal Marginal Relevance (MMR) re-ranking.

        Returns
        -------
        VectorIndex
            A VectorIndex implementation persisting entries in Postgres.

        Raises
        ------
        ValueError
            When ``mmr_multiplier`` is not positive. The returned index raises it too
            for an attribute that is not a path or a function, for unsupported content
            and for a ``score_threshold`` without a ``query``.

        Notes
        ------
        Example schema:
        ```
        CREATE TABLE IF NOT EXISTS your_table_name (
            id UUID NOT NULL DEFAULT gen_random_uuid(),
            embedding VECTOR(<dimension>) NOT NULL,
            payload JSONB NOT NULL,
            meta JSONB NOT NULL,
            created TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        -- Recommended for cosine similarity
        CREATE INDEX IF NOT EXISTS your_table_name_embedding_idx
            ON your_table_name
            USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 100);

        ```
        """
        if mmr_multiplier <= 0:
            raise ValueError("mmr_multiplier has to be greater than zero")

        async def index[Model: State, Value: ResourceContent | TextContent | str](
            model: type[Model],
            /,
            *,
            attribute: Callable[[Model], Value] | AttributePath[Model, Value] | Value,
            values: Collection[Model],
            **extra: Any,
        ) -> None:
            if not isinstance(attribute, AttributePath | Callable):
                raise ValueError(
                    f"Prepare parameter path by using {model.__name__}._.path.to.property"
                )

            value_selector: Callable[[Model], Value] = cast(Callable[[Model], Value], attribute)

            selected_values: list[str | bytes] = []
            for value in values:
                selected: Value = value_selector(value)
                match selected:
                    case str():
                        selected_values.append(selected)

                    case TextContent():
                        selected_values.append(selected.text)

                    case ResourceContent():
                        if not selected.mime_type.startswith("image"):
                            raise ValueError(f"{selected.mime_type} embedding is not supported")

                        selected_values.append(selected.to_bytes())

            embedded_values: Sequence[Embedded[Model]]
            if all(isinstance(value, str) for value in selected_values):
                embedded_values = [
                    Embedded(
                        value=value,
                        vector=embedded.vector,
                        meta=embedded.meta,
                    )
                    for embedded, value in zip(
                        await TextEmbedding.embed_many(
                            selected_values,
                            **extra,
                        ),
                        values,
                        strict=True,
                    )
                ]

            elif all(isinstance(value, bytes) for value in selected_values):
                embedded_values = [
                    Embedded(
                        value=value,
                        vector=embedded.vector,
                        meta=embedded.meta,
                    )
                    for embedded, value in zip(
                        await ImageEmbedding.embed_many(
                            cast(list[bytes], selected_values),
                            **extra,
                        ),
                        values,
                        strict=True,
                    )
                ]

            else:
                raise ValueError("Selected attribute values have to be the same type")

            created_timestamp: datetime = datetime.now(UTC)
            async with postgres_transaction() as connection:
                for idx, embedded in enumerate(embedded_values):
                    await connection.execute(
                        f"""
                        INSERT INTO {postgres_identifier(model.__name__)} (
                            embedding,
                            payload,
                            meta,
                            created
                        )

                        VALUES (
                            $1::VECTOR,
                            $2::JSONB,
                            $3::JSONB,
                            $4::TIMESTAMPTZ
                        );
                        """,  # nosec: B608
                        postgres_vector(embedded.vector),
                        embedded.value.to_json(),
                        embedded.meta.to_json(),
                        created_timestamp + timedelta(microseconds=idx),
                    )

            ctx.log_info("Vector index update completed.")

        async def search[Model: State](  # noqa: C901, PLR0912
            model: type[Model],
            /,
            *,
            query: Sequence[float] | ResourceContent | TextContent | str | None = None,
            score_threshold: float | None = None,
            requirements: AttributeRequirement[Model] | None = None,
            limit: int | None = None,
            rerank: bool = False,
            **extra: Any,
        ) -> Sequence[Model]:
            if query is None and score_threshold is not None:
                raise ValueError("score_threshold requires a query")

            where_clause: str
            arguments: Sequence[Sequence[PostgresValue] | PostgresValue]
            if query is None:
                where_clause, arguments = resolve_requirements(requirements)
                if where_clause:
                    where_clause = f"WHERE {where_clause}"

                parameters: Sequence[Sequence[PostgresValue] | PostgresValue] = [
                    *arguments,
                    limit or 8,
                ]
                results: Sequence[PostgresRow] = await Postgres.fetch(
                    f"""
                    SELECT
                        payload

                    FROM {postgres_identifier(model.__name__)}

                    {where_clause}
                    ORDER BY created DESC
                    LIMIT ${len(parameters)};
                    """,  # nosec: B608
                    *parameters,
                )

                return tuple(model.from_json(cast(str, result["payload"])) for result in results)

            query_vector: Sequence[float]
            match query:
                case str():
                    query_vector = (await TextEmbedding.embed(query, **extra)).vector

                case TextContent():
                    query_vector = (await TextEmbedding.embed(query.text, **extra)).vector

                case ResourceContent() if query.mime_type.startswith("image"):
                    query_vector = (await ImageEmbedding.embed(query.to_bytes(), **extra)).vector

                case ResourceContent() if is_text_mime_type(query.mime_type):
                    query_vector = (
                        await TextEmbedding.embed(b64decode(query.data).decode(), **extra)
                    ).vector

                case ResourceContent():
                    raise ValueError(f"{query.mime_type} embedding is not supported")

                case vector:
                    query_vector = vector

            # bound in the pgvector text form - `query_vector` itself stays numeric
            # for the MMR reranking below
            arguments: Sequence[Sequence[PostgresValue] | PostgresValue] = (
                postgres_vector(query_vector),
            )
            # `<=>` is the cosine distance - matching both the `score_threshold`
            # conversion below and the recommended `vector_cosine_ops` index
            similarity_expression: str = f"embedding <=> ${len(arguments)}"

            where_clause, arguments = resolve_requirements(requirements, arguments=arguments)

            if score_threshold is not None:
                arguments = (*arguments, 1.0 - float(score_threshold))
                threshold_clause: str = f"{similarity_expression} <= ${len(arguments)}"
                if where_clause:
                    where_clause = f"WHERE {threshold_clause} AND ({where_clause})"

                else:
                    where_clause = f"WHERE {threshold_clause}"

            elif where_clause:
                where_clause = f"WHERE {where_clause}"

            arguments = (*arguments, (limit or 8) * mmr_multiplier if rerank else (limit or 8))
            results: Sequence[PostgresRow] = await Postgres.fetch(
                f"""
                SELECT
                    embedding::REAL[] AS embedding,
                    payload

                FROM {postgres_identifier(model.__name__)}

                {where_clause}
                ORDER BY {similarity_expression}
                LIMIT ${len(arguments)};
                """,  # nosec: B608
                *arguments,
            )

            if not rerank:
                return tuple(model.from_json(cast(str, result["payload"])) for result in results)

            # asyncpg has no codec for the pgvector `VECTOR` type - it is selected
            # cast to `REAL[]` (pgvector stores float4, so the cast is exact) which
            # decodes to the floats the reranking below computes on
            matching: list[Embedded[Model]] = [
                Embedded[Model](
                    vector=cast(Sequence[float], result["embedding"]),
                    value=model.from_json(cast(str, result["payload"])),
                )
                for result in results
            ]
            return tuple(
                matching[index].value
                for index in mmr_vector_similarity_search(
                    query_vector=query_vector,
                    values_vectors=[element.vector for element in matching],
                    limit=limit or 8,
                )
            )

        async def delete[Model: State](
            model: type[Model],
            /,
            *,
            requirements: AttributeRequirement[Model] | None = None,
            **extra: Any,
        ) -> None:
            if requirements is None:
                await Postgres.execute(
                    f"""
                    DELETE FROM {postgres_identifier(model.__name__)};
                    """,  # nosec: B608
                )
                ctx.log_info(f"Removed all entries for {model.__name__}.")

                return

            where_clause: str
            arguments: Sequence[Sequence[PostgresValue] | PostgresValue]
            where_clause, arguments = resolve_requirements(requirements)
            if where_clause:
                where_clause = f"WHERE {where_clause}"

            await Postgres.execute(
                f"""
                DELETE FROM {postgres_identifier(model.__name__)}
                {where_clause};
                """,  # nosec: B608
                *arguments,
            )
            ctx.log_info(f"Removed filtered entries for {model.__name__}.")

        return VectorIndex(
            indexing=index,
            searching=search,
            deleting=delete,
        )

    __slots__ = ()

    def __init__(self) -> NoReturn:
        raise RuntimeError("PostgresVectorIndex instantiation is forbidden")


def _resolve_requirement(  # noqa: C901, PLR0911
    requirement: AttributeRequirement[Any],
    /,
    arguments: Sequence[Sequence[PostgresValue] | PostgresValue],
) -> tuple[str, Sequence[Sequence[PostgresValue] | PostgresValue]]:
    resolved_arguments: Sequence[Sequence[PostgresValue] | PostgresValue]
    match requirement.condition:
        case RequirementAnd(left=left, right=right):
            left_sql, partial_arguments = _resolve_requirement(
                left,
                arguments=arguments,
            )
            right_sql, resolved_arguments = _resolve_requirement(
                right,
                arguments=partial_arguments,
            )
            return f"({left_sql} AND {right_sql})", resolved_arguments

        case RequirementOr(left=left, right=right):
            left_sql, partial_arguments = _resolve_requirement(
                left,
                arguments=arguments,
            )
            right_sql, resolved_arguments = _resolve_requirement(
                right,
                arguments=partial_arguments,
            )
            return f"({left_sql} OR {right_sql})", resolved_arguments

        case RequirementEqual(path=path, value=value):
            accessor, resolved_arguments = _json_accessor(path, arguments)
            resolved_arguments = [*resolved_arguments, _json_value(value)]
            return (
                f"{accessor} = ${len(resolved_arguments)}::JSONB",
                resolved_arguments,
            )

        case RequirementNotEqual(path=path, value=value):
            accessor, resolved_arguments = _json_accessor(path, arguments)
            resolved_arguments = [*resolved_arguments, _json_value(value)]
            return (
                f"({accessor} IS DISTINCT FROM ${len(resolved_arguments)}::JSONB)",
                resolved_arguments,
            )

        case RequirementContainedIn(path=path, values=values):
            accessor, resolved_arguments = _json_accessor(path, arguments)
            resolved_arguments = [*resolved_arguments, _json_values(values)]
            return (
                f"{accessor} = ANY(${len(resolved_arguments)}::JSONB[])",
                resolved_arguments,
            )

        case RequirementContainsAny(path=path, values=values):
            accessor, resolved_arguments = _json_accessor(path, arguments)
            elements: str = _array_or_empty(accessor)
            resolved_arguments = [*resolved_arguments, _json_values(values)]
            return (
                # the interpolated accessor is fully parameterized
                f"EXISTS (SELECT 1 FROM jsonb_array_elements({elements}) AS element"  # nosec: B608
                f" WHERE element = ANY(${len(resolved_arguments)}::JSONB[]))",
                resolved_arguments,
            )

        case RequirementContains(path=path, value=value):
            accessor, resolved_arguments = _json_accessor(path, arguments)
            elements = _array_or_empty(accessor)
            resolved_arguments = [*resolved_arguments, _json_value(value)]
            return (
                # the interpolated accessor is fully parameterized
                f"EXISTS (SELECT 1 FROM jsonb_array_elements({elements}) AS element"  # nosec: B608
                f" WHERE element = ${len(resolved_arguments)}::JSONB)",
                resolved_arguments,
            )

        case RequirementTextMatch(path=path, value=value):
            tokens: Sequence[str] = _text_tokens(value)
            if not tokens:
                return "TRUE", arguments  # nothing to match, same as haiway checks

            accessor, resolved_arguments = _json_text_accessor(path, arguments)
            clauses: MutableSequence[str] = []
            for token in tokens:
                resolved_arguments = [*resolved_arguments, token]
                # `\y` anchors at word boundaries, matching whole tokens
                # the same way the in memory requirement check does
                clauses.append(
                    f"{accessor} ~* ('\\y' || ${len(resolved_arguments)}::TEXT || '\\y')"
                )

            return f"({' AND '.join(clauses)})", resolved_arguments


def _array_or_empty(accessor: str) -> str:
    # jsonb_array_elements fails the whole statement for any non array value
    return f"(CASE WHEN jsonb_typeof({accessor}) = 'array' THEN {accessor} ELSE '[]'::JSONB END)"


def resolve_requirements(
    requirement: AttributeRequirement[Any] | None,
    /,
    arguments: Sequence[Sequence[PostgresValue] | PostgresValue] = (),
) -> tuple[str, Sequence[Sequence[PostgresValue] | PostgresValue]]:
    if requirement is None:
        return ("", arguments)

    where_clause: str
    where_clause, arguments = _resolve_requirement(
        requirement,
        arguments=arguments,
    )

    return (where_clause, arguments)


def postgres_vector(
    vector: Sequence[float],
    /,
) -> str:
    """Render an embedding vector in the pgvector text representation.

    asyncpg has no codec for the pgvector `VECTOR` type, so a bound sequence is
    rejected with `expected str`. The text form is what the type accepts on input.
    """
    return f"[{','.join(repr(float(element)) for element in vector)}]"


def postgres_identifier(
    value: str,
    /,
) -> str:
    """Verify a table name before interpolating it into a statement.

    Postgres has no parameter form for table names, they have to be inlined,
    therefore each one has to be constrained to safe characters only.
    """
    if _IDENTIFIER_PATTERN.fullmatch(value):
        return value

    raise ValueError(f"Invalid Postgres identifier: {value!r}")


def _path_segments(
    path: AttributePath[Any, Any],
    /,
) -> Sequence[str]:
    # the payload is stored serialized, attribute aliases have to be applied
    segments: Sequence[str] = tuple(str(component) for component in path.serialized_components)
    if not segments or any(
        _PATH_SEGMENT_PATTERN.fullmatch(segment) is None for segment in segments
    ):
        raise ValueError(f"Invalid Postgres attribute path: {path!r}")

    return segments


def _text_tokens(
    value: str,
    /,
) -> Sequence[str]:
    return tuple(_WORD_TOKEN_PATTERN.findall(unicodedata.normalize("NFC", value).casefold()))


def _json_accessor(
    path: AttributePath[Any, Any],
    /,
    arguments: Sequence[Sequence[PostgresValue] | PostgresValue],
) -> tuple[str, Sequence[Sequence[PostgresValue] | PostgresValue]]:
    # The path is bound as a parameter instead of being inlined within a literal,
    # additionally `#>` preserves the `jsonb` type - unlike the `#>>` text accessor
    # which forces each compared argument to be `text`, allowing only strings.
    resolved_arguments: Sequence[Sequence[PostgresValue] | PostgresValue] = [
        *arguments,
        _path_segments(path),
    ]
    return (f"payload #> ${len(resolved_arguments)}::TEXT[]", resolved_arguments)


def _json_text_accessor(
    path: AttributePath[Any, Any],
    /,
    arguments: Sequence[Sequence[PostgresValue] | PostgresValue],
) -> tuple[str, Sequence[Sequence[PostgresValue] | PostgresValue]]:
    # `#>>` unwraps the stored json string into text required by regex matching
    resolved_arguments: Sequence[Sequence[PostgresValue] | PostgresValue] = [
        *arguments,
        _path_segments(path),
    ]
    return (f"payload #>> ${len(resolved_arguments)}::TEXT[]", resolved_arguments)


def _json_value(
    value: Any,
    /,
) -> str:
    # `jsonb` arguments are bound as their JSON representation, encoded exactly
    # the way the compared payload was
    return json.dumps(basic_value(value, strict=False))


def _json_values(
    values: Iterable[Any],
    /,
) -> Sequence[str]:
    return [_json_value(value) for value in values]
