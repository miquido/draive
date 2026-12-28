from collections.abc import (
    AsyncGenerator,
    Mapping,
    MutableMapping,
    Sequence,
)
from typing import Any, NoReturn, Self, final
from uuid import UUID

from haiway import Map, Meta, MetaValues

from draive.agents.agent import Agent, agent_sending_tool
from draive.agents.types import AgentException, AgentIdentity, AgentMessage, AgentUnavailable
from draive.models.types import ModelToolHandling
from draive.multimodal import Multimodal, MultimodalContentPart
from draive.tools import Tool
from draive.utils import ProcessingEvent

__all__ = ("AgentsGroup",)


@final
class AgentsGroup:
    """Registry of agents indexed by stable URI, supporting replacement.

    The group provides direct lookup by agent name or URI and can expose the
    registered agents as tools for model-driven delegation.
    """

    @classmethod
    def of(
        cls,
        *agents: Agent | AgentIdentity,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create an agent group indexed by agent URI.

        Parameters
        ----------
        *agents : Agent | AgentIdentity
            Agents to include in the group.
        meta : Meta | MetaValues | None, default=None
            Metadata attached to the group.

        Returns
        -------
        Self
            Immutable agent group instance.

        Raises
        ------
        ValueError
            Raised when agent names or URIs are not unique, or an agent is named with the URI
            of another one.
        """

        available: MutableMapping[str, Agent] = {}
        for agent_or_identity in agents:
            agent: Agent
            if isinstance(agent_or_identity, AgentIdentity):
                agent = Agent(
                    identity=agent_or_identity,
                    executing=_undefined_agent,
                    # what it supports is not known before it is bound
                    sending=_undefined_sending,
                    resuming=_undefined_resuming,
                )

            else:
                assert isinstance(agent_or_identity, Agent)  # nosec: B101
                agent = agent_or_identity

            if agent.identity.uri in available:
                raise ValueError(f"Agent `{agent.identity.uri}` is already defined")

            available[agent.identity.uri] = agent

        return cls(
            agents=available,
            meta=Meta.of(meta),
        )

    __slots__ = (
        "_agents",
        "_names",
        "meta",
    )

    def __init__(
        self,
        agents: Mapping[str, Agent],
        meta: Meta = Meta.empty,
    ) -> None:
        """Initialize an agent group from agents indexed by URI.

        Parameters
        ----------
        agents : Mapping[str, Agent]
            Concrete or placeholder agents indexed by their identity URI.
        meta : Meta, default=Meta.empty
            Metadata attached to the group itself.

        Raises
        ------
        ValueError
            Raised when a key differs from the URI of its agent, agent names are not unique,
            or an agent is named with the URI of another one.
        """
        self._agents: Mapping[str, Agent]
        object.__setattr__(
            self,
            "_agents",
            Map(agents),  # make a copy
        )
        self._names: Mapping[str, str]
        object.__setattr__(
            self,
            "_names",
            Map({agent.identity.name: agent.identity.uri for agent in agents.values()}),
        )
        if len(self._agents) != len(self._names):
            raise ValueError("AgentsGroup agents must have unique names")

        for uri, agent in self._agents.items():
            if agent.identity.uri != uri:
                raise ValueError(f"Agent `{agent.identity.uri}` is indexed by `{uri}`")

            # a call finds agents by URI first, the one with such a name could not be reached by it
            if self._names.get(uri, uri) != uri:
                raise ValueError(f"Agent `{self._names[uri]}` is named with the URI of another one")

        self.meta: Meta
        object.__setattr__(
            self,
            "meta",
            meta,
        )

    def bind(
        self,
        agent: Agent,
    ) -> None:
        """Bind a concrete agent to an existing entry.

        Parameters
        ----------
        agent : Agent
            Agent instance whose URI must match an existing entry. Both
            placeholders and concrete agents can be replaced.

        Returns
        -------
        None
            This method replaces the registered agent in place.

        Raises
        ------
        AgentException
            Raised when the URI was not declared or the name conflicts with
            another registered agent's name or URI.
        """
        if agent.identity.uri not in self._agents:
            raise AgentException("AgentGroup agents can't be extended")

        matching = self._resolve(agent.identity.name)
        if matching is not None and matching.identity.uri != agent.identity.uri:
            raise AgentException(f"Agent `{agent.identity.name}` is already defined")

        names = dict(self._names)
        del names[self._agents[agent.identity.uri].identity.name]
        names[agent.identity.name] = agent.identity.uri

        object.__setattr__(
            self,
            "_agents",
            Map(
                {
                    **self._agents,
                    agent.identity.uri: agent,
                }
            ),
        )
        object.__setattr__(
            self,
            "_names",
            Map(names),
        )
        assert len(self._agents) == len(self._names)  # nosec: B101

    def _resolve(
        self,
        reference: str,
    ) -> Agent | None:
        if selected := self._agents.get(reference):
            return selected

        if uri := self._names.get(reference):
            return self._agents[uri]

        return None

    async def call(
        self,
        agent: str,
        *,
        thread: UUID | None = None,
        input: Multimodal,  # noqa: A002
        meta: Meta | MetaValues | None = None,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        """Call a selected agent directly through the group.

        Parameters
        ----------
        agent : str
            URI or name of the agent to execute.
        thread : UUID | None, default=None
            Conversation thread identifier forwarded to the selected agent.
        input : Multimodal
            Input payload forwarded to the selected agent.
        meta : Meta | MetaValues | None, default=None
            Metadata forwarded to the selected agent call.

        Returns
        -------
        AsyncGenerator[MultimodalContentPart | ProcessingEvent]
            Stream of chunks emitted by the selected agent.

        Raises
        ------
        AgentUnavailable
            Raised when the referenced agent name is not defined in the group.
        """
        if selected := self._resolve(agent):
            agent_stream: AsyncGenerator[MultimodalContentPart | ProcessingEvent] = selected.call(
                thread=thread,
                input=input,
                meta=meta,
            )
            try:
                async for chunk in agent_stream:
                    yield chunk

            finally:
                # release the agent when the consumer stops before its end
                await agent_stream.aclose()

        else:
            raise AgentUnavailable(f"Agent `{agent}` is not defined")

    def as_tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        handling: ModelToolHandling = "response",
        meta: Meta | MetaValues | None = None,
    ) -> Tool:
        """Expose the declared agents as a tool sending messages to them.

        The model selects the agent by name and, unless ``handling`` is ``"output"``,
        decides by the ``answer`` argument of each call if it waits for the answer - see
        ``Agent.as_tool``. The argument is left out when no agent of the group can take
        messages without an answer.

        Parameters
        ----------
        name : str | None, default=None
            Explicit tool name. When omitted, a name is derived from
            ``handling``.
        description : str | None, default=None
            Explicit tool description. When omitted, a description listing the
            declared agents is generated automatically.
        handling : ModelToolHandling, default="response"
            Tool handling mode used to determine both the generated defaults and
            how the resulting tool is interpreted by the model runtime.
        meta : Meta | MetaValues | None, default=None
            Metadata attached to the generated tool.

        Returns
        -------
        Tool
            Tool that accepts an agent name and a message for the selected agent.

        Raises
        ------
        AgentUnavailable
            Raised when the generated tool is invoked with an agent name that is
            declared in the schema but not currently bound.
        """
        tool_name: str
        action: str
        match handling:
            case "response":
                tool_name = "agent_send"
                action = "Send a message to one of available agents:"

            case "output":
                tool_name = "agent_handover"
                action = "Hand over your task to one of available agents:"

        def selected(agent: str | None) -> Agent:
            if resolved := self._resolve(agent or ""):
                return resolved

            raise AgentUnavailable(f"Agent `{agent}` is not defined")

        agents: Sequence[Agent] = tuple(self._agents.values())
        return agent_sending_tool(
            selected,
            name=name if name is not None else tool_name,
            description=(
                description
                if description is not None
                else "\n".join(
                    (
                        action,
                        *(
                            f'<agent name="{agent.identity.name}">'
                            f"{agent.identity.description}</agent>"
                            for agent in agents
                        ),
                    )
                )
            ),
            selection={
                "agent": {
                    "type": "string",
                    "enum": tuple(agent.identity.name for agent in agents),
                    "description": "Selected agent name",
                },
            },
            answer_optional=any(agent.supports_background for agent in agents),
            handling=handling,
            meta=meta,
        )

    def __setattr__(
        self,
        name: str,
        value: Any,
    ) -> NoReturn:
        raise AttributeError(
            f"Can't modify immutable {self.__class__.__qualname__},"
            f" attribute - '{name}' cannot be modified"
        )

    def __delattr__(
        self,
        name: str,
    ) -> NoReturn:
        raise AttributeError(
            f"Can't modify immutable {self.__class__.__qualname__},"
            f" attribute - '{name}' cannot be deleted"
        )


async def _undefined_agent(
    message: AgentMessage,
) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
    raise AgentUnavailable("Agent execution method undefined!")
    yield  # converts to AsyncGenerator


async def _undefined_sending(
    message: AgentMessage,
) -> None:
    raise AgentUnavailable("Agent execution method undefined!")


async def _undefined_resuming() -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
    raise AgentUnavailable("Agent execution method undefined!")
    yield  # converts to AsyncGenerator
