from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

from acp.schema import (
    ClientCapabilities,
    ClientSessionCapabilities,
    SessionUpdateTokenUsage,
    TextContentBlock,
    TokenUsageCapabilities,
    Usage,
)
import pytest

from tests.stubs.fake_client import FakeClient
from vibe.acp.agent import VibeAcpAgent
from vibe.acp.session import AcpSession
from vibe.app_server.events import AppServerEvent
from vibe.app_server.models import AgentStatsSnapshot
from vibe.app_server.session import AppServerSession


def _stats(prompt: int, completion: int, cached: int) -> AgentStatsSnapshot:
    return AgentStatsSnapshot(
        session_prompt_tokens=prompt,
        session_completion_tokens=completion,
        session_cached_tokens=cached,
    )


def _agent_with_session(
    before: AgentStatsSnapshot,
    after: AgentStatsSnapshot,
    *,
    advertise_token_usage: bool = True,
) -> tuple[VibeAcpAgent, AcpSession, FakeClient]:
    app_server = MagicMock(spec=AppServerSession)
    app_server.turn_active = False
    app_server.unsolicited_events_pending = False
    app_server.resources = MagicMock()
    app_server.resources.runtime.stats = before
    app_server.resources.config.current.active_model.name = "devstral-latest"
    app_server.resources.feedback.should_show = AsyncMock(return_value=False)
    app_server.state.turns = []

    async def act(*_args: Any, **_kwargs: Any) -> AsyncIterator[AppServerEvent]:
        app_server.resources.runtime.stats = after
        return
        yield

    app_server.act = act
    session = AcpSession(
        session_id="session",
        app_server=cast(AppServerSession, app_server),
        cwd=Path.cwd(),
        commands=MagicMock(),
    )
    client = FakeClient()
    agent = VibeAcpAgent()
    agent.client = client
    if advertise_token_usage:
        agent.client_capabilities = ClientCapabilities(
            session=ClientSessionCapabilities(token_usage=TokenUsageCapabilities())
        )
    else:
        agent.client_capabilities = ClientCapabilities()
    agent.sessions[session.id] = session
    cast(Any, agent)._command_controller.execute = AsyncMock(return_value=None)
    cast(Any, agent)._record_skill_command = MagicMock()
    cast(Any, agent)._prepare_turn_input = AsyncMock(return_value=MagicMock())
    return agent, session, client


@pytest.mark.asyncio
async def test_prompt_reports_this_turns_token_usage_when_advertised() -> None:
    agent, session, client = _agent_with_session(
        before=_stats(prompt=1000, completion=200, cached=400),
        after=_stats(prompt=1300, completion=250, cached=500),
        advertise_token_usage=True,
    )

    response = await agent.prompt(
        session.id, [TextContentBlock(type="text", text="hello")]
    )

    assert response.stop_reason == "end_turn"
    token_updates = [
        note.update
        for note in client._session_updates
        if isinstance(note.update, SessionUpdateTokenUsage)
    ]
    assert len(token_updates) == 1
    assert token_updates[0].model == "devstral-latest"
    assert token_updates[0].usage == Usage(
        input_tokens=300, output_tokens=50, total_tokens=350, cached_read_tokens=100
    )


@pytest.mark.asyncio
async def test_prompt_omits_token_usage_when_client_does_not_advertise_capability() -> (
    None
):
    agent, session, client = _agent_with_session(
        before=_stats(prompt=1000, completion=200, cached=400),
        after=_stats(prompt=1300, completion=250, cached=500),
        advertise_token_usage=False,
    )

    response = await agent.prompt(
        session.id, [TextContentBlock(type="text", text="hello")]
    )

    assert response.stop_reason == "end_turn"
    assert not any(
        isinstance(note.update, SessionUpdateTokenUsage)
        for note in client._session_updates
    )
