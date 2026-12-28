from __future__ import annotations

from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock

from acp.schema import (
    ClientCapabilities,
    ClientSessionCapabilities,
    ConfigOptionUpdate,
    ImageContentBlock,
    InitialSessionConfigOption2,
    SessionConfigOptionSelect,
    SessionCursorsCapabilities,
    SessionInfoUpdate,
    SessionUpdateCursorUpdate,
    SessionUpdateNotice,
    SystemPrompt,
    TextContentBlock,
)
import httpx
import pytest
import respx

from tests.acp.conftest import _create_acp_agent
from tests.constants import CHAT_COMPLETIONS_PATH, MISTRAL_BASE_URL
from tests.stubs.fake_client import FakeClient
from tests.stubs.mistral_responses import mistral_sse_payload
from vibe.acp.agent import VibeAcpAgent
from vibe.acp.exceptions import INVALID_PARAMS, RESOURCE_NOT_FOUND
from vibe.app_server.models import (
    AccountBudgetView,
    AccountBudgetWindowView,
    AccountStatus,
    AccountView,
)


def _client(agent: VibeAcpAgent) -> FakeClient:
    return cast(FakeClient, agent.client)


@pytest.mark.asyncio
async def test_auth_status_and_status_update_dedup(
    monkeypatch: pytest.MonkeyPatch, config_dir: Path
) -> None:
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    (config_dir / ".env").write_text("MISTRAL_API_KEY=test-key\n", encoding="utf-8")
    agent = _create_acp_agent()
    client = _client(agent)
    try:
        status = await agent.auth_status()
        assert status.state == "authenticated"
        assert status.accounts is not None
        assert len(status.accounts) == 1
        assert status.accounts[0].active is True

        await agent.logout()
        assert len(client.auth_status_updates) == 1
        assert client.auth_status_updates[0][0] == "unauthenticated"

        # Re-evaluating unchanged status must not emit a duplicate notification.
        await agent._emit_auth_status_update_if_changed()
        assert len(client.auth_status_updates) == 1
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_quota_status_without_and_with_open_session(tmp_path: Path) -> None:
    agent = _create_acp_agent()
    try:
        empty = await agent.quota_status()
        assert empty.pools == []

        created = await agent.new_session(cwd=str(tmp_path), mcp_servers=[])
        session = agent.sessions[created.session_id]
        snapshot = AccountView(
            status=AccountStatus.READY,
            budget=AccountBudgetView(
                usage_percentage=42.5,
                reset_at="2026-01-01T00:00:00Z",
                payg_enabled=False,
                windows=[
                    AccountBudgetWindowView(
                        name="day",
                        usage_percentage=20.0,
                        resets_at="2026-01-01T00:00:00Z",
                    )
                ],
            ),
        )
        session.app_server.resources.account.read = AsyncMock(return_value=snapshot)

        quota = await agent.quota_status()
        assert len(quota.pools) == 1
        pool = quota.pools[0]
        assert pool.pool_id == "mistral-vibe-allowance"
        assert pool.state == "available"
        assert len(pool.meters) == 2
        assert pool.meters[0].meter_id == "monthly"
        assert pool.meters[0].used_percent == 42.5
        assert pool.meters[1].meter_id == "day"
        assert pool.meters[1].window == "P1D"
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_archive_unarchive_status_title_and_list_filters(
    tmp_path: Path, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(f"{MISTRAL_BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=httpx.Response(
            200,
            content=mistral_sse_payload("Saved.", None, finish_reason="stop"),
            headers={"Content-Type": "text/event-stream"},
        )
    )
    agent = _create_acp_agent()
    client = _client(agent)
    try:
        created = await agent.new_session(cwd=str(tmp_path), mcp_servers=[])
        session_id = created.session_id
        # Run one turn so the session is persisted in the session store.
        await agent.prompt(
            session_id, [TextContentBlock(type="text", text="persist session")]
        )

        # Live session status is "open".
        live_status = await agent.session_status(session_id)
        assert live_status.status == "open"

        # Set title validates non-empty and emits session_info_update.
        with pytest.raises(Exception) as empty_err:
            await agent.set_session_title(session_id, "   ")
        assert getattr(empty_err.value, "code", None) == INVALID_PARAMS

        renamed = await agent.set_session_title(session_id, "Refactored ACP")
        assert renamed.title == "Refactored ACP"
        assert any(
            isinstance(note.update, SessionInfoUpdate)
            and note.update.title == "Refactored ACP"
            for note in client._session_updates
        )

        # Archive hides session from default list, shows in include/only.
        await agent.archive_session(session_id)
        default_list = await agent.list_sessions(cwd=str(tmp_path))
        assert all(item.session_id != session_id for item in default_list.sessions)

        only_archived = await agent.list_sessions(cwd=str(tmp_path), archived="only")
        matching = [s for s in only_archived.sessions if s.session_id == session_id]
        assert len(matching) == 1
        assert matching[0].archived is True

        include_archived = await agent.list_sessions(
            cwd=str(tmp_path), archived="include"
        )
        assert any(s.session_id == session_id for s in include_archived.sessions)

        # Invalid archived filter and relative cwd fail with -32602.
        with pytest.raises(Exception) as bad_filter:
            await agent.list_sessions(archived="bogus")
        assert getattr(bad_filter.value, "code", None) == INVALID_PARAMS

        with pytest.raises(Exception) as rel_cwd:
            await agent.list_sessions(cwd="relative/path")
        assert getattr(rel_cwd.value, "code", None) == INVALID_PARAMS

        # Unarchive restores session to default list.
        await agent.unarchive_session(session_id)
        restored_list = await agent.list_sessions(cwd=str(tmp_path))
        assert any(s.session_id == session_id for s in restored_list.sessions)

        # Close is idempotent and transitions status from open -> saved.
        await agent.close_session(session_id)
        await agent.close_session(session_id)
        saved_status = await agent.session_status(session_id)
        assert saved_status.status == "saved"

        # Unknown sessions return -32002 with {"sessionId": ...}.
        for call in (
            agent.session_status("does-not-exist"),
            agent.archive_session("does-not-exist"),
            agent.unarchive_session("does-not-exist"),
            agent.set_session_title("does-not-exist", "Title"),
            agent.session_options(cwd=str(tmp_path), session_id="does-not-exist"),
        ):
            with pytest.raises(Exception) as err:
                await call
            assert getattr(err.value, "code", None) == RESOURCE_NOT_FOUND
            assert getattr(err.value, "data", None) == {"sessionId": "does-not-exist"}
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_session_options_emits_no_session_updates(
    tmp_path: Path, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(f"{MISTRAL_BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=httpx.Response(
            200,
            content=mistral_sse_payload("Saved.", None, finish_reason="stop"),
            headers={"Content-Type": "text/event-stream"},
        )
    )
    agent = _create_acp_agent()
    client = _client(agent)
    try:
        new_opts = await agent.session_options(cwd=str(tmp_path))
        assert new_opts.config_options
        assert new_opts.modes is not None
        assert client._session_updates == []

        created = await agent.new_session(cwd=str(tmp_path), mcp_servers=[])
        await agent.prompt(
            created.session_id, [TextContentBlock(type="text", text="persist")]
        )
        client._session_updates.clear()

        live_opts = await agent.session_options(
            cwd=str(tmp_path), session_id=created.session_id
        )
        assert live_opts.config_options
        assert client._session_updates == []

        await agent.close_session(created.session_id)
        client._session_updates.clear()

        saved_opts = await agent.session_options(
            cwd=str(tmp_path), session_id=created.session_id
        )
        assert saved_opts.config_options
        assert client._session_updates == []
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_system_prompt_and_initial_config_options(tmp_path: Path) -> None:
    agent = _create_acp_agent()
    client = _client(agent)
    try:
        # Unsupported systemPrompt mode rejected before opening session.
        with pytest.raises(Exception) as bad_mode:
            await agent.new_session(
                cwd=str(tmp_path),
                mcp_servers=[],
                system_prompt=SystemPrompt(
                    mode="prepend",
                    content=[TextContentBlock(type="text", text="hello")],
                ),
            )
        assert getattr(bad_mode.value, "code", None) == INVALID_PARAMS
        assert agent.sessions == {}

        # Non-text systemPrompt content block rejected before opening session.
        with pytest.raises(Exception) as bad_block:
            await agent.new_session(
                cwd=str(tmp_path),
                mcp_servers=[],
                system_prompt=SystemPrompt(
                    mode="append",
                    content=[
                        ImageContentBlock(
                            type="image", data="AA==", mime_type="image/png"
                        )
                    ],
                ),
            )
        assert getattr(bad_block.value, "code", None) == INVALID_PARAMS
        assert agent.sessions == {}

        # Duplicate initial configOptions rejected before opening session.
        with pytest.raises(Exception) as dup_opt:
            await agent.new_session(
                cwd=str(tmp_path),
                mcp_servers=[],
                config_options=[
                    InitialSessionConfigOption2(config_id="mode", value="auto_approve"),
                    InitialSessionConfigOption2(config_id="mode", value="default"),
                ],
            )
        assert getattr(dup_opt.value, "code", None) == INVALID_PARAMS
        assert agent.sessions == {}

        # Valid systemPrompt + initial configOptions applied silently (no config_option_update).
        created = await agent.new_session(
            cwd=str(tmp_path),
            mcp_servers=[],
            system_prompt=SystemPrompt(
                mode="override",
                content=[TextContentBlock(type="text", text="Be brief.")],
            ),
            config_options=[
                InitialSessionConfigOption2(config_id="mode", value="auto-approve"),
                InitialSessionConfigOption2(config_id="unknown-opt", value="ignored"),
            ],
        )
        assert created.config_options is not None
        mode_opt = next(
            opt
            for opt in created.config_options
            if isinstance(opt, SessionConfigOptionSelect) and opt.id == "mode"
        )
        assert mode_opt.current_value == "auto-approve"
        assert not any(
            isinstance(note.update, ConfigOptionUpdate)
            for note in client._session_updates
        )
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_set_session_mode_rejects_unknown_and_ignores_plan(
    tmp_path: Path,
) -> None:
    agent = _create_acp_agent()
    try:
        created = await agent.new_session(cwd=str(tmp_path), mcp_servers=[])
        assert await agent.set_session_mode(created.session_id, "plan") is None
        with pytest.raises(Exception) as err:
            await agent.set_session_mode(created.session_id, "no-such-mode")
        assert getattr(err.value, "code", None) == INVALID_PARAMS
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_fork_cursors_and_capability_gating(
    tmp_path: Path, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(f"{MISTRAL_BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        side_effect=lambda _request: httpx.Response(
            200,
            content=mistral_sse_payload("Done.", None, finish_reason="stop"),
            headers={"Content-Type": "text/event-stream"},
        )
    )
    agent = _create_acp_agent()
    client = _client(agent)
    try:
        # Without cursors capability advertised, no cursor_update is emitted.
        agent.client_capabilities = ClientCapabilities()
        created = await agent.new_session(cwd=str(tmp_path), mcp_servers=[])
        await agent.prompt(
            created.session_id, [TextContentBlock(type="text", text="turn 1")]
        )
        assert not any(
            isinstance(note.update, SessionUpdateCursorUpdate)
            for note in client._session_updates
        )
        assert not any(
            isinstance(note.update, SessionUpdateNotice)
            for note in client._session_updates
        )

        # With cursors capability advertised, cursor_update is emitted and fork works.
        client._session_updates.clear()
        agent.client_capabilities = ClientCapabilities(
            session=ClientSessionCapabilities(cursors=SessionCursorsCapabilities())
        )
        await agent.prompt(
            created.session_id, [TextContentBlock(type="text", text="turn 2")]
        )
        cursor_updates = [
            note.update
            for note in client._session_updates
            if isinstance(note.update, SessionUpdateCursorUpdate)
        ]
        assert len(cursor_updates) == 1
        cursor_id = cursor_updates[0].cursor_id
        assert cursor_updates[0].capabilities is not None
        assert cursor_updates[0].capabilities.fork is not None

        # Unissued cursor rejected with -32602.
        with pytest.raises(Exception) as bad_cursor:
            await agent.fork_session(
                cwd=str(tmp_path),
                session_id=created.session_id,
                cursor_id="not-a-real-cursor",
            )
        assert getattr(bad_cursor.value, "code", None) == INVALID_PARAMS

        # Issued cursor succeeds and forks cleanly.
        forked = await agent.fork_session(
            cwd=str(tmp_path), session_id=created.session_id, cursor_id=cursor_id
        )
        assert forked.session_id != created.session_id
    finally:
        await agent.close()


def test_raw_initial_boolean_config_option_rejects_string_value() -> None:
    from vibe.acp.agent import _validate_raw_initial_config_options

    with pytest.raises(Exception) as err:
        _validate_raw_initial_config_options(
            "session/new",
            {
                "cwd": "/tmp",
                "mcpServers": [],
                "configOptions": [{"configId": "x", "type": "boolean", "value": "x"}],
            },
        )
    assert getattr(err.value, "code", None) == INVALID_PARAMS

    _validate_raw_initial_config_options(
        "session/new",
        {
            "cwd": "/tmp",
            "mcpServers": [],
            "configOptions": [{"configId": "x", "type": "boolean", "value": True}],
        },
    )


@pytest.mark.asyncio
async def test_explicit_title_suppresses_stale_auto_title_updates(
    tmp_path: Path,
) -> None:
    from vibe.app_server.events import SessionUpdated

    agent = _create_acp_agent()
    client = _client(agent)
    try:
        created = await agent.new_session(cwd=str(tmp_path), mcp_servers=[])
        await agent.set_session_title(created.session_id, "Pinned Title")
        client._session_updates.clear()

        session = agent.sessions[created.session_id]
        previous = session.app_server.state.session.model_copy(update={"title": None})
        auto_titled = previous.model_copy(update={"title": "Auto generated title"})
        await agent._forward_event(
            session, SessionUpdated(previous=previous, session=auto_titled, patch=[])
        )
        assert not any(
            isinstance(note.update, SessionInfoUpdate)
            for note in client._session_updates
        )
    finally:
        await agent.close()
