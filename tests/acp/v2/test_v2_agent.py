from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

from acp import RequestError
from acp.experimental.v2 import AgentSideConnection, schema as v2
import httpx
import pytest
import respx

from tests.constants import CHAT_COMPLETIONS_PATH, MISTRAL_BASE_URL
from tests.stubs.mistral_responses import mistral_sse_payload
from vibe.acp.exceptions import INVALID_PARAMS, RESOURCE_NOT_FOUND
from vibe.acp.v2.agent import VibeAcpV2Agent
from vibe.acp.v2.idempotency import PromptIdempotencyStore
from vibe.app_server.models import (
    AccountBudgetView,
    AccountBudgetWindowView,
    AccountStatus,
    AccountView,
)

_REQUEST_CANCELLED = -32800


class _FakeV2Client:
    def __init__(self) -> None:
        self.updates: list[tuple[str, v2.SessionUpdate]] = []
        self.auth_status_updates: list[tuple[str, list[v2.AuthAccount] | None]] = []
        self.quota_status_updates: list[list[v2.QuotaPool]] = []
        self._update_event = asyncio.Event()

    async def session_update(
        self, session_id: str, update: v2.SessionUpdate, **kwargs: Any
    ) -> None:
        del kwargs
        self.updates.append((session_id, update))
        self._update_event.set()

    async def auth_status_update(
        self, state: str, accounts: list[v2.AuthAccount] | None = None, **kwargs: Any
    ) -> None:
        del kwargs
        self.auth_status_updates.append((state, accounts))

    async def quota_status_update(
        self, pools: list[v2.QuotaPool], **kwargs: Any
    ) -> None:
        del kwargs
        self.quota_status_updates.append(pools)

    async def request_permission(
        self,
        session_id: str,
        title: str,
        options: list[v2.PermissionOption],
        description: str | None = None,
        subject: Any = None,
        **kwargs: Any,
    ) -> v2.RequestPermissionResponse:
        del session_id, title, description, subject, kwargs
        return v2.RequestPermissionResponse(
            outcome=v2.SelectedPermissionOutcomeVariant(option_id=options[0].option_id)
        )

    async def create_elicitation(
        self, message: str, mode: str, **kwargs: Any
    ) -> v2.CancelElicitationResponse:
        del message, mode, kwargs
        return v2.CancelElicitationResponse()

    async def wait_for_idle(
        self, session_id: str, *, start_index: int = 0, timeout: float = 10.0
    ) -> v2.IdleSessionStateUpdate:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            for sid, update in self.updates[start_index:]:
                if sid == session_id and isinstance(update, v2.IdleSessionStateUpdate):
                    return update
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for idle update on {session_id}")
            self._update_event.clear()
            await asyncio.wait_for(self._update_event.wait(), timeout=remaining)


def _create_v2_agent(
    *, idempotency_store: PromptIdempotencyStore | None = None
) -> tuple[VibeAcpV2Agent, _FakeV2Client]:
    agent = VibeAcpV2Agent(idempotency_store=idempotency_store)
    client = _FakeV2Client()
    agent.on_connect(cast(AgentSideConnection, client))
    return agent, client


@pytest.mark.asyncio
async def test_initialize_gates_terminal_auth_and_skill_commands(
    tmp_path: Path,
) -> None:
    agent, _ = _create_v2_agent()
    try:
        without_terminal = await agent.initialize(
            protocol_version=2,
            info=v2.Implementation(name="minimal-client", version="1.0.0"),
            capabilities=v2.ClientCapabilities(),
        )
        assert without_terminal.protocol_version == 2
        assert without_terminal.auth_methods is not None
        assert not any(
            isinstance(m, v2.TerminalAuthMethod) for m in without_terminal.auth_methods
        )

        with_terminal = await agent.initialize(
            protocol_version=2,
            info=v2.Implementation(name="full-client", version="1.0.0"),
            capabilities=v2.ClientCapabilities(
                auth=v2.ClientAuthCapabilities(terminal=v2.TerminalAuthCapabilities()),
                session=v2.ClientSessionCapabilities(
                    commands=v2.CommandsCapabilities(
                        skill=v2.CommandsSkillCapabilities()
                    ),
                    rewind=v2.SessionRewindCapabilities(),
                ),
            ),
        )
        assert with_terminal.auth_methods is not None
        terminal_methods = [
            m
            for m in with_terminal.auth_methods
            if isinstance(m, v2.TerminalAuthMethod)
        ]
        assert len(terminal_methods) == 1
        assert terminal_methods[0].method_id == "vibe-setup"
        assert isinstance(terminal_methods[0].args, list)
        assert terminal_methods[0].env == []

        created = await agent.new_session(cwd=str(tmp_path))
        assert created.available_commands is not None
        assert any(isinstance(c, v2.SlashCommand) for c in created.available_commands)
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_prompt_lifecycle_and_persistent_idempotency(
    tmp_path: Path, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(f"{MISTRAL_BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=httpx.Response(
            200,
            content=mistral_sse_payload("Hello from v2.", None, finish_reason="stop"),
            headers={"Content-Type": "text/event-stream"},
        )
    )
    store_path = tmp_path / "idempotency.json"
    agent, client = _create_v2_agent(
        idempotency_store=PromptIdempotencyStore(path=store_path)
    )
    try:
        await agent.initialize(
            protocol_version=2,
            info=v2.Implementation(name="test", version="1.0.0"),
            capabilities=v2.ClientCapabilities(),
        )
        created = await agent.new_session(cwd=str(tmp_path))
        sid = created.session_id

        # Unknown skill block is rejected with -32602 and does not consume key.
        with pytest.raises(RequestError) as bad_skill:
            await agent.prompt(
                sid,
                [v2.SkillContentBlock(name="nonexistent-skill-xyz")],
                idempotency_key="key-1",
            )
        assert bad_skill.value.code == INVALID_PARAMS

        prompt_blocks: list[v2.ContentBlock] = [v2.TextContentBlock(text="Say hello")]
        first = await agent.prompt(sid, prompt_blocks, idempotency_key="key-1")
        idle = await client.wait_for_idle(sid)
        assert idle.stop_reason == "end_turn"
        assert route.call_count == 1

        updates_for_sid = [u for s, u in client.updates if s == sid]
        assert any(
            isinstance(u, v2.UserMessageUpdate) and u.message_id == first.message_id
            for u in updates_for_sid
        )
        assert any(isinstance(u, v2.RunningSessionStateUpdate) for u in updates_for_sid)
        assert any(
            isinstance(u, v2.SessionCursorUpdate)
            and u.capabilities is not None
            and u.capabilities.fork is not None
            for u in updates_for_sid
        )
        # Rewind capability was not advertised so no rewind cursor was sent.
        assert not any(
            isinstance(u, v2.SessionCursorUpdate)
            and u.capabilities is not None
            and u.capabilities.rewind is not None
            for u in updates_for_sid
        )

        # Same key + same payload deduplicates without a second model call.
        dup = await agent.prompt(sid, prompt_blocks, idempotency_key="key-1")
        assert dup.message_id == first.message_id
        assert route.call_count == 1

        # Same key + different payload fails with -32602.
        with pytest.raises(RequestError) as conflict:
            await agent.prompt(
                sid,
                [v2.TextContentBlock(text="Different prompt")],
                idempotency_key="key-1",
            )
        assert conflict.value.code == INVALID_PARAMS

        # Same key on another session creates a distinct message.
        second_session = await agent.new_session(cwd=str(tmp_path))
        other = await agent.prompt(
            second_session.session_id, prompt_blocks, idempotency_key="key-1"
        )
        await client.wait_for_idle(second_session.session_id)
        assert other.message_id != first.message_id
        assert route.call_count == 2
    finally:
        await agent.close()

    # Persisted idempotency survives across a new agent instance.
    reloaded = PromptIdempotencyStore(path=store_path)
    hit = reloaded.lookup(sid, "key-1")
    assert hit is not None
    assert hit[1] == first.message_id


@pytest.mark.asyncio
async def test_held_prompt_cancel_and_prompt_after_cancel(
    tmp_path: Path, respx_mock: respx.MockRouter
) -> None:
    first_turn_started = asyncio.Event()
    release_first_turn = asyncio.Event()
    call_count = 0

    class _SlowFirstStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            first_turn_started.set()
            yield b'data: {"id":"1","choices":[{"index":0,"delta":{"role":"assistant","content":"working..."}}]}\n\n'
            await release_first_turn.wait()

        async def aclose(self) -> None:
            release_first_turn.set()

    def responder(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(
                200,
                stream=_SlowFirstStream(),
                headers={"Content-Type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            content=mistral_sse_payload("Recovered.", None, finish_reason="stop"),
            headers={"Content-Type": "text/event-stream"},
        )

    respx_mock.post(f"{MISTRAL_BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        side_effect=responder
    )
    agent, client = _create_v2_agent()
    try:
        await agent.initialize(
            protocol_version=2,
            info=v2.Implementation(name="cancel-client", version="1.0.0"),
        )
        created = await agent.new_session(cwd=str(tmp_path))
        sid = created.session_id

        await agent.prompt(sid, [v2.TextContentBlock(text="long turn")])
        await asyncio.wait_for(first_turn_started.wait(), timeout=5.0)

        held_task = asyncio.create_task(
            agent.prompt(
                sid,
                [v2.TextContentBlock(text="queued while busy")],
                idempotency_key="held-key",
            )
        )
        await asyncio.sleep(0.05)

        await agent.cancel_session(sid)

        with pytest.raises(RequestError) as held_err:
            await held_task
        assert held_err.value.code == _REQUEST_CANCELLED

        first_idle = await client.wait_for_idle(sid)
        assert first_idle.stop_reason == "cancelled"

        # Key from cancelled held prompt was NOT consumed, so it can be reused.
        after_index = len(client.updates)
        recovered = await agent.prompt(
            sid, [v2.TextContentBlock(text="after cancel")], idempotency_key="held-key"
        )
        assert recovered.message_id
        second_idle = await client.wait_for_idle(sid, start_index=after_index)
        assert second_idle.stop_reason == "end_turn"
    finally:
        release_first_turn.set()
        await agent.close()


@pytest.mark.asyncio
async def test_resume_replay_complete_and_session_info_and_state_order(
    tmp_path: Path, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(f"{MISTRAL_BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=httpx.Response(
            200,
            content=mistral_sse_payload("Remembered.", None, finish_reason="stop"),
            headers={"Content-Type": "text/event-stream"},
        )
    )
    agent, client = _create_v2_agent()
    try:
        await agent.initialize(
            protocol_version=2,
            info=v2.Implementation(name="resume-client", version="1.0.0"),
        )
        # Empty session replayFrom=start emits replay_complete first.
        empty = await agent.new_session(cwd=str(tmp_path))
        start_idx = len(client.updates)
        await agent.resume_session(
            empty.session_id, cwd=str(tmp_path), replay_from=v2.ReplayFromStartVariant()
        )
        empty_updates = [
            u for sid, u in client.updates[start_idx:] if sid == empty.session_id
        ]
        assert isinstance(empty_updates[0], v2.SessionReplayComplete)
        assert any(isinstance(u, v2.SessionInfoUpdate) for u in empty_updates[1:])
        assert isinstance(empty_updates[-1], v2.IdleSessionStateUpdate)

        # Populated session replays history before replay_complete, then info + state.
        await agent.prompt(empty.session_id, [v2.TextContentBlock(text="persist me")])
        await client.wait_for_idle(empty.session_id)
        await agent.close_session(empty.session_id)

        saved_status = await agent.session_status(empty.session_id)
        assert saved_status.status == "saved"
        assert saved_status.state is None

        resume_idx = len(client.updates)
        resumed = await agent.resume_session(
            empty.session_id, cwd=str(tmp_path), replay_from=v2.ReplayFromStartVariant()
        )
        assert resumed.config_options
        assert resumed.available_commands
        replay_updates = [
            u for sid, u in client.updates[resume_idx:] if sid == empty.session_id
        ]
        replay_complete_positions = [
            i
            for i, u in enumerate(replay_updates)
            if isinstance(u, v2.SessionReplayComplete)
        ]
        assert len(replay_complete_positions) == 1
        rc_idx = replay_complete_positions[0]
        assert any(isinstance(u, v2.UserMessageUpdate) for u in replay_updates[:rc_idx])
        assert any(
            isinstance(u, v2.SessionInfoUpdate) for u in replay_updates[rc_idx + 1 :]
        )
        assert isinstance(replay_updates[-1], v2.IdleSessionStateUpdate)

        with pytest.raises(RequestError) as bad_replay:
            await agent.resume_session(
                empty.session_id,
                cwd=str(tmp_path),
                replay_from=v2.OtherReplayFrom(type="_unknown"),
            )
        assert bad_replay.value.code == INVALID_PARAMS
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_rewind_cursors_fork_restrictions_and_repeat_rewind_rejected(
    tmp_path: Path, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(f"{MISTRAL_BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=httpx.Response(
            200,
            content=mistral_sse_payload("Done.", None, finish_reason="stop"),
            headers={"Content-Type": "text/event-stream"},
        )
    )
    agent, client = _create_v2_agent()
    try:
        await agent.initialize(
            protocol_version=2,
            info=v2.Implementation(name="rewind-client", version="1.0.0"),
            capabilities=v2.ClientCapabilities(
                session=v2.ClientSessionCapabilities(
                    rewind=v2.SessionRewindCapabilities()
                )
            ),
        )
        created = await agent.new_session(cwd=str(tmp_path))
        sid = created.session_id

        turn1 = await agent.prompt(sid, [v2.TextContentBlock(text="Turn 1")])
        await client.wait_for_idle(sid)
        turn2_start = len(client.updates)
        turn2 = await agent.prompt(sid, [v2.TextContentBlock(text="Turn 2")])
        await client.wait_for_idle(sid, start_index=turn2_start)

        rewind_cursor_id = f"rewind:{turn2.message_id}"
        fork_cursor_id = f"turn:{turn1.message_id}"

        # Fork at rewind-only cursor must fail with -32602.
        with pytest.raises(RequestError) as fork_at_rewind:
            await agent.fork_session(sid, cwd=str(tmp_path), cursor_id=rewind_cursor_id)
        assert fork_at_rewind.value.code == INVALID_PARAMS

        # Rewind at fork-only cursor or unissued cursor must fail with -32602.
        with pytest.raises(RequestError) as rewind_at_fork:
            await agent.rewind_session(sid, cursor_id=fork_cursor_id)
        assert rewind_at_fork.value.code == INVALID_PARAMS

        with pytest.raises(RequestError) as rewind_unissued:
            await agent.rewind_session(sid, cursor_id="rewind:does-not-exist")
        assert rewind_unissued.value.code == INVALID_PARAMS

        # Fork at fork cursor succeeds and creates a new session.
        forked = await agent.fork_session(
            sid, cwd=str(tmp_path), cursor_id=fork_cursor_id
        )
        assert forked.session_id != sid

        # Rewind at valid rewind cursor emits session_rewound before returning.
        before_rewind = len(client.updates)
        await agent.rewind_session(sid, cursor_id=rewind_cursor_id)
        rewind_updates = [u for s, u in client.updates[before_rewind:] if s == sid]
        assert any(
            isinstance(u, v2.SessionRewoundUpdate) and u.cursor_id == rewind_cursor_id
            for u in rewind_updates
        )

        # Repeating rewind at the invalidated cursor fails with -32602.
        with pytest.raises(RequestError) as repeat_rewind:
            await agent.rewind_session(sid, cursor_id=rewind_cursor_id)
        assert repeat_rewind.value.code == INVALID_PARAMS
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_config_options_title_archive_delete_auth_quota_and_mcp(
    monkeypatch: pytest.MonkeyPatch,
    config_dir: Path,
    tmp_path: Path,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    (config_dir / ".env").write_text("MISTRAL_API_KEY=test-key\n", encoding="utf-8")
    respx_mock.post(f"{MISTRAL_BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=httpx.Response(
            200,
            content=mistral_sse_payload("Saved.", None, finish_reason="stop"),
            headers={"Content-Type": "text/event-stream"},
        )
    )
    agent, client = _create_v2_agent()
    try:
        await agent.initialize(
            protocol_version=2,
            info=v2.Implementation(name="full-client", version="1.0.0"),
        )
        # Unadvertised auth/login method fails with -32602.
        with pytest.raises(RequestError) as bad_login:
            await agent.login("_unadvertised")
        assert bad_login.value.code == INVALID_PARAMS

        # MCP validation rejects relative stdio command, duplicates, and ACP transport.
        with pytest.raises(RequestError) as rel_mcp:
            await agent.new_session(
                cwd=str(tmp_path),
                mcp_servers=[
                    v2.StdioMcpServer(
                        name="s1", command="relative-cmd", args=[], env=[]
                    )
                ],
            )
        assert rel_mcp.value.code == INVALID_PARAMS

        with pytest.raises(RequestError) as dup_mcp:
            await agent.new_session(
                cwd=str(tmp_path),
                mcp_servers=[
                    v2.StdioMcpServer(name="dup", command="/bin/echo", args=[], env=[]),
                    v2.StdioMcpServer(name="dup", command="/bin/echo", args=[], env=[]),
                ],
            )
        assert dup_mcp.value.code == INVALID_PARAMS

        created = await agent.new_session(cwd=str(tmp_path))
        sid = created.session_id
        await agent.prompt(sid, [v2.TextContentBlock(text="hello")])
        await client.wait_for_idle(sid)

        # session/set_config_option emits config_option_update before returning.
        mode_opt = next(
            o
            for o in (created.config_options or [])
            if isinstance(o, v2.SelectSessionConfigOption) and o.config_id == "mode"
        )
        other_mode = next(
            choice.value
            for choice in mode_opt.options
            if isinstance(choice, v2.SessionConfigSelectOption)
            and choice.value != mode_opt.current_value
        )
        before_cfg = len(client.updates)
        updated_cfg = await agent.set_config_option("mode", sid, other_mode, type="id")
        assert any(
            isinstance(u, v2.ConfigOptionUpdate)
            for s, u in client.updates[before_cfg:]
            if s == sid
        )
        assert any(
            isinstance(o, v2.SelectSessionConfigOption)
            and o.config_id == "mode"
            and o.current_value == other_mode
            for o in updated_cfg.config_options
        )

        # Quota reads from open session account budget.
        state = agent.sessions[sid]
        state.session.app_server.resources.account.read = AsyncMock(
            return_value=AccountView(
                status=AccountStatus.READY,
                budget=AccountBudgetView(
                    usage_percentage=65.0,
                    reset_at="2026-01-01T00:00:00Z",
                    payg_enabled=False,
                    windows=[
                        AccountBudgetWindowView(
                            name="week",
                            usage_percentage=30.0,
                            resets_at="2026-01-01T00:00:00Z",
                        )
                    ],
                ),
            )
        )
        quota = await agent.quota_status()
        assert len(quota.pools) == 1
        assert quota.pools[0].meters[0].used_percent == 65.0

        # Title, options, status, archive/unarchive, delete.
        renamed = await agent.set_session_title(sid, "ACP v2 Session")
        assert renamed.title == "ACP v2 Session"

        opts = await agent.session_options(cwd=str(tmp_path), session_id=sid)
        assert opts.config_options
        assert opts.available_commands

        open_status = await agent.session_status(sid)
        assert open_status.status == "open"
        assert isinstance(open_status.state, v2.IdleState)

        await agent.archive_session(sid)
        only = await agent.list_sessions(cwd=str(tmp_path), archived="only")
        assert any(item.session_id == sid and item.archived for item in only.sessions)

        await agent.unarchive_session(sid)
        default_list = await agent.list_sessions(cwd=str(tmp_path))
        assert any(item.session_id == sid for item in default_list.sessions)

        await agent.delete_session(sid)
        with pytest.raises(RequestError) as gone:
            await agent.session_status(sid)
        assert gone.value.code == RESOURCE_NOT_FOUND

        # Auth status & idempotent logout.
        status_before = await agent.auth_status()
        assert status_before.state == "authenticated"
        await agent.logout()
        assert len(client.auth_status_updates) == 1
        assert client.auth_status_updates[0][0] == "unauthenticated"
        # Second logout when already unauthenticated is idempotent and emits no duplicate.
        await agent.logout()
        assert len(client.auth_status_updates) == 1
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_fork_empty_session_unknown_session_and_unknown_content_block(
    tmp_path: Path, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(f"{MISTRAL_BASE_URL}{CHAT_COMPLETIONS_PATH}").mock(
        return_value=httpx.Response(
            200,
            content=mistral_sse_payload("Fork reply.", None, finish_reason="stop"),
            headers={"Content-Type": "text/event-stream"},
        )
    )
    agent, client = _create_v2_agent()
    try:
        await agent.initialize(
            protocol_version=2,
            info=v2.Implementation(name="fork-client", version="1.0.0"),
        )
        created = await agent.new_session(cwd=str(tmp_path))
        source_id = created.session_id

        # Forking a freshly created empty session yields distinct promptable sessions.
        fork_a = await agent.fork_session(source_id, cwd=str(tmp_path))
        fork_b = await agent.fork_session(source_id, cwd=str(tmp_path), cursor_id=None)
        assert fork_a.session_id not in {source_id, fork_b.session_id}
        assert fork_b.session_id != source_id
        assert fork_a.config_options

        # Prompting the forked session immediately works and emits no token_usage update.
        before_idx = len(client.updates)
        reply = await agent.prompt(
            fork_a.session_id, [v2.TextContentBlock(text="hello from fork")]
        )
        assert reply.message_id
        idle = await client.wait_for_idle(fork_a.session_id, start_index=before_idx)
        assert idle.stop_reason == "end_turn"
        fork_updates = [
            u for s, u in client.updates[before_idx:] if s == fork_a.session_id
        ]
        assert not any(isinstance(u, v2.TokenUsageUpdate) for u in fork_updates)

        # Unknown underscore-prefixed session id returns -32002 with data.sessionId.
        unknown_id = "_tck_never_created_session"
        with pytest.raises(RequestError) as not_found:
            await agent.fork_session(unknown_id, cwd=str(tmp_path))
        assert not_found.value.code == RESOURCE_NOT_FOUND
        assert not_found.value.data == {"sessionId": unknown_id}

        # Unknown content block is rejected with -32602 without inserting or starting a turn.
        before_bad = len(client.updates)
        with pytest.raises(RequestError) as bad_block:
            await agent.prompt(
                source_id,
                [
                    v2.TextContentBlock(text="hi"),
                    v2.OtherContentBlock(type="_tck_unknown"),
                ],
            )
        assert bad_block.value.code == INVALID_PARAMS
        assert [u for s, u in client.updates[before_bad:] if s == source_id] == []
    finally:
        await agent.close()
