from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from acp.experimental.v2 import schema as v2
import pytest

from vibe.acp.agent import VibeAcpAgent, _ValidatingAgentProtocolRouter
from vibe.acp.exceptions import INVALID_PARAMS, INVALID_REQUEST
from vibe.acp.v2.agent import VibeAcpV2Agent

_UNSUPPORTED_PROTOCOL_VERSION = -32022


async def _open_router_pair(
    v1_agent: VibeAcpAgent, v2_factory: Any
) -> tuple[
    asyncio.StreamReader, asyncio.StreamWriter, asyncio.Task[None], asyncio.Server
]:
    router = _ValidatingAgentProtocolRouter(
        v1=lambda _conn: v1_agent, v2=v2_factory, use_unstable_protocol=True
    )
    server_task_holder: list[asyncio.Task[None]] = []
    ready = asyncio.Event()

    async def handle_client(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        conn = router.connect(writer, reader)
        task = asyncio.create_task(conn.listen())
        server_task_holder.append(task)
        ready.set()
        try:
            await task
        except asyncio.CancelledError:
            await conn.close()
            raise
        finally:
            writer.close()

    server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client_reader, client_writer = await asyncio.open_connection("127.0.0.1", port)
    await ready.wait()
    return client_reader, client_writer, server_task_holder[0], server


async def _rpc_call(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    req_id: int,
    method: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        message["params"] = params
    writer.write((json.dumps(message) + "\n").encode("utf-8"))
    await writer.drain()
    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=5.0)
        assert line, "Connection closed before response arrived"
        parsed = json.loads(line.decode("utf-8"))
        if parsed.get("id") == req_id:
            return parsed


async def _close_pair(
    writer: asyncio.StreamWriter,
    server_task: asyncio.Task[None],
    server: asyncio.Server,
    v1_agent: VibeAcpAgent,
    v2_agents: list[VibeAcpV2Agent],
) -> None:
    writer.close()
    await writer.wait_closed()
    server_task.cancel()
    await asyncio.gather(server_task, return_exceptions=True)
    server.close()
    await server.wait_closed()
    await v1_agent.close()
    for v2_agent in v2_agents:
        await v2_agent.close()


@pytest.mark.asyncio
async def test_negotiates_v1_without_creating_v2_agent() -> None:
    v1_agent = VibeAcpAgent()
    v2_agents: list[VibeAcpV2Agent] = []

    def make_v2(_conn: Any) -> VibeAcpV2Agent:
        created = VibeAcpV2Agent()
        v2_agents.append(created)
        return created

    reader, writer, server_task, server = await _open_router_pair(v1_agent, make_v2)
    try:
        reply = await _rpc_call(
            reader,
            writer,
            1,
            "initialize",
            {
                "protocolVersion": 1,
                "clientInfo": {"name": "test-v1", "version": "1.0.0"},
                "clientCapabilities": {},
            },
        )
        assert reply["result"]["protocolVersion"] == 1
        assert reply["result"]["agentCapabilities"]["loadSession"] is True
        assert v2_agents == []
    finally:
        await _close_pair(writer, server_task, server, v1_agent, v2_agents)


@pytest.mark.asyncio
async def test_negotiates_v2_and_clamps_future_versions() -> None:
    v1_agent = VibeAcpAgent()
    v2_agents: list[VibeAcpV2Agent] = []

    def make_v2(_conn: Any) -> VibeAcpV2Agent:
        created = VibeAcpV2Agent()
        v2_agents.append(created)
        return created

    reader, writer, server_task, server = await _open_router_pair(v1_agent, make_v2)
    try:
        reply = await _rpc_call(
            reader,
            writer,
            1,
            "initialize",
            {
                "protocolVersion": 65535,
                "info": {"name": "test-v2", "version": "2.0.0"},
                "capabilities": {},
            },
        )
        assert reply["result"]["protocolVersion"] == 2
        assert reply["result"]["info"]["name"] == "@mistralai/mistral-vibe"
        assert "session" in reply["result"]["capabilities"]
        assert len(v2_agents) == 1
    finally:
        await _close_pair(writer, server_task, server, v1_agent, v2_agents)


@pytest.mark.asyncio
async def test_rejects_unsupported_protocol_version_and_pre_init_requests() -> None:
    v1_agent = VibeAcpAgent()
    v2_agents: list[VibeAcpV2Agent] = []

    def make_v2(_conn: Any) -> VibeAcpV2Agent:
        created = VibeAcpV2Agent()
        v2_agents.append(created)
        return created

    reader, writer, server_task, server = await _open_router_pair(v1_agent, make_v2)
    try:
        pre_init = await _rpc_call(reader, writer, 1, "session/list", {})
        assert pre_init["error"]["code"] == INVALID_REQUEST

        too_old = await _rpc_call(
            reader,
            writer,
            2,
            "initialize",
            {"protocolVersion": 0, "info": {"name": "old", "version": "0.1.0"}},
        )
        assert too_old["error"]["code"] == _UNSUPPORTED_PROTOCOL_VERSION
        assert too_old["error"]["data"] == {"requested": 0, "supported": [1, 2]}
    finally:
        await _close_pair(writer, server_task, server, v1_agent, v2_agents)


@pytest.mark.asyncio
async def test_downgrade_allowed_before_requests_and_upgrade_or_reinit_rejected() -> (
    None
):
    v1_agent = VibeAcpAgent()
    v2_agents: list[VibeAcpV2Agent] = []

    def make_v2(_conn: Any) -> VibeAcpV2Agent:
        created = VibeAcpV2Agent()
        v2_agents.append(created)
        return created

    reader, writer, server_task, server = await _open_router_pair(v1_agent, make_v2)
    try:
        v2_init = await _rpc_call(
            reader,
            writer,
            1,
            "initialize",
            {"protocolVersion": 2, "info": {"name": "client", "version": "1.0.0"}},
        )
        assert v2_init["result"]["protocolVersion"] == 2

        v1_downgrade = await _rpc_call(
            reader,
            writer,
            2,
            "initialize",
            {
                "protocolVersion": 1,
                "clientInfo": {"name": "client", "version": "1.0.0"},
            },
        )
        assert v1_downgrade["result"]["protocolVersion"] == 1

        upgrade_attempt = await _rpc_call(
            reader,
            writer,
            3,
            "initialize",
            {"protocolVersion": 2, "info": {"name": "client", "version": "1.0.0"}},
        )
        assert upgrade_attempt["error"]["code"] == INVALID_REQUEST

        await _rpc_call(reader, writer, 4, "auth/status", {})
        after_lock = await _rpc_call(
            reader,
            writer,
            5,
            "initialize",
            {
                "protocolVersion": 1,
                "clientInfo": {"name": "client", "version": "1.0.0"},
            },
        )
        assert after_lock["error"]["code"] == INVALID_REQUEST
    finally:
        await _close_pair(writer, server_task, server, v1_agent, v2_agents)


@pytest.mark.asyncio
async def test_v2_raw_param_validation_rejects_missing_discriminators(
    tmp_path: Path,
) -> None:
    v1_agent = VibeAcpAgent()
    v2_agents: list[VibeAcpV2Agent] = []

    def make_v2(_conn: Any) -> VibeAcpV2Agent:
        created = VibeAcpV2Agent()
        v2_agents.append(created)
        return created

    reader, writer, server_task, server = await _open_router_pair(v1_agent, make_v2)
    try:
        init = await _rpc_call(
            reader,
            writer,
            1,
            "initialize",
            {"protocolVersion": 2, "info": {"name": "validator", "version": "1.0.0"}},
        )
        assert init["result"]["protocolVersion"] == 2

        bad_config = await _rpc_call(
            reader,
            writer,
            2,
            "session/new",
            {
                "cwd": str(tmp_path),
                "configOptions": [{"configId": "mode", "value": "default"}],
            },
        )
        assert bad_config["error"]["code"] == INVALID_PARAMS

        bad_bool = await _rpc_call(
            reader,
            writer,
            3,
            "session/new",
            {
                "cwd": str(tmp_path),
                "configOptions": [
                    {"configId": "flag", "type": "boolean", "value": "true"}
                ],
            },
        )
        assert bad_bool["error"]["code"] == INVALID_PARAMS

        bad_mcp = await _rpc_call(
            reader,
            writer,
            4,
            "session/new",
            {
                "cwd": str(tmp_path),
                "mcpServers": [{"name": "srv", "command": "/bin/echo", "args": []}],
            },
        )
        assert bad_mcp["error"]["code"] == INVALID_PARAMS

        bad_replay = await _rpc_call(
            reader,
            writer,
            5,
            "session/resume",
            {"sessionId": "nonexistent", "cwd": str(tmp_path), "replayFrom": {}},
        )
        assert bad_replay["error"]["code"] == INVALID_PARAMS

        bad_set_cfg = await _rpc_call(
            reader,
            writer,
            6,
            "session/set_config_option",
            {"sessionId": "nonexistent", "configId": "mode", "value": "default"},
        )
        assert bad_set_cfg["error"]["code"] == INVALID_PARAMS

        bad_prompt_block = await _rpc_call(
            reader,
            writer,
            7,
            "session/prompt",
            {"sessionId": "nonexistent", "prompt": [{"text": "missing type"}]},
        )
        assert bad_prompt_block["error"]["code"] == INVALID_PARAMS

        writer.write(
            (
                json.dumps({
                    "jsonrpc": "2.0",
                    "id": None,
                    "method": "_tck/null_id",
                    "params": {},
                })
                + "\n"
            ).encode("utf-8")
        )
        await writer.drain()
        null_id_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
        null_id_reply = json.loads(null_id_line.decode("utf-8"))
        assert null_id_reply["id"] is None
        assert null_id_reply["error"]["code"] == INVALID_REQUEST

        assert isinstance(v2.TextContentBlock(text="ok"), v2.TextContentBlock)
    finally:
        await _close_pair(writer, server_task, server, v1_agent, v2_agents)
