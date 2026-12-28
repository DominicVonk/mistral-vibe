from __future__ import annotations

from acp import PROTOCOL_VERSION
import pytest

from vibe.acp.agent import VibeAcpAgent
from vibe.core.config import ProviderConfig
from vibe.core.types import Backend
from vibe.setup.auth.onboarding_context import OnboardingContext


@pytest.mark.asyncio
async def test_initialize_advertises_http_and_stdio_mcp_servers_but_not_sse() -> None:
    async def context_loader() -> OnboardingContext:
        return OnboardingContext(
            provider=ProviderConfig(
                name="custom",
                api_base="https://custom.example/v1",
                api_key_env_var="CUSTOM_API_KEY",
                backend=Backend.GENERIC,
            )
        )

    agent = VibeAcpAgent(onboarding_context_loader=context_loader)

    response = await agent.initialize(protocol_version=PROTOCOL_VERSION)

    wire = response.model_dump(mode="json", by_alias=True)
    mcp_capabilities = wire["agentCapabilities"]["mcpCapabilities"]
    assert mcp_capabilities["http"] is True
    assert mcp_capabilities["sse"] is False


@pytest.mark.asyncio
async def test_initialize_advertises_logout() -> None:
    async def context_loader() -> OnboardingContext:
        return OnboardingContext(
            provider=ProviderConfig(
                name="custom",
                api_base="https://custom.example/v1",
                api_key_env_var="CUSTOM_API_KEY",
                backend=Backend.GENERIC,
            )
        )

    agent = VibeAcpAgent(onboarding_context_loader=context_loader)

    response = await agent.initialize(protocol_version=PROTOCOL_VERSION)

    wire = response.model_dump(mode="json", by_alias=True, exclude_none=True)
    assert wire["agentCapabilities"]["auth"]["logout"] == {}
    assert wire["agentCapabilities"]["auth"]["status"] == {}
    assert wire["agentCapabilities"]["quota"] == {}
    session_caps = wire["agentCapabilities"]["sessionCapabilities"]
    assert session_caps["additionalDirectories"] == {}
    assert session_caps["archive"] == {}
    assert session_caps["close"] == {}
    assert session_caps["delete"] == {}
    assert session_caps["fork"] == {}
    assert session_caps["list"] == {}
    assert session_caps["options"] == {}
    assert session_caps["resume"] == {}
    assert session_caps["status"] == {}
    assert session_caps["systemPrompt"] == {"mode": {"override": {}}}
    assert session_caps["title"] == {}


@pytest.mark.asyncio
async def test_initialize_exposes_terminal_auth_for_standard_client_capability() -> (
    None
):
    from acp.schema import AuthCapabilities, ClientCapabilities

    async def context_loader() -> OnboardingContext:
        return OnboardingContext(
            provider=ProviderConfig(
                name="custom",
                api_base="https://custom.example/v1",
                api_key_env_var="CUSTOM_API_KEY",
                backend=Backend.GENERIC,
            )
        )

    agent = VibeAcpAgent(onboarding_context_loader=context_loader)

    response = await agent.initialize(
        protocol_version=PROTOCOL_VERSION,
        client_capabilities=ClientCapabilities(auth=AuthCapabilities(terminal=True)),
    )

    assert response.auth_methods is not None
    assert any(method.id == "vibe-setup" for method in response.auth_methods)
