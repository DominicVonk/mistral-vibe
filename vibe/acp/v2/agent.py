from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import (
    AsyncGenerator,
    Callable,
    Coroutine,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import aclosing, contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial, wraps
import math
from pathlib import Path
import sys
import time
from types import CoroutineType
from typing import Any, Literal, cast, override
from uuid import uuid4

from acp import RequestError
from acp.experimental.v2 import (
    PROTOCOL_VERSION as V2_PROTOCOL_VERSION,
    Agent as AcpV2Agent,
    AgentSideConnection,
    schema as v2,
)
from pydantic import AnyUrl

from vibe import __version__
from vibe.acp.auth import (
    OIDC_POLL_SECONDS,
    AcpAuthController,
    AuthStatusReport,
    OnboardingContextLoader,
)
from vibe.acp.commands.registry import AcpCommand, AcpCommandKind, AcpCommandRegistry
from vibe.acp.exceptions import (
    INTERNAL_ERROR,
    ConfigurationError,
    InternalError,
    InvalidRequestError,
    NotImplementedMethodError,
    SessionEndedError,
    SessionNotFoundError,
    SessionOpenElsewhereError,
    TurnAlreadyRunningError,
    UnauthenticatedError,
    budget_denial_message,
    from_app_server_error,
    from_public_error,
    is_aborted_model_stream,
    is_disk_full,
    is_disk_read_only,
    is_network_failure,
    is_prompt_input_refusal,
    is_session_busy,
    is_usage_limit,
)
from vibe.acp.oidc_setup import AppServerOidcSetup, OidcSetupPort
from vibe.acp.session import AcpSession
from vibe.acp.utils import ToolOption, get_proxy_help_text
from vibe.acp.v2.idempotency import PromptIdempotencyStore, prompt_payload_hash
from vibe.acp.v2.updates import (
    V2AvailableCommand,
    V2ConfigOption,
    V2McpServer,
    V2ProjectedPrompt,
    V2ToolCallStatus,
    build_v2_fork_cursor_update,
    build_v2_rewind_cursor_update,
    epoch_ms_to_datetime,
    project_v2_mcp_servers,
    project_v2_prompt,
    v2_available_commands,
    v2_build_elicitation_schema,
    v2_config_options,
    v2_display_title,
    v2_elicit_user_answers,
    v2_entity_from_update,
    v2_is_valid_tool_option,
    v2_notice_update,
    v2_permission_options,
    v2_permission_tool_call,
    v2_quota_pools_from_account,
    v2_replay_session_updates,
    v2_session_info_update,
    v2_subagent_update_for_child,
    v2_updates_for_event,
)
from vibe.app_server._auth_context import OnboardingContextReader
from vibe.app_server.client import AppServerConnectionClosed
from vibe.app_server.events import (
    AppServerEvent,
    CallbackRequested,
    ChildSessionUpdated,
    HistoryEntryAdded,
    HistoryEntryUpdated,
    ServerWarning,
    SessionUpdated,
    StatsUpdated,
    TurnCompleted,
    TurnRetrying,
)
from vibe.app_server.host import AppServerHost
from vibe.app_server.local import (
    ClientDescriptor,
    LocalHarnessHost,
    LocalHarnessOptions,
    NewSessionIntent,
    ResumeSessionIntent,
)
from vibe.app_server.models import (
    AccountBudgetView,
    AccountPlanKind,
    AccountStatus,
    AccountView,
    ApprovalCallbackDetail,
    ApprovalCallbackOutput,
    ApprovalDecision,
    ApprovalDecisionType,
    ImageAttachment,
    MentionStats,
    PathGrantScope,
    PublicCallbackEntry,
    PublicChildSession,
    PublicEffectEntry,
    PublicHistoryEntry,
    PublicMessageEntry,
    PublicTurn,
    SubagentEffectDetail,
    TurnErrorCode,
    TurnStop,
    UserInputCallbackDetail,
    UserInputCallbackOutput,
    UserQuestionResult,
    turn_retryable,
    turn_stop,
)
from vibe.app_server.protocol import (
    INTEGRATIONS_UNAVAILABLE_WARNING,
    NOTHING_TO_RETRY_REASON,
    AppServerResponseError,
    CallbackKind,
    CallbackResultError,
    ClientCapabilities as AppServerClientCapabilities,
    ClientInfo,
    ProtocolError,
    ProtocolErrorCode,
    SessionOptions,
)
from vibe.app_server.session import AppServerSession, AppServerTurnError
from vibe.observability.logging import logger
from vibe.observability.sentry import capture_sentry_exception, set_sentry_tags
from vibe.setup.auth import AuthStateKind
from vibe.setup.auth.onboarding_context import OnboardingContext
from vibe.user_content import UserResource
from vibe.utils.data_retention import DATA_RETENTION_MESSAGE

type SessionStarter = Callable[
    [LocalHarnessOptions], Coroutine[Any, Any, AppServerSession]
]
type V2InitialConfigOption = (
    v2.InitialIdConfigOption
    | v2.InitialBooleanConfigOption
    | v2.OtherInitialConfigOption
)

_REQUEST_CANCELLED_CODE = -32800
_NON_INTERACTIVE_DISABLED_TOOLS: tuple[str, ...] = ("ask_user_question",)
_TERMINAL_TOOL_STATUS_RANK = 2
_RESET_AT_LOOKUP_TIMEOUT_SECONDS = 5.0
_INTERRUPT_ON_CANCEL_TIMEOUT_SECONDS = 5.0
_TURN_CONFLICT_ATTEMPTS = 3
_TURN_CONFLICT_BACKOFF_SECONDS = 0.05
_COMPACTION_RECHECK_SECONDS = 0.2
_TURN_KEEPALIVE_INTERVAL_SECONDS = 60.0
_FULL_ALLOWANCE_PERCENT = 100
_NOTHING_TO_RETRY_MESSAGE = "No failed or interrupted response to retry."
_USAGE_READ_FAILED_MESSAGE = "Couldn't read your Vibe plan usage. Try again later."

_TOOL_STATUS_RANK: dict[str, int] = {
    "pending": 0,
    "in_progress": 1,
    "completed": 2,
    "failed": 2,
    "cancelled": 2,
}


def _is_session_not_found_error(error: ProtocolError) -> bool:
    return error.code is ProtocolErrorCode.NOT_FOUND or (
        error.code is ProtocolErrorCode.INVALID_PARAMS
        and "invalid session id" in error.message.lower()
    )


@dataclass(frozen=True, slots=True)
class _TurnInput:
    text: str
    client_message_id: str
    auto_title: str | None = None
    images: list[ImageAttachment] = field(default_factory=list)
    resources: list[UserResource] = field(default_factory=list)
    mention_stats: MentionStats | None = None


@dataclass(frozen=True, slots=True)
class _PreparedTurn:
    message_id: str
    kind: Literal["act", "retry", "builtin"]
    start_turn: Callable[[], AsyncGenerator[AppServerEvent]] | None = None
    builtin_command: AcpCommand | None = None
    builtin_args: str = ""
    raw_text: str = ""


@dataclass
class _HeldPrompt:
    prompt: list[v2.ContentBlock]
    idempotency_key: str | None
    payload_hash: str | None
    future: asyncio.Future[v2.PromptResponse]
    waiters: int = 1


@dataclass
class _V2SessionState:
    session: AcpSession
    state_kind: Literal["idle", "running", "requires_action"] = "idle"
    last_stop_reason: str | None = None
    last_error: v2.Error | None = None
    active_turn_task: asyncio.Task[None] | None = None
    held_prompts: deque[_HeldPrompt] = field(default_factory=deque)
    turn_cancelled: bool = False
    pending_client_requests: set[asyncio.Task[Any]] = field(default_factory=set)
    pending_action_count: int = 0
    fork_cursors: dict[str, str] = field(default_factory=dict)
    rewind_cursors: dict[str, str] = field(default_factory=dict)
    cursor_order: list[tuple[str, str]] = field(default_factory=list)
    tool_call_names: dict[str, str] = field(default_factory=dict)
    tool_call_statuses: dict[str, V2ToolCallStatus] = field(default_factory=dict)
    has_prompt_suggestions: bool = False
    announced_children: set[str] = field(default_factory=set)
    announced_child_snapshots: dict[str, dict[str, Any]] = field(default_factory=dict)
    explicit_title: str | None = None
    reported_entities: set[tuple[str, str]] = field(default_factory=set)
    removed_entities: set[tuple[str, str]] = field(default_factory=set)
    last_turn_entity: tuple[str, str] | None = None
    last_reported_config_options: list[dict[str, Any]] | None = None
    initializing: bool = True
    last_update_at: float = field(default_factory=time.monotonic)
    closing: bool = False

    @property
    def id(self) -> str:
        return self.session.id

    def reset_turn_entity_tracking(self) -> None:
        self.last_turn_entity = None

    def reset_replay_tracking(self) -> None:
        self.reported_entities.clear()
        self.removed_entities.clear()
        self.last_turn_entity = None
        self.fork_cursors.clear()
        self.rewind_cursors.clear()
        self.cursor_order.clear()
        self.tool_call_names.clear()
        self.tool_call_statuses.clear()

    def record_emitted_entity(self, entity: tuple[str, str] | None) -> None:
        if entity is None or entity in self.reported_entities:
            return
        self.reported_entities.add(entity)
        self.removed_entities.discard(entity)
        self.last_turn_entity = entity

    def invalidate_from_entry(
        self, entry_id: str, surviving_history: Sequence[PublicHistoryEntry]
    ) -> None:
        cut_index = next(
            (
                index
                for index, (owner_id, _cursor_id) in enumerate(self.cursor_order)
                if owner_id == entry_id
            ),
            None,
        )
        if cut_index is not None:
            for _owner_id, cursor_id in self.cursor_order[cut_index:]:
                self.fork_cursors.pop(cursor_id, None)
                self.rewind_cursors.pop(cursor_id, None)
            del self.cursor_order[cut_index:]
        else:
            self.rewind_cursors.pop(f"rewind:{entry_id}", None)
            self.fork_cursors.pop(f"turn:{entry_id}", None)

        surviving_ids = {entry.id for entry in surviving_history}
        removed = {
            entity
            for entity in self.reported_entities
            if entity[1] not in surviving_ids
        }
        self.removed_entities.update(removed)
        self.reported_entities.difference_update(removed)
        if self.last_turn_entity in removed:
            self.last_turn_entity = None


def _require_session_id(session_id: str) -> None:
    if not isinstance(session_id, str) or not session_id.strip():
        raise InvalidRequestError("sessionId must be a non-empty string")


def _require_absolute_path(path: str, label: str) -> Path:
    parsed = Path(path)
    if not parsed.is_absolute():
        raise InvalidRequestError(f"{label} must be an absolute path: {path!r}")
    return parsed


def _validate_additional_directories(directories: list[str] | None) -> list[str]:
    if not directories:
        return []
    return [
        str(_require_absolute_path(directory, "additionalDirectories entry"))
        for directory in directories
    ]


def _parse_system_prompt(
    system_prompt: v2.SystemPrompt | None,
) -> tuple[str, str | None]:
    if system_prompt is None:
        return "", None
    if system_prompt.mode not in {"append", "override"}:
        raise InvalidRequestError(
            f"Unsupported systemPrompt mode: {system_prompt.mode!r}"
        )
    parts: list[str] = []
    for block in system_prompt.content:
        if not isinstance(block, v2.TextContentBlock):
            raise InvalidRequestError(
                f"Unsupported systemPrompt content block type: {block.type!r}"
            )
        parts.append(block.text)
    text = "\n\n".join(parts)
    if system_prompt.mode == "override":
        return "", text
    return text, None


def _validate_initial_config_options(
    config_options: list[V2InitialConfigOption] | None,
) -> list[V2InitialConfigOption]:
    if not config_options:
        return []
    seen: set[str] = set()
    validated: list[V2InitialConfigOption] = []
    for entry in config_options:
        if not isinstance(entry.config_id, str) or not entry.config_id:
            raise InvalidRequestError("Initial config option requires configId")
        if entry.config_id in seen:
            raise InvalidRequestError(
                f"Duplicate initial config option: {entry.config_id!r}"
            )
        seen.add(entry.config_id)
        validated.append(entry)
    return validated


def _config_options_snapshot(options: Sequence[V2ConfigOption]) -> list[dict[str, Any]]:
    return [
        option.model_dump(mode="json", by_alias=True, exclude_none=True)
        for option in options
    ]


def _auth_account_from_report(report: AuthStatusReport) -> v2.AuthAccount:
    match report.state.kind:
        case AuthStateKind.CLI_OIDC:
            label = "Mistral Account"
            description = "Signed in via Mistral AI Studio"
        case AuthStateKind.PROCESS_ENV:
            label = "Mistral API Key"
            description = "Configured via environment variable"
        case AuthStateKind.OS_KEYRING:
            label = "Mistral API Key"
            description = "Stored in system keyring"
        case AuthStateKind.VIBE_HOME_ENV_FILE:
            label = "Mistral API Key"
            description = "Configured in Vibe .env file"
        case _:
            label = "Mistral Account"
            description = "Configured credentials"
    return v2.AuthAccount(label=label, description=description, active=True)


def _is_turn_conflict(exc: AppServerResponseError) -> bool:
    return (
        exc.error.code is ProtocolErrorCode.CONFLICT
        and isinstance(exc.error.data, dict)
        and exc.error.data.get("harnessCode") == "turn_conflict"
    )


def _is_compaction_conflict(exc: AppServerResponseError) -> bool:
    return (
        exc.error.code is ProtocolErrorCode.CONFLICT
        and exc.error.message == "Context compaction is already running"
    )


def _is_nothing_to_retry(exc: Exception) -> bool:
    return (
        isinstance(exc, AppServerResponseError)
        and exc.error.code is ProtocolErrorCode.CONFLICT
        and isinstance(exc.error.data, dict)
        and exc.error.data.get("reason") == NOTHING_TO_RETRY_REASON
    )


def _session_agent_changed(event: SessionUpdated) -> bool:
    return (
        event.previous.agent != event.session.agent
        or event.previous.approval_policy != event.session.approval_policy
    )


def _request_error_to_v2_error(exc: RequestError) -> v2.Error:
    payload = exc.to_error_obj()
    message = payload.get("message")
    return v2.Error(
        code=exc.code,
        message=message if isinstance(message, str) else str(exc),
        data=exc.data,
    )


def _report_unexpected_error(exc: Exception, acp_method: str) -> None:
    if isinstance(exc, RequestError):
        return
    if isinstance(exc, AppServerResponseError):
        if is_disk_full(exc.error):
            logger.warning("ACP v2 %s failed, disk full: %s", acp_method, exc)
            return
        if not isinstance(from_app_server_error(exc.error), InternalError):
            return
    logger.exception("Unexpected error in ACP v2 %s", acp_method)
    capture_sentry_exception(
        exc,
        fatal=False,
        tags={"vibe_boundary": "acp_v2_handler", "acp_method": acp_method},
        fingerprint=(
            ["acp-read-only-disk", acp_method]
            if isinstance(exc, AppServerResponseError) and is_disk_read_only(exc.error)
            else None
        ),
    )


@contextmanager
def _handler_errors(acp_method: str) -> Iterator[None]:
    try:
        yield
    except AppServerConnectionClosed as exc:
        raise SessionEndedError from exc
    except AppServerResponseError as exc:
        reply = from_app_server_error(exc.error)
        if isinstance(reply, InternalError):
            _report_unexpected_error(exc, acp_method)
            raise
        raise reply from exc
    except Exception as exc:
        _report_unexpected_error(exc, acp_method)
        raise


def _reports_unexpected_errors[**P, R](
    acp_method: str,
) -> Callable[
    [Callable[P, CoroutineType[Any, Any, R]]], Callable[P, CoroutineType[Any, Any, R]]
]:
    def decorate(
        handler: Callable[P, CoroutineType[Any, Any, R]],
    ) -> Callable[P, CoroutineType[Any, Any, R]]:
        @wraps(handler)
        async def handle(*args: P.args, **kwargs: P.kwargs) -> R:
            with _handler_errors(acp_method):
                return await handler(*args, **kwargs)

        return handle

    return decorate


async def _turn_error_reply(
    session: AcpSession, exc: AppServerTurnError
) -> RequestError:
    error = exc.error
    if is_usage_limit(error) and budget_denial_message(error) is None:
        reset_at: str | None = None
        with suppress(Exception):
            account = await asyncio.wait_for(
                session.app_server.resources.account.read(),
                timeout=_RESET_AT_LOOKUP_TIMEOUT_SECONDS,
            )
            if account.budget is not None:
                reset_at = account.budget.reset_at
        return from_public_error(error, reset_at)
    reply = from_public_error(error)
    if isinstance(reply, InternalError):
        if is_network_failure(error) or is_aborted_model_stream(error):
            logger.warning("ACP v2 turn failed: %s", error.message)
        elif is_disk_full(error):
            logger.warning("ACP v2 turn failed, disk full: %s", error.message)
        else:
            capture_sentry_exception(
                exc,
                fatal=False,
                tags={
                    "vibe_boundary": "acp_v2_turn",
                    "acp_method": "session/prompt",
                    "turn_error_code": str(error.code),
                },
            )
    return reply


async def _deny_unanswered_callback(
    session: AcpSession, callback: PublicCallbackEntry
) -> None:
    try:
        await session.app_server.deny_callback(callback)
    except AppServerResponseError as exc:
        if exc.error.code not in {
            ProtocolErrorCode.CALLBACK_CLOSED,
            ProtocolErrorCode.CONFLICT,
        }:
            logger.warning(
                "Could not deny unanswered callback session_id=%s callback_id=%s",
                session.id,
                callback.callback_id,
                exc_info=True,
            )
    except Exception:
        logger.warning(
            "Could not deny unanswered callback session_id=%s callback_id=%s",
            session.id,
            callback.callback_id,
            exc_info=True,
        )


def _format_usage_reply(account: AccountView) -> str:
    if account.status in {AccountStatus.MISSING_KEY, AccountStatus.UNAUTHORIZED}:
        return "You are not signed in to a Vibe plan."
    if account.status is AccountStatus.UNAVAILABLE:
        return _USAGE_READ_FAILED_MESSAGE
    if account.budget is None:
        if account.plan is not None and account.plan.kind is AccountPlanKind.API:
            return (
                "You are using an API key (pay-as-you-go), with no monthly allowance."
            )
        return _USAGE_READ_FAILED_MESSAGE
    return _format_budget_lines(account.budget)


def _format_budget_lines(budget: AccountBudgetView) -> str:
    percent = math.floor(budget.usage_percentage)
    lines = [f"Monthly allowance: {percent}% used"]
    if budget.reset_at:
        lines[0] = f"{lines[0]} (resets {budget.reset_at})"
    for window in budget.windows:
        if window.name == "week":
            w_pct = math.floor(window.usage_percentage)
            suffix = f" (resets {window.resets_at})" if window.resets_at else ""
            lines.append(f"Week: {w_pct}% used{suffix}")
    if percent >= _FULL_ALLOWANCE_PERCENT and budget.payg_enabled:
        lines.append("Pay-as-you-go overflow is enabled.")
    return "\n".join(lines)


class _UnsupportedV2AgentMethods(AcpV2Agent):
    @override
    async def cancel_terminal(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> v2.CancelTerminalResponse:
        del session_id, terminal_id, kwargs
        raise NotImplementedMethodError("terminal/cancel")

    @override
    async def cancel_tool_call(
        self, session_id: str, tool_call_id: str, **kwargs: Any
    ) -> v2.CancelToolCallResponse:
        del session_id, tool_call_id, kwargs
        raise NotImplementedMethodError("tool_call/cancel")

    @override
    async def list_providers(self, **kwargs: Any) -> v2.ListProvidersResponse:
        del kwargs
        raise NotImplementedMethodError("providers/list")

    @override
    async def set_provider(
        self,
        provider_id: str,
        api_type: Literal["anthropic", "openai", "azure", "vertex", "bedrock"] | str,
        base_url: str | AnyUrl,
        headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> v2.SetProviderResponse:
        del provider_id, api_type, base_url, headers, kwargs
        raise NotImplementedMethodError("providers/set")

    @override
    async def disable_provider(
        self, provider_id: str, **kwargs: Any
    ) -> v2.DisableProviderResponse:
        del provider_id, kwargs
        raise NotImplementedMethodError("providers/disable")

    @override
    async def notify_mcp(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del server_id, request_id, method, params, kwargs


class VibeAcpV2Agent(_UnsupportedV2AgentMethods):
    client: AgentSideConnection

    def __init__(
        self,
        *,
        session_starter: SessionStarter | None = None,
        onboarding_context_loader: OnboardingContextLoader | None = None,
        environ_before_dotenv_load: Mapping[str, str] | None = None,
        oidc_setup: OidcSetupPort | None = None,
        oidc_poll_interval: float = OIDC_POLL_SECONDS,
        idempotency_store: PromptIdempotencyStore | None = None,
        auth_controller: AcpAuthController | None = None,
    ) -> None:
        self.sessions: dict[str, _V2SessionState] = {}
        self._resuming: dict[str, asyncio.Event] = {}
        self.client_capabilities: v2.ClientCapabilities | None = None
        self.client_info: v2.Implementation | None = None
        self._harness_host = LocalHarnessHost()
        self._start_session = session_starter or self._harness_host.start
        self._passive_host: AppServerHost | None = None
        self._passive_host_lock = asyncio.Lock()
        self._onboarding_contexts: OnboardingContextReader | None = None
        self._idempotency = idempotency_store or PromptIdempotencyStore()
        self._auth = auth_controller or AcpAuthController(
            context_loader=onboarding_context_loader or self._load_onboarding_context,
            oidc_setup=oidc_setup or AppServerOidcSetup(self._host_resources),
            environ_before_dotenv_load=environ_before_dotenv_load,
            on_credentials_changed=self._rebind_credentials,
            oidc_poll_interval=oidc_poll_interval,
        )
        self._advertised_agent_auth_ids: set[str] = set()
        self._last_auth_status_snapshot: dict[str, Any] | None = None

    @override
    def on_connect(self, conn: AgentSideConnection) -> None:
        self.client = conn

    @override
    @_reports_unexpected_errors("initialize")
    async def initialize(
        self,
        protocol_version: int,
        info: v2.Implementation,
        capabilities: v2.ClientCapabilities | None = None,
        **kwargs: Any,
    ) -> v2.InitializeResponse:
        del protocol_version, kwargs
        self.client_info = info
        self.client_capabilities = capabilities
        set_sentry_tags({"client_name": info.name, "client_version": info.version})
        auth_methods: list[
            v2.TerminalAuthMethod | v2.AgentAuthMethod | v2.OtherAuthMethod
        ] = []
        seen_ids: set[str] = set()
        self._advertised_agent_auth_ids.clear()
        for method in await self._auth.browser_methods(delegated=False):
            if method.id in seen_ids:
                continue
            seen_ids.add(method.id)
            self._advertised_agent_auth_ids.add(method.id)
            auth_methods.append(
                v2.AgentAuthMethod(
                    method_id=method.id,
                    name=method.name,
                    description=method.description,
                )
            )
        if self._supports_terminal_auth() and "vibe-setup" not in seen_ids:
            command = sys.executable
            args = (
                ["--setup"]
                if "python" not in Path(command).name
                else [sys.argv[0], "--setup"]
            )
            if await self._auth.signs_in_with_oidc():
                name = "Sign in to Mistral"
                description = "Sign in to Mistral in a terminal"
            else:
                name = "Register your API Key"
                description = "Register your API Key inside Mistral Vibe"
            seen_ids.add("vibe-setup")
            auth_methods.append(
                v2.TerminalAuthMethod(
                    method_id="vibe-setup",
                    name=name,
                    description=description,
                    args=args,
                    env=[],
                )
            )
        return v2.InitializeResponse(
            protocol_version=V2_PROTOCOL_VERSION,
            info=v2.Implementation(
                name="@mistralai/mistral-vibe",
                title="Mistral Vibe",
                version=__version__,
            ),
            capabilities=v2.AgentCapabilities(
                auth=v2.AgentAuthCapabilities(status=v2.AuthStatusCapabilities()),
                quota=v2.QuotaCapabilities(),
                session=v2.SessionCapabilities(
                    prompt=v2.PromptCapabilities(
                        image=v2.PromptImageCapabilities(),
                        embedded_context=v2.PromptEmbeddedContextCapabilities(),
                        skill=v2.PromptSkillCapabilities(),
                    ),
                    mcp=v2.McpCapabilities(
                        stdio=v2.McpStdioCapabilities(), http=v2.McpHttpCapabilities()
                    ),
                    delete=v2.SessionDeleteCapabilities(),
                    additional_directories=v2.SessionAdditionalDirectoriesCapabilities(),
                    system_prompt=v2.SessionSystemPromptCapabilities(
                        mode=v2.SessionSystemPromptModeCapabilities(
                            override=v2.SessionSystemPromptOverrideCapabilities()
                        )
                    ),
                    fork=v2.SessionForkCapabilities(),
                    archive=v2.SessionArchiveCapabilities(),
                    status=v2.SessionStatusCapabilities(),
                    options=v2.SessionOptionsCapabilities(),
                    title=v2.SessionTitleCapabilities(),
                ),
            ),
            auth_methods=auth_methods,
        )

    @override
    @_reports_unexpected_errors("auth/login")
    async def login(self, method_id: str, **kwargs: Any) -> v2.LoginAuthResponse:
        if (
            not isinstance(method_id, str)
            or method_id not in self._advertised_agent_auth_ids
        ):
            raise InvalidRequestError(f"Unsupported auth login method: {method_id!r}")
        await self._auth.authenticate(method_id, kwargs)
        await self._emit_auth_status_update_if_changed()
        return v2.LoginAuthResponse()

    @override
    @_reports_unexpected_errors("auth/logout")
    async def logout(self, **kwargs: Any) -> v2.LogoutAuthResponse:
        del kwargs
        report = await self._auth.status_report()
        if report.state.sign_out_available:
            await self._auth.sign_out()
            await self._emit_auth_status_update_if_changed()
            return v2.LogoutAuthResponse()
        if not report.state.can_use_active_provider:
            return v2.LogoutAuthResponse()
        await self._auth.sign_out()
        await self._emit_auth_status_update_if_changed()
        return v2.LogoutAuthResponse()

    @override
    @_reports_unexpected_errors("auth/status")
    async def auth_status(self, **kwargs: Any) -> v2.AuthStatusResponse:
        del kwargs
        return await self._build_auth_status()

    async def _build_auth_status(self) -> v2.AuthStatusResponse:
        try:
            report = await self._auth.status_report()
        except Exception:
            logger.warning("Failed to inspect ACP v2 auth status", exc_info=True)
            return v2.AuthStatusResponse(state="unknown", accounts=[])
        if report.state.kind is AuthStateKind.AUTH_NOT_REQUIRED:
            return v2.AuthStatusResponse(state="not_required", accounts=[])
        if report.state.can_use_active_provider:
            return v2.AuthStatusResponse(
                state="authenticated", accounts=[_auth_account_from_report(report)]
            )
        return v2.AuthStatusResponse(state="unauthenticated", accounts=[])

    async def _emit_auth_status_update_if_changed(self) -> None:
        client = getattr(self, "client", None)
        if client is None:
            return
        status = await self._build_auth_status()
        snapshot = status.model_dump(
            mode="json", by_alias=True, exclude={"field_meta"}, exclude_none=True
        )
        if snapshot == self._last_auth_status_snapshot:
            return
        self._last_auth_status_snapshot = snapshot
        with suppress(Exception):
            await client.auth_status_update(
                state=status.state, accounts=status.accounts
            )

    @override
    @_reports_unexpected_errors("quota/status")
    async def quota_status(self, **kwargs: Any) -> v2.QuotaStatusResponse:
        del kwargs
        state = next(iter(self.sessions.values()), None)
        if state is None:
            return v2.QuotaStatusResponse(pools=[])
        try:
            account = await asyncio.wait_for(
                state.session.app_server.resources.account.read(),
                timeout=_RESET_AT_LOOKUP_TIMEOUT_SECONDS,
            )
        except Exception:
            logger.debug(
                "Could not read account budget for ACP v2 quota/status", exc_info=True
            )
            return v2.QuotaStatusResponse(pools=[])
        return v2.QuotaStatusResponse(pools=v2_quota_pools_from_account(account))

    @override
    @_reports_unexpected_errors("session/new")
    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[V2McpServer] | None = None,
        system_prompt: v2.SystemPrompt | None = None,
        config_options: list[V2InitialConfigOption] | None = None,
        **kwargs: Any,
    ) -> v2.NewSessionResponse:
        del kwargs
        parsed_cwd = _require_absolute_path(cwd, "cwd")
        extra_dirs = _validate_additional_directories(additional_directories)
        instructions, override_prompt = _parse_system_prompt(system_prompt)
        initial_options = _validate_initial_config_options(config_options)
        projected_mcp = project_v2_mcp_servers(mcp_servers or [], parsed_cwd)
        return await self._finish_despite_cancel_request(
            self._new_session(
                parsed_cwd,
                extra_dirs,
                projected_mcp,
                instructions=instructions,
                system_prompt=override_prompt,
                initial_config_options=initial_options,
            )
        )

    async def _new_session(
        self,
        parsed_cwd: Path,
        additional_directories: list[str],
        projected_mcp: list[Any],
        *,
        instructions: str,
        system_prompt: str | None,
        initial_config_options: list[V2InitialConfigOption],
    ) -> v2.NewSessionResponse:
        state = await self._create_session(
            parsed_cwd,
            NewSessionIntent(),
            workspace_roots=additional_directories,
            projected_mcp=projected_mcp,
            instructions=instructions,
            system_prompt=system_prompt,
            initial_config_options=initial_config_options,
        )
        options = self._config_options(state)
        state.last_reported_config_options = _config_options_snapshot(options)
        state.initializing = False
        return v2.NewSessionResponse(
            session_id=state.id,
            config_options=options,
            available_commands=self._available_commands(state),
        )

    @override
    @_reports_unexpected_errors("session/resume")
    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[V2McpServer] | None = None,
        replay_from: v2.ReplayFromStartVariant | v2.OtherReplayFrom | None = None,
        system_prompt: v2.SystemPrompt | None = None,
        config_options: list[V2InitialConfigOption] | None = None,
        **kwargs: Any,
    ) -> v2.ResumeSessionResponse:
        del kwargs
        _require_session_id(session_id)
        self._reject_announced_child(session_id)
        parsed_cwd = _require_absolute_path(cwd, "cwd")
        extra_dirs = _validate_additional_directories(additional_directories)
        instructions, override_prompt = _parse_system_prompt(system_prompt)
        initial_options = _validate_initial_config_options(config_options)
        projected_mcp = project_v2_mcp_servers(mcp_servers or [], parsed_cwd)
        if replay_from is not None and not (
            isinstance(replay_from, v2.ReplayFromStartVariant)
            and replay_from.type == "start"
        ):
            raise InvalidRequestError(
                f"Unsupported replayFrom type: {replay_from.type!r}"
            )
        return await self._finish_despite_cancel_request(
            self._resume_session(
                session_id,
                parsed_cwd,
                extra_dirs,
                projected_mcp,
                replay_from_start=replay_from is not None,
                instructions=instructions,
                system_prompt=override_prompt,
                initial_config_options=initial_options,
            )
        )

    async def _resume_session(
        self,
        session_id: str,
        parsed_cwd: Path,
        additional_directories: list[str],
        projected_mcp: list[Any],
        *,
        replay_from_start: bool,
        instructions: str,
        system_prompt: str | None,
        initial_config_options: list[V2InitialConfigOption],
    ) -> v2.ResumeSessionResponse:
        await self._wait_until_opened(session_id)
        state = self.sessions.get(session_id)
        if state is None:
            state = await self._create_session(
                parsed_cwd,
                ResumeSessionIntent(session_id),
                acp_session_id=session_id,
                workspace_roots=additional_directories,
                projected_mcp=projected_mcp,
                instructions=instructions,
                system_prompt=system_prompt,
                initial_config_options=initial_config_options,
            )
        else:
            state.initializing = True
            if initial_config_options:
                await self._apply_initial_config_options(state, initial_config_options)

        if replay_from_start:
            await self._load_complete_history(state.session)
            state.reset_replay_tracking()
            replayed = v2_replay_session_updates(
                state.session.app_server.state,
                include_rewind_cursors=self._supports_rewind(),
                fork_cursors_out=state.fork_cursors,
                rewind_cursors_out=state.rewind_cursors,
                cursor_order_out=state.cursor_order,
                announced_children_out=state.announced_children,
            )
            for update in replayed:
                await self._send_session_update(state, update)
            await self._send_session_update(state, v2.SessionReplayComplete())

        pub_session = state.session.app_server.state.session
        title = state.explicit_title or v2_display_title(pub_session)
        await self._send_session_update(
            state,
            v2_session_info_update(title, epoch_ms_to_datetime(pub_session.updated_at)),
        )
        await self._send_session_update(state, self._current_state_update(state))

        options = self._config_options(state)
        state.last_reported_config_options = _config_options_snapshot(options)
        state.initializing = False
        return v2.ResumeSessionResponse(
            config_options=options, available_commands=self._available_commands(state)
        )

    @override
    @_reports_unexpected_errors("session/fork")
    async def fork_session(
        self,
        session_id: str,
        cwd: str,
        cursor_id: str | None = None,
        additional_directories: list[str] | None = None,
        mcp_servers: list[V2McpServer] | None = None,
        system_prompt: v2.SystemPrompt | None = None,
        config_options: list[V2InitialConfigOption] | None = None,
        **kwargs: Any,
    ) -> v2.ForkSessionResponse:
        del kwargs
        _require_session_id(session_id)
        self._reject_announced_child(session_id)
        parsed_cwd = _require_absolute_path(cwd, "cwd")
        extra_dirs = _validate_additional_directories(additional_directories)
        instructions, override_prompt = _parse_system_prompt(system_prompt)
        initial_options = _validate_initial_config_options(config_options)
        projected_mcp = project_v2_mcp_servers(mcp_servers or [], parsed_cwd)
        return await self._finish_despite_cancel_request(
            self._fork_session(
                session_id,
                parsed_cwd,
                cursor_id=cursor_id,
                additional_directories=extra_dirs,
                projected_mcp=projected_mcp,
                instructions=instructions,
                system_prompt=override_prompt,
                initial_config_options=initial_options,
            )
        )

    async def _resolve_fork_entry_id(
        self, session_id: str, source: _V2SessionState | None, cursor_id: str | None
    ) -> str | None:
        if cursor_id is None:
            return None
        if source is not None and cursor_id in source.fork_cursors:
            return source.fork_cursors[cursor_id]
        if cursor_id.startswith("turn:"):
            candidate = cursor_id.removeprefix("turn:")
            if source is not None:
                if any(
                    isinstance(entry, PublicMessageEntry)
                    and entry.role == "user"
                    and entry.id == candidate
                    for entry in source.session.app_server.history
                ):
                    return candidate
            else:
                host = await self._host_resources()
                stored = await host.read_session(session_id, history_limit=500)
                if any(
                    isinstance(entry, PublicMessageEntry)
                    and entry.role == "user"
                    and entry.id == candidate
                    for entry in (stored.history or [])
                ):
                    return candidate
        raise InvalidRequestError(
            f"Unknown or unsupported fork cursorId: {cursor_id!r}"
        )

    async def _fork_session(
        self,
        session_id: str,
        parsed_cwd: Path,
        *,
        cursor_id: str | None,
        additional_directories: list[str],
        projected_mcp: list[Any],
        instructions: str,
        system_prompt: str | None,
        initial_config_options: list[V2InitialConfigOption],
    ) -> v2.ForkSessionResponse:
        await self._wait_until_opened(session_id)
        source = self._find_live_session(session_id)
        if (
            source is not None
            and cursor_id is None
            and not source.session.app_server.history
            and source.session.app_server.resources.sessions.history_before_cursor
            is None
        ):
            override_ids = {
                entry.config_id
                for entry in initial_config_options
                if isinstance(
                    entry, (v2.InitialIdConfigOption, v2.InitialBooleanConfigOption)
                )
            }
            inherited_options: list[V2InitialConfigOption] = [
                v2.InitialIdConfigOption(
                    config_id=option.config_id, value=option.current_value
                )
                for option in self._config_options(source)
                if isinstance(option, v2.SelectSessionConfigOption)
                and option.config_id not in override_ids
            ]
            child = await self._create_session(
                parsed_cwd,
                NewSessionIntent(),
                acp_session_id=None,
                workspace_roots=additional_directories,
                projected_mcp=projected_mcp,
                instructions=instructions,
                system_prompt=system_prompt,
                initial_config_options=[*inherited_options, *initial_config_options],
            )
            options = self._config_options(child)
            child.last_reported_config_options = _config_options_snapshot(options)
            child.initializing = False
            return v2.ForkSessionResponse(
                session_id=child.id,
                config_options=options,
                available_commands=self._available_commands(child),
            )
        try:
            if source is None:
                host = await self._host_resources()
                await host.read_session(session_id, history_limit=1)
                entry_id = await self._resolve_fork_entry_id(
                    session_id, None, cursor_id
                )
                fork = await host.fork_session(session_id, entry_id=entry_id)
            else:
                entry_id = await self._resolve_fork_entry_id(
                    session_id, source, cursor_id
                )
                fork = await source.session.app_server.resources.sessions.fork(
                    entry_id, attach=False
                )
        except AppServerResponseError as exc:
            if source is None and _is_session_not_found_error(exc.error):
                raise SessionNotFoundError(session_id) from exc
            if source is None and is_session_busy(exc.error):
                raise SessionOpenElsewhereError(session_id) from exc
            raise InvalidRequestError(exc.error.message) from exc
        child = await self._create_session(
            parsed_cwd,
            ResumeSessionIntent(fork.state.session.id),
            acp_session_id=fork.state.session.id,
            workspace_roots=additional_directories,
            projected_mcp=projected_mcp,
            instructions=instructions,
            system_prompt=system_prompt,
            initial_config_options=initial_config_options,
        )
        options = self._config_options(child)
        child.last_reported_config_options = _config_options_snapshot(options)
        child.initializing = False
        return v2.ForkSessionResponse(
            session_id=child.id,
            config_options=options,
            available_commands=self._available_commands(child),
        )

    @override
    @_reports_unexpected_errors("session/rewind")
    async def rewind_session(
        self, session_id: str, cursor_id: str, **kwargs: Any
    ) -> v2.RewindSessionResponse:
        del kwargs
        _require_session_id(session_id)
        self._reject_announced_child(session_id)
        state = self._get_session(session_id)
        if state.closing:
            raise SessionNotFoundError(session_id)
        if not self._supports_rewind():
            raise InvalidRequestError("Session rewind was not negotiated by client")
        entry_id = state.rewind_cursors.get(cursor_id)
        if entry_id is None:
            raise InvalidRequestError(
                f"Unknown or unsupported rewind cursorId: {cursor_id!r}"
            )
        if state.active_turn_task is not None and not state.active_turn_task.done():
            await self._cancel_and_drain_active_turn(state, closing=False)
        try:
            await state.session.app_server.resources.sessions.rewind(
                entry_id, restore_files=True, inplace=True
            )
        except AppServerResponseError as exc:
            raise InvalidRequestError(exc.error.message) from exc
        state.invalidate_from_entry(entry_id, state.session.app_server.history)
        await self._send_session_update(
            state, v2.SessionRewoundUpdate(cursor_id=cursor_id)
        )
        return v2.RewindSessionResponse()

    @override
    @_reports_unexpected_errors("session/list")
    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        archived: Literal["exclude", "include", "only"] | str | None = None,
        **kwargs: Any,
    ) -> v2.ListSessionsResponse:
        del kwargs
        if cwd is not None:
            _require_absolute_path(cwd, "cwd")
        if archived not in {None, "exclude", "include", "only"}:
            raise InvalidRequestError(f"Unsupported archived filter: {archived!r}")
        include_archived = archived in {"include", "only"}
        host = await self._host_resources()
        announced_children = self._all_announced_children()
        collected = []
        next_cursor = cursor
        while True:
            try:
                page = await host.list_sessions_page(
                    cwd=cwd, cursor=next_cursor, include_archived=include_archived
                )
            except AppServerResponseError as exc:
                reply = from_app_server_error(exc.error)
                if not isinstance(reply, InternalError):
                    raise reply from exc
                if exc.error.code is ProtocolErrorCode.INVALID_PARAMS:
                    raise InvalidRequestError(exc.error.message) from exc
                raise
            items = [
                item
                for item in page.items
                if item.id not in announced_children
                and (archived != "only" or item.archived_at is not None)
                and (archived not in {None, "exclude"} or item.archived_at is None)
            ]
            collected.extend(items)
            next_cursor = page.next_cursor
            if archived != "only" or collected or next_cursor is None:
                break
        return v2.ListSessionsResponse(
            sessions=[
                v2.SessionInfo(
                    session_id=item.id,
                    cwd=item.cwd or "",
                    additional_directories=(
                        [
                            root
                            for root in item.workspace_roots
                            if Path(root).is_absolute()
                        ]
                        or None
                    ),
                    title=item.title or item.preview,
                    updated_at=epoch_ms_to_datetime(item.updated_at),
                    archived=item.archived_at is not None,
                )
                for item in collected
            ],
            next_cursor=next_cursor,
        )

    @override
    @_reports_unexpected_errors("session/close")
    async def close_session(
        self, session_id: str, **kwargs: Any
    ) -> v2.CloseSessionResponse:
        del kwargs
        _require_session_id(session_id)
        self._reject_announced_child(session_id)
        await self._finish_despite_cancel_request(
            self._close_session_if_present(session_id)
        )
        return v2.CloseSessionResponse()

    async def _close_session_if_present(self, session_id: str) -> bool:
        state = self.sessions.get(session_id)
        if state is None:
            return False
        await self._cancel_and_drain_active_turn(state, closing=True)
        await state.session.close()
        self.sessions.pop(session_id, None)
        return True

    @override
    @_reports_unexpected_errors("session/delete")
    async def delete_session(
        self, session_id: str, **kwargs: Any
    ) -> v2.DeleteSessionResponse:
        del kwargs
        _require_session_id(session_id)
        self._reject_announced_child(session_id)
        try:
            await self._finish_despite_cancel_request(self._delete_session(session_id))
        except AppServerResponseError as exc:
            if is_session_busy(exc.error):
                raise SessionOpenElsewhereError(session_id) from exc
            if not _is_session_not_found_error(exc.error):
                raise
        return v2.DeleteSessionResponse()

    async def _delete_session(self, session_id: str) -> None:
        await self._wait_until_opened(session_id)
        live = self._find_live_session(session_id)
        storage_id = (
            live.session.app_server.session_id if live is not None else session_id
        )
        if live is not None:
            await self._close_session_if_present(live.id)
        await (await self._host_resources()).delete_session(storage_id)

    @override
    @_reports_unexpected_errors("session/archive")
    async def archive_session(
        self, session_id: str, **kwargs: Any
    ) -> v2.ArchiveSessionResponse:
        del kwargs
        await self._set_session_archived(session_id, archived=True)
        return v2.ArchiveSessionResponse()

    @override
    @_reports_unexpected_errors("session/unarchive")
    async def unarchive_session(
        self, session_id: str, **kwargs: Any
    ) -> v2.UnarchiveSessionResponse:
        del kwargs
        await self._set_session_archived(session_id, archived=False)
        return v2.UnarchiveSessionResponse()

    async def _set_session_archived(self, session_id: str, *, archived: bool) -> None:
        _require_session_id(session_id)
        self._reject_announced_child(session_id)
        await self._wait_until_opened(session_id)
        state = self._find_live_session(session_id)
        if archived and state is not None:
            await self._cancel_and_drain_active_turn(state, closing=False)
        try:
            if state is not None:
                await state.session.app_server.resources.sessions.archive(
                    archived=archived
                )
            else:
                await (await self._host_resources()).archive_session(
                    session_id, archived=archived
                )
        except AppServerResponseError as exc:
            if _is_session_not_found_error(exc.error):
                raise SessionNotFoundError(session_id) from exc
            if is_session_busy(exc.error):
                raise SessionOpenElsewhereError(session_id) from exc
            raise InvalidRequestError(exc.error.message) from exc

    @override
    @_reports_unexpected_errors("session/status")
    async def session_status(
        self, session_id: str, **kwargs: Any
    ) -> v2.SessionStatusResponse:
        del kwargs
        _require_session_id(session_id)
        self._reject_announced_child(session_id)
        await self._wait_until_opened(session_id)
        if (live := self._find_live_session(session_id)) is not None:
            return v2.SessionStatusResponse(
                status="open", state=self._current_session_state_value(live)
            )
        try:
            await (await self._host_resources()).read_session(
                session_id, history_limit=1
            )
        except AppServerResponseError as exc:
            if _is_session_not_found_error(exc.error):
                raise SessionNotFoundError(session_id) from exc
            if is_session_busy(exc.error):
                raise SessionOpenElsewhereError(session_id) from exc
            raise InvalidRequestError(exc.error.message) from exc
        return v2.SessionStatusResponse(status="saved")

    @override
    @_reports_unexpected_errors("session/options")
    async def session_options(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> v2.SessionOptionsResponse:
        del kwargs
        _require_absolute_path(cwd, "cwd")
        _validate_additional_directories(additional_directories)
        if session_id is not None:
            _require_session_id(session_id)
            self._reject_announced_child(session_id)
            await self._wait_until_opened(session_id)
            if (live := self._find_live_session(session_id)) is not None:
                return v2.SessionOptionsResponse(
                    config_options=self._config_options(live),
                    available_commands=self._available_commands(live),
                )
            host = await self._host_resources()
            try:
                stored_state = await host.read_session(session_id, history_limit=1)
            except AppServerResponseError as exc:
                if _is_session_not_found_error(exc.error):
                    raise SessionNotFoundError(session_id) from exc
                if is_session_busy(exc.error):
                    raise SessionOpenElsewhereError(session_id) from exc
                raise InvalidRequestError(exc.error.message) from exc
            agents_response = await host.list_agents()
            try:
                config_response = await host.read_config(session_id=session_id)
            except AppServerResponseError:
                config_response = await host.read_config()
            active_policy_name = (
                stored_state.session.approval_policy
                or agents_response.active_approval_policy
            )
            active_agent_name = stored_state.session.agent or agents_response.active
            active_policy = next(
                (
                    p
                    for p in agents_response.approval_policies
                    if p.name == active_policy_name
                ),
                agents_response.approval_policies[0],
            )
            active_agent = next(
                (a for a in agents_response.agents if a.name == active_agent_name),
                agents_response.agents[0],
            )
            return v2.SessionOptionsResponse(
                config_options=v2_config_options(
                    agents_response.approval_policies,
                    active_policy,
                    agents_response.agents,
                    active_agent,
                    config_response.config,
                ),
                available_commands=v2_available_commands(
                    list(AcpCommandRegistry().commands.values()),
                    (),
                    include_skills=self._supports_skill_commands(),
                ),
            )
        host = await self._host_resources()
        agents_response = await host.list_agents()
        config_response = await host.read_config()
        active_policy = next(
            (
                p
                for p in agents_response.approval_policies
                if p.name == agents_response.active_approval_policy
            ),
            agents_response.approval_policies[0],
        )
        active_agent = next(
            (a for a in agents_response.agents if a.name == agents_response.active),
            agents_response.agents[0],
        )
        return v2.SessionOptionsResponse(
            config_options=v2_config_options(
                agents_response.approval_policies,
                active_policy,
                agents_response.agents,
                active_agent,
                config_response.config,
            ),
            available_commands=v2_available_commands(
                list(AcpCommandRegistry().commands.values()),
                (),
                include_skills=self._supports_skill_commands(),
            ),
        )

    @override
    @_reports_unexpected_errors("session/set_title")
    async def set_session_title(
        self, session_id: str, title: str, **kwargs: Any
    ) -> v2.SetSessionTitleResponse:
        del kwargs
        _require_session_id(session_id)
        self._reject_announced_child(session_id)
        normalized = title.strip()
        if not normalized:
            raise InvalidRequestError("Session title must not be empty")
        await self._wait_until_opened(session_id)
        state = self._find_live_session(session_id)
        previous_explicit_title = state.explicit_title if state is not None else None
        if state is not None:
            state.explicit_title = normalized
        try:
            response = (
                await state.session.app_server.resources.sessions.rename_with_metadata(
                    normalized
                )
                if state is not None
                else await (await self._host_resources()).rename_session(
                    session_id, normalized
                )
            )
        except AppServerResponseError as exc:
            if state is not None:
                state.explicit_title = previous_explicit_title
            if _is_session_not_found_error(exc.error):
                raise SessionNotFoundError(session_id) from exc
            if is_session_busy(exc.error):
                raise SessionOpenElsewhereError(session_id) from exc
            raise InvalidRequestError(exc.error.message) from exc
        if state is not None:
            state.explicit_title = response.title
        updated_at = (
            datetime.fromisoformat(response.updated_at)
            if response.updated_at
            else datetime.now(tz=UTC)
        )
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=UTC)
        if getattr(self, "client", None) is not None:
            target_id = state.id if state is not None else session_id
            await self.client.session_update(
                session_id=target_id,
                update=v2_session_info_update(response.title, updated_at),
            )
        return v2.SetSessionTitleResponse(title=response.title)

    @override
    @_reports_unexpected_errors("session/set_config_option")
    async def set_config_option(
        self,
        config_id: str,
        session_id: str,
        value: Any,
        *,
        type: str | None = None,
        **kwargs: Any,
    ) -> v2.SetSessionConfigOptionResponse:
        del kwargs
        self._reject_announced_child(session_id)
        state = self._get_session(session_id)
        if type != "id" or not isinstance(value, str):
            raise InvalidRequestError(
                f"Unsupported config option {config_id} with type={type!r} value={value!r}"
            )
        before_snapshot = _config_options_snapshot(self._config_options(state))
        try:
            await self._apply_select_config_option(state, config_id, value)
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from exc
        except AppServerResponseError as exc:
            raise InvalidRequestError(exc.error.message) from exc
        options = self._config_options(state)
        after_snapshot = _config_options_snapshot(options)
        state.last_reported_config_options = after_snapshot
        if after_snapshot != before_snapshot:
            await self._send_session_update(
                state, v2.ConfigOptionUpdate(config_options=cast(list[Any], options))
            )
        return v2.SetSessionConfigOptionResponse(
            config_options=cast(list[Any], options)
        )

    @override
    @_reports_unexpected_errors("session/prompt")
    async def prompt(
        self,
        session_id: str,
        prompt: list[v2.ContentBlock],
        idempotency_key: str | None = None,
        **kwargs: Any,
    ) -> v2.PromptResponse:
        del kwargs
        _require_session_id(session_id)
        self._reject_announced_child(session_id)
        state = self._get_session(session_id)
        if state.closing:
            raise SessionNotFoundError(session_id)
        if not prompt:
            raise InvalidRequestError("Prompt content must not be empty")
        if idempotency_key is not None and (
            not isinstance(idempotency_key, str) or not idempotency_key
        ):
            raise InvalidRequestError("idempotencyKey must be a non-empty string")

        # Validate prompt blocks and skill references before touching idempotency state.
        projected = project_v2_prompt(
            prompt, available_skills=state.session.app_server.resources.runtime.skills
        )
        payload_hash = (
            prompt_payload_hash(prompt) if idempotency_key is not None else None
        )

        if idempotency_key is not None and payload_hash is not None:
            cached = self._idempotency.lookup(state.id, idempotency_key)
            if cached is not None:
                stored_hash, stored_message_id = cached
                if stored_hash != payload_hash:
                    raise InvalidRequestError(
                        "idempotencyKey reused with different prompt payload"
                    )
                return v2.PromptResponse(message_id=stored_message_id)
            for existing in state.held_prompts:
                if existing.idempotency_key == idempotency_key:
                    if existing.payload_hash != payload_hash:
                        raise InvalidRequestError(
                            "idempotencyKey reused with different prompt payload"
                        )
                    existing.waiters += 1
                    return await self._await_held_prompt(state, existing)

        is_busy = (
            state.active_turn_task is not None and not state.active_turn_task.done()
        )
        if is_busy:
            loop = asyncio.get_running_loop()
            held = _HeldPrompt(
                prompt=list(prompt),
                idempotency_key=idempotency_key,
                payload_hash=payload_hash,
                future=loop.create_future(),
            )
            state.held_prompts.append(held)
            return await self._await_held_prompt(state, held)

        prepared = await self._insert_prompt_and_build_turn(
            state,
            prompt,
            projected=projected,
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
        )
        state.active_turn_task = asyncio.create_task(
            self._run_turn_loop(state, prepared), name=f"vibe-acp-v2-turn-{state.id}"
        )
        return v2.PromptResponse(message_id=prepared.message_id)

    async def _await_held_prompt(
        self, state: _V2SessionState, held: _HeldPrompt
    ) -> v2.PromptResponse:
        try:
            return await asyncio.shield(held.future)
        except asyncio.CancelledError:
            if self._client_connection_closed():
                raise
            if held.future.done():
                if (current := asyncio.current_task()) is not None:
                    current.uncancel()
                return await held.future
            held.waiters -= 1
            if held.waiters <= 0:
                with suppress(ValueError):
                    state.held_prompts.remove(held)
                if not held.future.done():
                    held.future.cancel()
            raise RequestError(
                _REQUEST_CANCELLED_CODE, "Prompt cancelled before insertion"
            ) from None

    async def _insert_prompt_and_build_turn(
        self,
        state: _V2SessionState,
        prompt: list[v2.ContentBlock],
        *,
        projected: V2ProjectedPrompt | None = None,
        idempotency_key: str | None,
        payload_hash: str | None,
    ) -> _PreparedTurn:
        if projected is None:
            projected = project_v2_prompt(
                prompt,
                available_skills=state.session.app_server.resources.runtime.skills,
            )
        message_id = str(uuid4())
        parts = projected.text.strip().split(None, 1)
        builtin_command = (
            state.session.commands.get(parts[0][1:].lower())
            if parts and parts[0].startswith("/")
            else None
        )
        builtin_args = parts[1] if len(parts) > 1 else ""

        prepared: _PreparedTurn
        if builtin_command is not None:
            if builtin_command.kind is AcpCommandKind.RETRY:
                retry_turn = next(
                    (
                        turn
                        for turn in reversed(state.session.app_server.state.turns or [])
                        if turn_retryable(turn)
                    ),
                    None,
                )
                if retry_turn is not None:
                    prepared = _PreparedTurn(
                        message_id=message_id,
                        kind="retry",
                        start_turn=partial(
                            state.session.app_server.retry, retry_turn.id, builtin_args
                        ),
                        builtin_command=builtin_command,
                        builtin_args=builtin_args,
                        raw_text=projected.text,
                    )
                else:
                    prepared = _PreparedTurn(
                        message_id=message_id,
                        kind="builtin",
                        builtin_command=builtin_command,
                        builtin_args=builtin_args,
                        raw_text=projected.text,
                    )
            else:
                prepared = _PreparedTurn(
                    message_id=message_id,
                    kind="builtin",
                    builtin_command=builtin_command,
                    builtin_args=builtin_args,
                    raw_text=projected.text,
                )
        else:
            turn_input = await self._prepare_turn_input(
                state.session, projected, message_id=message_id
            )
            prepared = _PreparedTurn(
                message_id=message_id,
                kind="act",
                start_turn=partial(
                    state.session.app_server.act,
                    turn_input.text,
                    client_message_id=turn_input.client_message_id,
                    auto_title=(
                        None
                        if state.explicit_title is not None
                        else turn_input.auto_title
                    ),
                    images=turn_input.images,
                    resources=turn_input.resources,
                    mention_stats=turn_input.mention_stats,
                ),
                raw_text=projected.text,
            )

        if idempotency_key is not None and payload_hash is not None:
            self._idempotency.record(
                state.id,
                idempotency_key,
                payload_hash=payload_hash,
                message_id=message_id,
            )
        if state.has_prompt_suggestions and self._supports_prompt_suggestions():
            await self._clear_prompt_suggestions(state)
        state.reset_turn_entity_tracking()
        await self._send_session_update(
            state, v2.UserMessageUpdate(message_id=message_id, content=prompt)
        )
        if self._supports_rewind() and prepared.kind == "act":
            rewind_cursor = build_v2_rewind_cursor_update(message_id)
            state.rewind_cursors[rewind_cursor.cursor_id] = message_id
            state.cursor_order.append((message_id, rewind_cursor.cursor_id))
            await self._send_session_update(state, rewind_cursor)
        state.state_kind = "running"
        state.turn_cancelled = False
        state.last_stop_reason = None
        state.last_error = None
        await self._send_session_update(state, v2.RunningSessionStateUpdate())
        return prepared

    async def _run_turn_loop(
        self, state: _V2SessionState, first_turn: _PreparedTurn
    ) -> None:
        current: _PreparedTurn | None = first_turn
        try:
            while current is not None:
                await self._execute_single_turn(state, current)
                current = None
                while not state.closing and state.held_prompts:
                    held = state.held_prompts.popleft()
                    if held.future.done():
                        continue
                    try:
                        next_turn = await self._insert_prompt_and_build_turn(
                            state,
                            held.prompt,
                            idempotency_key=held.idempotency_key,
                            payload_hash=held.payload_hash,
                        )
                    except Exception as exc:
                        if not held.future.done():
                            held.future.set_exception(exc)
                        continue
                    if not held.future.done():
                        held.future.set_result(
                            v2.PromptResponse(message_id=next_turn.message_id)
                        )
                    current = next_turn
                    break
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("ACP v2 turn loop failed session_id=%s", state.id)
        finally:
            if state.active_turn_task is asyncio.current_task():
                state.active_turn_task = None

    async def _execute_single_turn(
        self, state: _V2SessionState, turn: _PreparedTurn
    ) -> None:
        if turn.kind == "builtin" and turn.builtin_command is not None:
            (
                stop_reason,
                idle_error,
                completed_normally,
            ) = await self._execute_builtin_turn(
                state, turn.builtin_command, turn.builtin_args
            )
        else:
            (
                stop_reason,
                idle_error,
                completed_normally,
            ) = await self._execute_model_turn(state, turn)
        await self._finalize_turn(
            state,
            turn,
            stop_reason=stop_reason,
            idle_error=idle_error,
            completed_normally=completed_normally,
        )

    async def _execute_builtin_turn(
        self, state: _V2SessionState, command: AcpCommand, arguments: str
    ) -> tuple[str, v2.Error | None, bool]:
        try:
            await self._execute_builtin_command(state, command, arguments)
        except RequestError as exc:
            return "error", _request_error_to_v2_error(exc), False
        except Exception as exc:
            return "error", v2.Error(code=INTERNAL_ERROR, message=str(exc)), False
        if state.turn_cancelled or state.closing:
            return "cancelled", None, False
        return "end_turn", None, True

    async def _execute_model_turn(
        self, state: _V2SessionState, turn: _PreparedTurn
    ) -> tuple[str, v2.Error | None, bool]:
        assert turn.start_turn is not None
        self._record_skill_command(state.session, turn.raw_text)
        if turn.builtin_command is not None:
            state.session.app_server.resources.telemetry.record(
                "vibe.slash_command_used",
                {"command": turn.builtin_command.name, "command_type": "builtin"},
            )

        def start_turn_now() -> AsyncGenerator[AppServerEvent]:
            assert turn.start_turn is not None
            return turn.start_turn()

        state.session.start_prompt(state.session.cancel_count)
        stop_reason = "end_turn"
        idle_error: v2.Error | None = None
        completed_normally = False
        try:
            started = await self._with_turn_keepalives(
                state,
                self._run_turn_when_idle(
                    state, start_turn_now, omit_user_message_id=turn.message_id
                ),
            )
            if not started or state.turn_cancelled or state.closing:
                stop_reason = "cancelled"
            else:
                latest = next(
                    reversed(state.session.app_server.state.turns or []), None
                )
                if (early := self._early_stop_reason(latest)) is not None:
                    stop_reason = early
                else:
                    completed_normally = True
        except asyncio.CancelledError:
            if self._client_connection_closed():
                raise
            stop_reason = "cancelled"
        except AppServerTurnError as exc:
            if exc.error.code == TurnErrorCode.RESPONSE_TOO_LONG:
                stop_reason = "max_tokens"
            else:
                mapped = await _turn_error_reply(state.session, exc)
                stop_reason = "error"
                idle_error = _request_error_to_v2_error(mapped)
        except Exception as exc:
            (
                stop_reason,
                idle_error,
                completed_normally,
            ) = await self._classify_model_turn_exception(state, turn, exc)
        finally:
            state.session.end_prompt()
        return stop_reason, idle_error, completed_normally

    async def _classify_model_turn_exception(
        self, state: _V2SessionState, turn: _PreparedTurn, exc: Exception
    ) -> tuple[str, v2.Error | None, bool]:
        if turn.kind == "retry" and _is_nothing_to_retry(exc):
            await self._send_agent_message(state, _NOTHING_TO_RETRY_MESSAGE)
            return "end_turn", None, True
        if state.turn_cancelled or state.closing:
            return "cancelled", None, False
        if isinstance(exc, AppServerResponseError):
            mapped = from_app_server_error(exc.error)
            return "error", _request_error_to_v2_error(mapped), False
        _report_unexpected_error(exc, "session/prompt")
        return "error", v2.Error(code=INTERNAL_ERROR, message=str(exc)), False

    async def _finalize_turn(
        self,
        state: _V2SessionState,
        turn: _PreparedTurn,
        *,
        stop_reason: str,
        idle_error: v2.Error | None,
        completed_normally: bool,
    ) -> None:
        if self._client_connection_closed():
            return
        with suppress(Exception):
            await self._send_usage_update(state)
        if completed_normally and turn.kind in {"act", "retry"}:
            with suppress(Exception):
                await self._emit_turn_fork_cursor(state, turn.message_id)
        if completed_normally and self._supports_prompt_suggestions():
            with suppress(Exception):
                await self._emit_prompt_suggestions(state)
        state.state_kind = "idle"
        state.last_stop_reason = stop_reason
        state.last_error = idle_error
        with suppress(Exception):
            await self._send_session_update(
                state,
                v2.IdleSessionStateUpdate(stop_reason=stop_reason, error=idle_error),
            )

    @override
    async def cancel_session(self, session_id: str, **kwargs: Any) -> None:
        del kwargs
        if self._is_announced_child(session_id):
            return
        state = self.sessions.get(session_id)
        if state is None:
            return
        state.turn_cancelled = True
        self._fail_held_prompts(state, "Prompt cancelled")
        self._cancel_pending_client_requests(state)
        state.session.app_server.resources.telemetry.record(
            "vibe.user_cancelled_action", {"action": "interrupt_agent"}
        )
        await state.session.cancel_prompt()

    def _fail_held_prompts(self, state: _V2SessionState, message: str) -> None:
        while state.held_prompts:
            held = state.held_prompts.popleft()
            if not held.future.done():
                held.future.set_exception(
                    RequestError(_REQUEST_CANCELLED_CODE, message)
                )

    def _cancel_pending_client_requests(
        self, state: _V2SessionState
    ) -> list[asyncio.Task[Any]]:
        pending = list(state.pending_client_requests)
        for task in pending:
            if not task.done():
                task.cancel()
        return pending

    async def _cancel_and_drain_active_turn(
        self, state: _V2SessionState, *, closing: bool
    ) -> None:
        if closing:
            state.closing = True
            state.session.closing = True
        state.turn_cancelled = True
        self._fail_held_prompts(
            state, "Session closed" if closing else "Prompt cancelled"
        )
        pending = self._cancel_pending_client_requests(state)
        if pending:
            with suppress(Exception):
                async with asyncio.timeout(_INTERRUPT_ON_CANCEL_TIMEOUT_SECONDS):
                    await asyncio.gather(*pending, return_exceptions=True)
        try:
            async with asyncio.timeout(_INTERRUPT_ON_CANCEL_TIMEOUT_SECONDS):
                await state.session.cancel_prompt()
        except Exception:
            logger.warning(
                "Could not interrupt active turn session_id=%s", state.id, exc_info=True
            )
        turn_task = state.active_turn_task
        if turn_task is not None and not turn_task.done():
            try:
                async with asyncio.timeout(_INTERRUPT_ON_CANCEL_TIMEOUT_SECONDS):
                    await asyncio.shield(turn_task)
            except TimeoutError:
                turn_task.cancel()
                await asyncio.gather(turn_task, return_exceptions=True)
            except Exception:
                logger.debug(
                    "Active turn finished with error during cancel/close", exc_info=True
                )

    async def _execute_builtin_command(
        self, state: _V2SessionState, command: AcpCommand, arguments: str
    ) -> None:
        state.session.app_server.resources.telemetry.record(
            "vibe.slash_command_used",
            {"command": command.name, "command_type": "builtin"},
        )
        match command.kind:
            case AcpCommandKind.HELP:
                await self._execute_help_command(state)
            case AcpCommandKind.COMPACT:
                await self._execute_compact_command(state, arguments)
            case AcpCommandKind.RELOAD:
                await self._execute_reload_command(state)
            case AcpCommandKind.LOG:
                log = state.session.app_server.resources.runtime.session_log
                message = (
                    f"Session log: `{log.path}`"
                    if log.enabled and log.path is not None
                    else "Session logging is disabled for this session."
                )
                await self._send_agent_message(state, message)
            case AcpCommandKind.PROXY_SETUP:
                settings = await state.session.app_server.resources.config.read_proxy()
                await self._send_agent_message(state, get_proxy_help_text(settings))
            case AcpCommandKind.RETRY:
                await self._send_agent_message(state, _NOTHING_TO_RETRY_MESSAGE)
            case AcpCommandKind.DATA_RETENTION:
                await self._send_agent_message(state, DATA_RETENTION_MESSAGE)
            case AcpCommandKind.TELEPORT:
                await self._send_agent_message(
                    state, "Teleport is not available in this build yet."
                )
            case AcpCommandKind.USAGE:
                await self._execute_usage_command(state)
            case AcpCommandKind.MCP:
                await self._execute_mcp_command(state)

    async def _execute_help_command(self, state: _V2SessionState) -> None:
        lines = ["### Available Commands", ""]
        for item in sorted(
            state.session.commands.commands.values(), key=lambda c: c.name
        ):
            hint = f" `<{item.input_hint}>`" if item.input_hint else ""
            lines.append(f"- `/{item.name}`{hint}: {item.description}")
        skills = [
            skill
            for skill in state.session.app_server.resources.runtime.skills
            if skill.user_invocable
            and skill.name not in state.session.commands.commands
        ]
        if skills:
            lines.extend(["", "### Available Skills", ""])
            lines.extend(
                f"- `/{skill.name}`: {skill.description}"
                for skill in sorted(skills, key=lambda s: s.name)
            )
        await self._send_agent_message(state, "\n".join(lines))

    async def _execute_compact_command(
        self, state: _V2SessionState, arguments: str
    ) -> None:
        if not state.session.app_server.history:
            await self._send_agent_message(
                state, "No conversation history to compact yet."
            )
            return
        compaction_id = str(uuid4())
        await self._send_session_update(
            state,
            v2.SessionCompactionUpdate(
                compaction_id=compaction_id, status="in_progress"
            ),
        )
        try:
            summary = await state.session.app_server.compact(arguments)
        except AppServerResponseError as exc:
            await self._send_session_update(
                state,
                v2.SessionCompactionUpdate(
                    compaction_id=compaction_id,
                    status="failed",
                    error=exc.error.message,
                ),
            )
            raise from_app_server_error(exc.error) from exc
        await self._send_session_update(
            state,
            v2.SessionCompactionUpdate(
                compaction_id=compaction_id,
                status="completed",
                summary=[v2.TextContentBlock(text=summary)] if summary else None,
            ),
        )

    async def _execute_reload_command(self, state: _V2SessionState) -> None:
        try:
            await state.session.app_server.resources.config.reload(reload_runtime=True)
        except Exception as exc:
            await self._send_agent_message(state, f"Failed to reload config: {exc}")
            return
        state.session.commands.refresh()
        await self._send_session_update(
            state,
            v2.AvailableCommandsUpdate(
                available_commands=self._available_commands(state)
            ),
        )
        await self._send_agent_message(
            state, "Configuration reloaded (includes agent instructions and skills)."
        )

    async def _execute_usage_command(self, state: _V2SessionState) -> None:
        try:
            account = await state.session.app_server.resources.account.read()
        except Exception:
            await self._send_agent_message(state, _USAGE_READ_FAILED_MESSAGE)
            return
        await self._send_agent_message(state, _format_usage_reply(account))

    async def _execute_mcp_command(self, state: _V2SessionState) -> None:
        try:
            mcp_state = await state.session.app_server.resources.mcp.read()
        except AppServerResponseError as exc:
            await self._send_agent_message(state, exc.error.message)
            return
        if not mcp_state.sources:
            await self._send_agent_message(state, "No MCP servers configured.")
            return
        lines = [
            f"- `{source.name}`: `{source.status.value}`"
            for source in sorted(mcp_state.sources, key=lambda item: item.name)
        ]
        await self._send_agent_message(state, "\n".join(lines))

    async def _send_agent_message(self, state: _V2SessionState, text: str) -> None:
        await self._send_session_update(
            state,
            v2.AgentMessageUpdate(
                message_id=str(uuid4()), content=[v2.TextContentBlock(text=text)]
            ),
        )

    async def _create_session(
        self,
        cwd: Path,
        intent: NewSessionIntent | ResumeSessionIntent,
        *,
        acp_session_id: str | None = None,
        workspace_roots: list[str] | None = None,
        projected_mcp: list[Any] | None = None,
        instructions: str = "",
        system_prompt: str | None = None,
        initial_config_options: list[V2InitialConfigOption] | None = None,
    ) -> _V2SessionState:
        if not isinstance(intent, ResumeSessionIntent):
            return await self._open_session(
                cwd,
                intent,
                acp_session_id=acp_session_id,
                workspace_roots=workspace_roots,
                projected_mcp=projected_mcp,
                instructions=instructions,
                system_prompt=system_prompt,
                initial_config_options=initial_config_options,
            )
        resuming = asyncio.Event()
        self._resuming[intent.session_id] = resuming
        try:
            return await self._open_session(
                cwd,
                intent,
                acp_session_id=acp_session_id,
                workspace_roots=workspace_roots,
                projected_mcp=projected_mcp,
                instructions=instructions,
                system_prompt=system_prompt,
                initial_config_options=initial_config_options,
            )
        finally:
            resuming.set()
            if self._resuming.get(intent.session_id) is resuming:
                del self._resuming[intent.session_id]

    async def _open_session(
        self,
        cwd: Path,
        intent: NewSessionIntent | ResumeSessionIntent,
        *,
        acp_session_id: str | None,
        workspace_roots: list[str] | None,
        projected_mcp: list[Any] | None,
        instructions: str = "",
        system_prompt: str | None = None,
        initial_config_options: list[V2InitialConfigOption] | None = None,
    ) -> _V2SessionState:
        try:
            disabled_tools = (
                []
                if self._supports_user_input()
                else list(_NON_INTERACTIVE_DISABLED_TOOLS)
            )
            app_server = await self._start_session(
                LocalHarnessOptions(
                    client=self._client_descriptor(),
                    session_options=SessionOptions(
                        cwd=str(cwd),
                        workspace_roots=workspace_roots or [],
                        disabled_tools=disabled_tools,
                        mcp_servers=projected_mcp or [],
                        instructions=instructions,
                        system_prompt=system_prompt,
                    ),
                    session=intent,
                    client_tool_handler=None,
                )
            )
        except AppServerResponseError as exc:
            if exc.error.code is ProtocolErrorCode.UNAUTHORIZED:
                data = exc.error.data
                provider = data.get("provider") if isinstance(data, dict) else None
                if isinstance(provider, str):
                    oidc = await self._auth.signs_in_with_oidc(provider)
                    raise UnauthenticatedError.for_provider(
                        provider, oidc=oidc
                    ) from exc
            if _is_session_not_found_error(exc.error) and isinstance(
                intent, ResumeSessionIntent
            ):
                raise SessionNotFoundError(intent.session_id) from exc
            if is_session_busy(exc.error) and isinstance(intent, ResumeSessionIntent):
                raise SessionOpenElsewhereError(intent.session_id) from exc
            raise ConfigurationError(str(exc)) from exc
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        session_id = acp_session_id or app_server.session_id
        session = AcpSession(
            session_id=session_id,
            app_server=app_server,
            cwd=cwd.resolve(),
            commands=AcpCommandRegistry(),
        )
        state = _V2SessionState(session=session)
        self.sessions[state.id] = state
        session.spawn(self._forward_unsolicited_events(state))
        await self._wait_for_model_catalog(session)
        if initial_config_options:
            await self._apply_initial_config_options(state, initial_config_options)
        app_server.resources.config.subscribe(
            lambda _config: self._spawn_config_options(state)
        )
        session.spawn(self._warm_up(state))
        return state

    async def _apply_initial_config_options(
        self, state: _V2SessionState, entries: list[V2InitialConfigOption]
    ) -> None:
        for entry in entries:
            if not isinstance(entry, v2.InitialIdConfigOption):
                continue
            offered = {
                option.config_id: option
                for option in self._config_options(state)
                if isinstance(option, v2.SelectSessionConfigOption)
            }
            option = offered.get(entry.config_id)
            if option is None:
                continue
            allowed = {
                choice.value
                for choice in option.options
                if isinstance(choice, v2.SessionConfigSelectOption)
            }
            if entry.value not in allowed or entry.value == option.current_value:
                continue
            with suppress(AppServerResponseError, ValueError):
                await self._apply_select_config_option(
                    state, entry.config_id, entry.value
                )

    async def _apply_select_config_option(
        self, state: _V2SessionState, config_id: str, value: str
    ) -> None:
        agents = state.session.app_server.resources.agents
        config = state.session.app_server.resources.config
        match config_id:
            case "mode" if any(p.name == value for p in agents.policies):
                await agents.switch_policy(value)
            case "agent" if any(
                a.name == value and a.agent_type.value == "agent" for a in agents.all
            ):
                await agents.switch(value)
            case "model" if value.strip():
                await config.write_model(model_alias=value, session_only=True)
            case "thinking" if value.strip():
                await config.set_thinking(value, session_only=True)
            case _:
                raise InvalidRequestError(
                    f"Unsupported config option {config_id}={value!r}"
                )

    @staticmethod
    async def _wait_for_model_catalog(session: AcpSession) -> None:
        try:
            await session.app_server.resources.runtime.wait_until_ready(
                model_catalog=True
            )
        except Exception:
            logger.warning("Answering before the model catalog loaded", exc_info=True)

    @staticmethod
    async def _load_complete_history(session: AcpSession) -> None:
        while before := session.app_server.resources.sessions.history_before_cursor:
            page = await session.app_server.resources.sessions.load_before(
                before, limit=500
            )
            if not page.data:
                raise RuntimeError("History pagination did not advance")

    async def _warm_up(self, state: _V2SessionState) -> None:
        with suppress(Exception):
            await state.session.app_server.resources.runtime.wait_until_ready()
            aliases = state.session.app_server.resources.runtime.mcp.needs_auth
            if aliases and not state.initializing and not state.closing:
                message = (
                    "MCP OAuth login is required for: "
                    f"{', '.join(aliases)}. Run `/mcp login <alias>` in Vibe."
                )
                await self._send_session_update(
                    state, v2_notice_update("warning", message)
                )

    async def _forward_unsolicited_events(self, state: _V2SessionState) -> None:
        try:
            async for event in state.session.app_server.events():
                try:
                    await self._forward_event(state, event)
                    if isinstance(event, TurnCompleted):
                        await self._send_usage_update(state)
                except Exception as exc:
                    logger.warning(
                        "Failed to forward unsolicited ACP v2 event=%s session_id=%s",
                        type(event).__name__,
                        state.id,
                        exc_info=True,
                    )
                    if (
                        isinstance(event, CallbackRequested)
                        and not isinstance(exc, ConnectionError)
                        and not self._client_connection_closed()
                    ):
                        await _deny_unanswered_callback(state.session, event.callback)
                state.session.unsolicited_event_arrived()
        except Exception:
            logger.warning(
                "Unsolicited ACP v2 event stream failed session_id=%s",
                state.id,
                exc_info=True,
            )
        finally:
            state.session.unsolicited_events_ended()

    async def _forward_event(
        self,
        state: _V2SessionState,
        event: AppServerEvent,
        *,
        omit_user_message_id: str | None = None,
    ) -> None:
        if isinstance(event, CallbackRequested):
            try:
                await self._answer_callback(state, event.callback)
            except AppServerResponseError as exc:
                if exc.error.code not in {
                    ProtocolErrorCode.CALLBACK_CLOSED,
                    ProtocolErrorCode.CONFLICT,
                }:
                    raise
            return
        if isinstance(event, TurnRetrying):
            await self._send_usage_update(state)
            return
        if isinstance(event, ChildSessionUpdated):
            await self._emit_subagent_update(state, event.child_session)
            return
        if (
            isinstance(event, ServerWarning)
            and event.params.warning.code == INTEGRATIONS_UNAVAILABLE_WARNING
        ):
            if not state.initializing:
                await self._send_session_update(
                    state, v2_notice_update("warning", event.params.warning.message)
                )
            return
        if isinstance(event, SessionUpdated) and _session_agent_changed(event):
            await self._send_config_options(state)
        if isinstance(event, HistoryEntryAdded | HistoryEntryUpdated):
            await self._ensure_subagent_announced_for_effect(state, event.entry)
        for update in v2_updates_for_event(
            event,
            omit_user_message_id=omit_user_message_id,
            announced_children=state.announced_children,
        ):
            if (
                state.explicit_title is not None
                and isinstance(update, v2.SessionInfoUpdate)
                and update.title is not None
                and update.title != state.explicit_title
            ):
                continue
            entity = v2_entity_from_update(update)
            if entity is not None and entity in state.removed_entities:
                continue
            await self._send_session_update(state, update)
        if isinstance(event, StatsUpdated) and not state.initializing:
            await self._send_usage_update(state)

    async def _send_session_update(
        self, state: _V2SessionState, update: v2.SessionUpdate
    ) -> None:
        normalized = self._normalize_session_update(state, update)
        if normalized is None:
            return
        await self.client.session_update(session_id=state.id, update=normalized)
        state.record_emitted_entity(v2_entity_from_update(normalized))
        state.last_update_at = time.monotonic()

    def _normalize_session_update(
        self, state: _V2SessionState, update: v2.SessionUpdate
    ) -> v2.SessionUpdate | None:
        if not isinstance(update, v2.SessionToolCallUpdate):
            return update
        tid = update.tool_call_id
        changes: dict[str, Any] = {}
        if tid in state.tool_call_names:
            if update.name is not None and update.name != state.tool_call_names[tid]:
                changes["name"] = state.tool_call_names[tid]
        elif update.name is not None:
            state.tool_call_names[tid] = update.name

        prev_status = state.tool_call_statuses.get(tid)
        if update.status is not None:
            if prev_status is not None:
                prev_rank = _TOOL_STATUS_RANK.get(prev_status, 0)
                next_rank = _TOOL_STATUS_RANK.get(update.status, 0)
                if prev_rank >= _TERMINAL_TOOL_STATUS_RANK or next_rank < prev_rank:
                    changes["status"] = prev_status
                else:
                    state.tool_call_statuses[tid] = update.status
            else:
                state.tool_call_statuses[tid] = update.status
        return update.model_copy(update=changes) if changes else update

    async def _emit_subagent_update(
        self, state: _V2SessionState, child: PublicChildSession
    ) -> None:
        update = v2_subagent_update_for_child(child, cwd=str(state.session.cwd))
        snapshot = update.model_dump(mode="json", by_alias=True, exclude_none=True)
        if state.announced_child_snapshots.get(child.id) == snapshot:
            return
        state.announced_child_snapshots[child.id] = snapshot
        state.announced_children.add(child.id)
        await self._send_session_update(state, update)

    async def _ensure_subagent_announced_for_effect(
        self, state: _V2SessionState, entry: Any
    ) -> None:
        if (
            not isinstance(entry, PublicEffectEntry)
            or not isinstance(entry.detail, SubagentEffectDetail)
            or entry.detail.child_session_id is None
        ):
            return
        child_id = entry.detail.child_session_id
        if child_id in state.announced_children:
            return
        label = entry.detail.input.agent if entry.detail.input else None
        update = v2.SessionSubagentUpdate(
            session_id=child_id,
            title=label or entry.title,
            description=label,
            capabilities=v2.SubagentSessionCapabilities(),
            state=v2.RunningState(),
            cwd=str(state.session.cwd) if state.session.cwd.is_absolute() else None,
        )
        state.announced_child_snapshots[child_id] = update.model_dump(
            mode="json", by_alias=True, exclude_none=True
        )
        state.announced_children.add(child_id)
        await self._send_session_update(state, update)

    async def _answer_callback(
        self, state: _V2SessionState, callback: PublicCallbackEntry
    ) -> None:
        detail = callback.detail
        if isinstance(detail, UserInputCallbackDetail):
            await self._answer_user_input(state, callback, detail)
            return
        if not isinstance(detail, ApprovalCallbackDetail):
            await state.session.app_server.deny_callback(callback)
            return
        tool_call_id = detail.related_entry_id or detail.effect.tool_name
        tool_call = v2_permission_tool_call(tool_call_id, callback.title, detail.effect)
        options = v2_permission_options(detail)
        title = tool_call.title or callback.title or tool_call_id
        subject = v2.ToolCallPermissionSubjectVariant(tool_call=tool_call)
        try:
            response = await self._run_client_action(
                state,
                self.client.request_permission(
                    session_id=state.id,
                    title=title,
                    description=detail.reason,
                    options=options,
                    subject=subject,
                ),
            )
        except asyncio.CancelledError:
            with suppress(Exception):
                await state.session.app_server.deny_callback(callback)
            return

        decision = ApprovalDecisionType.DENY
        path_scope: PathGrantScope | None = None
        allows_outside_once = False
        feedback: str | None = None
        if (
            isinstance(response.outcome, v2.SelectedPermissionOutcomeVariant)
            and any(
                option.option_id == response.outcome.option_id for option in options
            )
            and v2_is_valid_tool_option(response.outcome.option_id)
        ):
            selected = ToolOption(response.outcome.option_id)
            match selected:
                case ToolOption.ALLOW_ONCE:
                    decision = ApprovalDecisionType.APPROVE
                case ToolOption.ALLOW_ONCE_OUTSIDE_WORKSPACE:
                    decision = ApprovalDecisionType.APPROVE
                    allows_outside_once = True
                case ToolOption.ALLOW_ALWAYS:
                    decision = ApprovalDecisionType.APPROVE_FOR_SESSION
                case ToolOption.ALLOW_ALWAYS_PERMANENT:
                    decision = ApprovalDecisionType.APPROVE_PERMANENTLY
                case (
                    ToolOption.ALLOW_SESSION_EXACT
                    | ToolOption.ALLOW_SESSION_DIRECTORY_RECURSIVE
                ):
                    decision = ApprovalDecisionType.APPROVE_FOR_SESSION
                    path_scope = {
                        ToolOption.ALLOW_SESSION_EXACT: PathGrantScope.EXACT,
                        ToolOption.ALLOW_SESSION_DIRECTORY_RECURSIVE: PathGrantScope.DIRECTORY_RECURSIVE,
                    }[selected]
                case (
                    ToolOption.ALLOW_PERMANENT_EXACT
                    | ToolOption.ALLOW_PERMANENT_DIRECTORY_RECURSIVE
                ):
                    decision = ApprovalDecisionType.APPROVE_PERMANENTLY
                    path_scope = {
                        ToolOption.ALLOW_PERMANENT_EXACT: PathGrantScope.EXACT,
                        ToolOption.ALLOW_PERMANENT_DIRECTORY_RECURSIVE: PathGrantScope.DIRECTORY_RECURSIVE,
                    }[selected]
                case ToolOption.REJECT_ONCE:
                    state.session.app_server.resources.telemetry.record(
                        "vibe.user_cancelled_action", {"action": "reject_approval"}
                    )
                    feedback = (
                        "User rejected the tool call; provide an alternative plan"
                    )
        await state.session.app_server.respond_to_callback(
            callback.callback_id,
            ApprovalCallbackOutput(
                decision=ApprovalDecision(
                    type=decision,
                    path_scope=path_scope,
                    allow_outside_default_scope=allows_outside_once,
                ),
                feedback=feedback,
            ),
        )

    async def _answer_user_input(
        self,
        state: _V2SessionState,
        callback: PublicCallbackEntry,
        detail: UserInputCallbackDetail,
    ) -> None:
        if not self._supports_user_input():
            await state.session.app_server.deny_callback(callback)
            return
        request = detail.request
        schema = v2_build_elicitation_schema(request)
        try:
            response = await self._run_client_action(
                state,
                self.client.create_elicitation(
                    message="User input required",
                    mode="form",
                    session_id=state.id,
                    tool_call_id=detail.related_entry_id,
                    requested_schema=schema,
                ),
            )
        except asyncio.CancelledError:
            with suppress(Exception):
                await state.session.app_server.deny_callback(callback)
            return
        if (
            not isinstance(response, v2.AcceptElicitationResponse)
            or not response.content
        ):
            await state.session.app_server.deny_callback(callback)
            return
        try:
            answers = v2_elicit_user_answers(schema, request, response.content)
        except InvalidRequestError as exc:
            await state.session.app_server.reject_callback(
                callback.callback_id, CallbackResultError(message=str(exc))
            )
            return
        await state.session.app_server.respond_to_callback(
            callback.callback_id,
            UserInputCallbackOutput(result=UserQuestionResult(answers=answers)),
        )

    async def _run_client_action[T](
        self, state: _V2SessionState, coroutine: Coroutine[Any, Any, T]
    ) -> T:
        state.pending_action_count += 1
        if state.pending_action_count == 1 and state.state_kind == "running":
            state.state_kind = "requires_action"
            with suppress(Exception):
                await self._send_session_update(
                    state, v2.RequiresActionSessionStateUpdate()
                )
        task = asyncio.create_task(coroutine)
        state.pending_client_requests.add(task)
        try:
            return await task
        finally:
            state.pending_client_requests.discard(task)
            state.pending_action_count = max(0, state.pending_action_count - 1)
            if (
                state.pending_action_count == 0
                and state.state_kind == "requires_action"
                and not state.closing
                and not state.turn_cancelled
            ):
                state.state_kind = "running"
                with suppress(Exception):
                    await self._send_session_update(
                        state, v2.RunningSessionStateUpdate()
                    )

    async def _run_turn_when_idle(
        self,
        state: _V2SessionState,
        start_turn: Callable[[], AsyncGenerator[AppServerEvent]],
        *,
        omit_user_message_id: str | None,
    ) -> bool:
        backoff = 0.0
        unexplained_conflicts = 0
        while True:
            other_turn_ran = await state.session.wait_for_other_turn(backoff=backoff)
            if state.session.prompt_cancelled or state.turn_cancelled or state.closing:
                return False
            if state.session.app_server.turn_active:
                raise TurnAlreadyRunningError
            if other_turn_ran:
                unexplained_conflicts = 0
            try:
                return await self._stream_turn_events(
                    state, start_turn, omit_user_message_id=omit_user_message_id
                )
            except AppServerResponseError as exc:
                if _is_compaction_conflict(exc):
                    backoff = _COMPACTION_RECHECK_SECONDS
                    continue
                if not _is_turn_conflict(exc):
                    raise
                unexplained_conflicts += 1
                if unexplained_conflicts == _TURN_CONFLICT_ATTEMPTS:
                    raise TurnAlreadyRunningError from exc
                backoff = _TURN_CONFLICT_BACKOFF_SECONDS
                continue

    async def _stream_turn_events(
        self,
        state: _V2SessionState,
        start_turn: Callable[[], AsyncGenerator[AppServerEvent]],
        *,
        omit_user_message_id: str | None,
    ) -> bool:
        async with aclosing(start_turn()) as events:
            async for event in events:
                if state.closing or state.turn_cancelled:
                    with suppress(Exception):
                        await state.session.app_server.interrupt()
                    return False
                await self._forward_event(
                    state, event, omit_user_message_id=omit_user_message_id
                )
        return True

    async def _with_turn_keepalives[T](
        self, state: _V2SessionState, turn: Coroutine[Any, Any, T]
    ) -> T:
        keepalive = asyncio.create_task(self._send_turn_keepalives(state))
        try:
            return await turn
        finally:
            keepalive.cancel()
            await asyncio.gather(keepalive, return_exceptions=True)

    async def _send_turn_keepalives(self, state: _V2SessionState) -> None:
        state.last_update_at = time.monotonic()
        while True:
            idle = time.monotonic() - state.last_update_at
            if idle >= _TURN_KEEPALIVE_INTERVAL_SECONDS:
                await self._send_usage_update(state)
                idle = 0.0
            await asyncio.sleep(_TURN_KEEPALIVE_INTERVAL_SECONDS - idle)

    async def _send_usage_update(self, state: _V2SessionState) -> None:
        if state.initializing or state.closing:
            return
        runtime = state.session.app_server.resources.runtime
        stats = runtime.stats
        cost = (
            v2.Cost(amount=stats.session_cost, currency="USD")
            if stats.session_cost > 0
            else None
        )
        prompt_tokens = max(0, stats.session_prompt_tokens)
        completion_tokens = max(0, stats.session_completion_tokens)
        cached_tokens = max(0, stats.session_cached_tokens)
        cumulative_usage = (
            v2.CumulativeUsage(
                total_tokens=prompt_tokens + completion_tokens,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                cached_read_tokens=cached_tokens or None,
            )
            if prompt_tokens + completion_tokens > 0
            else None
        )
        await self._send_session_update(
            state,
            v2.UsageUpdate(
                used=stats.context_tokens,
                size=runtime.context_window,
                cost=cost,
                cumulative_usage=cumulative_usage,
            ),
        )

    async def _emit_turn_fork_cursor(
        self, state: _V2SessionState, fallback_user_id: str
    ) -> None:
        if state.last_turn_entity is None:
            return
        user_entry = next(
            (
                entry
                for entry in reversed(state.session.app_server.history)
                if isinstance(entry, PublicMessageEntry) and entry.role == "user"
            ),
            None,
        )
        user_id = user_entry.id if user_entry is not None else fallback_user_id
        entity_type, entity_id = state.last_turn_entity
        cursor = build_v2_fork_cursor_update(user_id, entity_type, entity_id)
        if cursor is None:
            return
        state.fork_cursors[cursor.cursor_id] = user_id
        state.cursor_order.append((user_id, cursor.cursor_id))
        await self._send_session_update(state, cursor)

    async def _clear_prompt_suggestions(self, state: _V2SessionState) -> None:
        state.has_prompt_suggestions = False
        await self._send_session_update(
            state, v2.SessionPromptSuggestionsUpdate(suggestions=[])
        )

    async def _emit_prompt_suggestions(self, state: _V2SessionState) -> None:
        try:
            suggestion = await asyncio.wait_for(
                state.session.app_server.resources.sessions.suggest_prompt(),
                timeout=_RESET_AT_LOOKUP_TIMEOUT_SECONDS,
            )
        except Exception:
            logger.debug("ACP v2 prompt suggestion lookup skipped", exc_info=True)
            return
        if not isinstance(suggestion, str) or not suggestion.strip():
            return
        state.has_prompt_suggestions = True
        await self._send_session_update(
            state,
            v2.SessionPromptSuggestionsUpdate(
                suggestions=[
                    v2.PromptSuggestion(
                        prompt=[v2.TextContentBlock(text=suggestion.strip())]
                    )
                ]
            ),
        )

    def _spawn_config_options(self, state: _V2SessionState) -> None:
        if state.initializing or state.closing:
            return
        state.session.spawn(self._send_config_options(state))

    async def _send_config_options(self, state: _V2SessionState) -> None:
        if state.initializing or state.closing:
            return
        options = self._config_options(state)
        snapshot = _config_options_snapshot(options)
        if state.last_reported_config_options == snapshot:
            return
        state.last_reported_config_options = snapshot
        await self._send_session_update(
            state, v2.ConfigOptionUpdate(config_options=cast(list[Any], options))
        )

    @staticmethod
    async def _prepare_turn_input(
        session: AcpSession, content: V2ProjectedPrompt, *, message_id: str
    ) -> _TurnInput:
        try:
            prepared = await session.app_server.resources.workspace.prepare_prompt(
                content.text, title_content=content.title_content
            )
        except AppServerResponseError as exc:
            if is_prompt_input_refusal(exc.error):
                raise InvalidRequestError(exc.error.message) from exc
            raise
        return _TurnInput(
            text=prepared.prompt_text,
            client_message_id=message_id,
            auto_title=prepared.auto_title,
            images=[*prepared.images, *content.images],
            resources=content.resources,
            mention_stats=prepared.mentions,
        )

    @staticmethod
    def _record_skill_command(session: AcpSession, text: str) -> None:
        command, _, _ = text.strip().partition(" ")
        if not command.startswith("/"):
            return
        name = command[1:].casefold()
        skill = next(
            (
                candidate
                for candidate in session.app_server.resources.runtime.skills
                if candidate.user_invocable and candidate.name.casefold() == name
            ),
            None,
        )
        if skill is None:
            return
        session.app_server.resources.telemetry.record(
            "vibe.slash_command_used", {"command": skill.name, "command_type": "skill"}
        )

    @staticmethod
    def _early_stop_reason(turn: PublicTurn | None) -> str | None:
        match turn_stop(turn):
            case TurnStop.INTERRUPTED:
                return "cancelled"
            case TurnStop.LIMIT:
                return "max_turn_requests"
            case TurnStop.LENGTH:
                return "max_tokens"
            case None:
                return None

    def _current_state_update(
        self, state: _V2SessionState
    ) -> (
        v2.RunningSessionStateUpdate
        | v2.RequiresActionSessionStateUpdate
        | v2.IdleSessionStateUpdate
    ):
        match state.state_kind:
            case "running":
                return v2.RunningSessionStateUpdate()
            case "requires_action":
                return v2.RequiresActionSessionStateUpdate()
            case _:
                return v2.IdleSessionStateUpdate(
                    stop_reason=state.last_stop_reason, error=state.last_error
                )

    def _current_session_state_value(
        self, state: _V2SessionState
    ) -> v2.RunningState | v2.RequiresActionState | v2.IdleState:
        match state.state_kind:
            case "running":
                return v2.RunningState()
            case "requires_action":
                return v2.RequiresActionState()
            case _:
                return v2.IdleState(
                    stop_reason=state.last_stop_reason, error=state.last_error
                )

    def _config_options(self, state: _V2SessionState) -> list[V2ConfigOption]:
        agents = state.session.app_server.resources.agents
        config = state.session.app_server.resources.config.current
        return v2_config_options(
            agents.policies, agents.active_policy, agents.all, agents.active, config
        )

    def _available_commands(self, state: _V2SessionState) -> list[V2AvailableCommand]:
        return v2_available_commands(
            list(state.session.commands.commands.values()),
            state.session.app_server.resources.runtime.skills,
            include_skills=self._supports_skill_commands(),
        )

    def _supports_terminal_auth(self) -> bool:
        capabilities = self.client_capabilities
        return bool(
            capabilities
            and capabilities.auth
            and capabilities.auth.terminal is not None
        )

    def _supports_user_input(self) -> bool:
        capabilities = self.client_capabilities
        return bool(
            capabilities
            and capabilities.elicitation
            and capabilities.elicitation.form is not None
        )

    def _supports_prompt_suggestions(self) -> bool:
        capabilities = self.client_capabilities
        return bool(
            capabilities
            and capabilities.session
            and capabilities.session.prompt_suggestions is not None
        )

    def _supports_skill_commands(self) -> bool:
        capabilities = self.client_capabilities
        return bool(
            capabilities
            and capabilities.session
            and capabilities.session.commands is not None
            and capabilities.session.commands.skill is not None
        )

    def _supports_rewind(self) -> bool:
        capabilities = self.client_capabilities
        return bool(
            capabilities
            and capabilities.session
            and capabilities.session.rewind is not None
        )

    def _client_descriptor(self) -> ClientDescriptor:
        info = self.client_info
        callback_kinds: list[CallbackKind] = ["approval"]
        if self._supports_user_input():
            callback_kinds.append("user_input")
        return ClientDescriptor(
            info=ClientInfo(
                name=info.name if info is not None else "vibe_acp_v2_client",
                title=info.title if info is not None else None,
                version=info.version if info is not None else "unknown",
                entrypoint="acp",
            ),
            capabilities=AppServerClientCapabilities(
                callback_kinds=callback_kinds, client_tools=[]
            ),
        )

    def _is_announced_child(self, session_id: str) -> bool:
        return any(
            session_id in state.announced_children for state in self.sessions.values()
        )

    def _all_announced_children(self) -> set[str]:
        children: set[str] = set()
        for state in self.sessions.values():
            children.update(state.announced_children)
        return children

    def _reject_announced_child(self, session_id: str) -> None:
        if self._is_announced_child(session_id):
            raise InvalidRequestError(
                f"Session {session_id} is a child subagent session"
            )

    def _get_session(self, session_id: str) -> _V2SessionState:
        if state := self.sessions.get(session_id):
            return state
        raise SessionNotFoundError(session_id)

    def _find_live_session(self, session_id: str) -> _V2SessionState | None:
        return self.sessions.get(session_id) or next(
            (
                state
                for state in self.sessions.values()
                if state.session.app_server.session_id == session_id
            ),
            None,
        )

    async def _wait_until_opened(self, session_id: str) -> None:
        if (resuming := self._resuming.get(session_id)) is not None:
            await resuming.wait()

    def _client_connection_closed(self) -> bool:
        client = getattr(self, "client", None)
        connection = getattr(client, "_conn", None)
        return bool(
            getattr(connection, "_closed", False)
            or getattr(connection, "_disconnected", False)
        )

    async def _finish_despite_cancel_request[T](
        self, operation: Coroutine[Any, Any, T]
    ) -> T:
        task = asyncio.ensure_future(operation)
        while True:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.cancelled():
                    raise
                if self._client_connection_closed():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    raise
                if (current := asyncio.current_task()) is not None:
                    current.uncancel()

    async def _host_resources(self) -> AppServerHost:
        if self._passive_host is not None:
            return self._passive_host
        async with self._passive_host_lock:
            if self._passive_host is None:
                self._passive_host = await self._harness_host.connect(
                    LocalHarnessOptions(
                        client=self._client_descriptor(),
                        session_options=SessionOptions(cwd=str(Path.cwd())),
                    )
                )
        return self._passive_host

    async def _rebind_credentials(self) -> None:
        from vibe.setup.auth._auth_mechanism import resolve_cli_auth_mechanism

        resolved = await asyncio.to_thread(resolve_cli_auth_mechanism, entrypoint="acp")
        self._harness_host.rebind_credentials(resolved)

    async def _load_onboarding_context(self) -> OnboardingContext:
        await self._host_resources()
        if self._onboarding_contexts is None:
            self._onboarding_contexts = OnboardingContextReader(
                org_config=self._harness_host.services.org_config,
                model_catalog=self._harness_host.services.model_catalog,
                experiments=self._harness_host.services.experiments,
                session_configs=self._harness_host.services.session_configs,
                credentials=self._harness_host.process_credentials(),
            )
        return await self._onboarding_contexts.load()

    @override
    async def ext_method(self, method: str, params: Any) -> Any:
        del params
        raise NotImplementedMethodError(method)

    @override
    async def ext_notification(self, method: str, params: Any) -> None:
        del method, params

    async def close(self) -> None:
        states = list(self.sessions.values())
        self.sessions.clear()
        for state in states:
            state.closing = True
            state.session.closing = True
            self._fail_held_prompts(state, "Server shutting down")
            self._cancel_pending_client_requests(state)
            if state.active_turn_task is not None and not state.active_turn_task.done():
                state.active_turn_task.cancel()
        if states:
            await asyncio.gather(
                *(state.session.close() for state in states), return_exceptions=True
            )
        await self._auth.aclose()
        if self._passive_host is not None:
            await self._passive_host.close()
            self._passive_host = None
        await self._harness_host.close()
