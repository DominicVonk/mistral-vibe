from __future__ import annotations

import base64
import binascii
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
import difflib
from pathlib import Path
from typing import Literal, assert_never, cast

from acp.experimental.v2 import schema as v2
from pydantic import AnyUrl, BaseModel, JsonValue, TypeAdapter, ValidationError

from vibe.acp.commands.registry import AcpCommand
from vibe.acp.exceptions import (
    INTERNAL_ERROR,
    InvalidImageAttachmentError,
    InvalidRequestError,
)
from vibe.acp.utils import ToolOption, build_permission_options
from vibe.app_server.config import ConfigView
from vibe.app_server.events import (
    AppServerEvent,
    HistoryEntryAdded,
    HistoryEntryUpdated,
    SessionUpdated,
)
from vibe.app_server.models import (
    AccountView,
    AgentSummary,
    AgentType,
    ApprovalCallbackDetail,
    ApprovalPolicySummary,
    ArchivedSessionStatus,
    BlockedEffectState,
    BlockedSessionStatus,
    CancelledEffectState,
    CompletedEffectState,
    ContentBlock as AppServerContentBlock,
    EffectDetail,
    FailedEffectState,
    FailedSessionStatus,
    FileEditEffectBatchInput,
    FileEditEffectDetail,
    FileEditEffectInput,
    FileEditEffectOutput,
    FileImageSource,
    FileReadEffectDetail,
    FileReadEffectInput,
    FileReadEffectOutput,
    FileSearchEffectDetail,
    FileSearchEffectInput,
    FileSearchEffectOutput,
    FileWriteEffectDetail,
    FileWriteEffectInput,
    FileWriteEffectOutput,
    GoalNoticeDetail,
    HookNoticeDetail,
    IdleSessionStatus,
    ImageAttachment,
    ImageContentBlock as AppServerImageContentBlock,
    InlineImageSource,
    PendingEffectState,
    PublicCheckpointEntry,
    PublicChildSession,
    PublicEffectEntry,
    PublicEntryGenerationStatus,
    PublicHistoryEntry,
    PublicMessageEntry,
    PublicNoticeEntry,
    PublicReasoningEntry,
    PublicSession,
    PublicSessionState,
    ResourceContentBlock as AppServerResourceContentBlock,
    RunningEffectState,
    RunningSessionStatus,
    ScheduledLoopFiredNoticeDetail,
    SessionTitleUpdatedNoticeDetail,
    ShellEffectDetail,
    ShellEffectOutput,
    SkillEffectDetail,
    SkillEffectInput,
    SkillEffectOutput,
    SkillSummary,
    SkippedEffectState,
    SubagentEffectDetail,
    SubagentEffectOutput,
    TextContentBlock as AppServerTextContentBlock,
    TodoEffectDetail,
    TodoEffectInput,
    TodoEffectItem,
    TodoEffectOutput,
    UnreadableEntryNoticeDetail,
    WebSearchEffectDetail,
    WebSearchEffectInput,
    effect_input_json,
)
from vibe.app_server.protocol import (
    SessionMCPHttpServer,
    SessionMCPServer,
    SessionMCPStdioServer,
)
from vibe.questions import UserAnswer, UserQuestionRequest
from vibe.user_content import (
    UserBlobResource,
    UserResource,
    UserResourceLink,
    UserTextResource,
)
from vibe.utils.images import (
    MAX_IMAGE_BYTES,
    MAX_IMAGES_PER_MESSAGE,
    image_too_large_message,
)
from vibe.utils.io import normalize_edit_strings
from vibe.utils.tool_presentation import ToolEffectKind

type V2ConfigOption = (
    v2.SelectSessionConfigOption
    | v2.BooleanSessionConfigOption
    | v2.OtherSessionConfigOption
)
type V2AvailableCommand = v2.SlashCommand | v2.SkillCommand | v2.OtherAvailableCommand
type V2ToolKind = (
    Literal[
        "read",
        "edit",
        "delete",
        "move",
        "search",
        "execute",
        "think",
        "fetch",
        "switch_mode",
        "other",
    ]
    | str
)
type V2ToolCallStatus = (
    Literal["pending", "in_progress", "completed", "failed", "cancelled"] | str
)
type V2ToolCallContent = (
    v2.ContentToolCallContent
    | v2.DiffToolCallContent
    | v2.TerminalToolCallContent
    | v2.SessionToolCallContent
    | v2.OtherToolCallContent
)
type V2McpServer = (
    v2.HttpMcpServer | v2.AcpMcpServer | v2.StdioMcpServer | v2.OtherMcpServer
)

_ANY_URL = TypeAdapter(AnyUrl)

_IMAGE_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
}

_TOOL_KINDS: dict[ToolEffectKind, V2ToolKind] = {
    ToolEffectKind.TOOL: "other",
    ToolEffectKind.SHELL: "execute",
    ToolEffectKind.FILE_EDIT: "edit",
    ToolEffectKind.FILE_SEARCH: "search",
    ToolEffectKind.FILE_READ: "read",
    ToolEffectKind.TODO: "other",
    ToolEffectKind.FILE_WRITE: "edit",
    ToolEffectKind.USER_QUESTION: "other",
    ToolEffectKind.WEB_SEARCH: "search",
    ToolEffectKind.WEB_FETCH: "fetch",
    ToolEffectKind.SKILL: "read",
    ToolEffectKind.SUBAGENT: "think",
    ToolEffectKind.WORKTREE: "other",
    ToolEffectKind.PROCESS: "execute",
    ToolEffectKind.SCRATCHPAD: "other",
}

_JOURNAL_ONLY_CHECKPOINT_KINDS = frozenset({"agent_change"})
_QUOTA_EXCEEDED_PERCENT = 100.0
_QUOTA_WARNING_PERCENT = 80.0


@dataclass(frozen=True, slots=True)
class V2ProjectedPrompt:
    text: str
    images: list[ImageAttachment]
    resources: list[UserResource]
    title_content: list[AppServerContentBlock]
    skill_names: tuple[str, ...]


def parse_iso_aware_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def epoch_ms_to_datetime(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=UTC)


def _as_any_url(raw: str) -> AnyUrl | None:
    try:
        return _ANY_URL.validate_python(raw)
    except ValidationError:
        path = Path(raw)
        if path.is_absolute():
            with_uri = path.as_uri()
            try:
                return _ANY_URL.validate_python(with_uri)
            except ValidationError:
                return None
        return None


def _extract_v2_image_attachments(
    blocks: Sequence[v2.ContentBlock],
) -> list[ImageAttachment]:
    image_blocks = [
        block for block in blocks if isinstance(block, v2.ImageContentBlock)
    ]
    if len(image_blocks) > MAX_IMAGES_PER_MESSAGE:
        raise InvalidImageAttachmentError(
            f"Too many images: {len(image_blocks)} > {MAX_IMAGES_PER_MESSAGE}",
            reason="too_many",
        )
    attachments: list[ImageAttachment] = []
    for block in image_blocks:
        ext = _IMAGE_EXTENSIONS.get(block.mime_type)
        if ext is None:
            raise InvalidImageAttachmentError(
                f"Unsupported image mime type: {block.mime_type}", reason="wrong_type"
            )
        try:
            decoded = base64.b64decode(block.data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidImageAttachmentError(
                f"Invalid base64 image data: {exc}", reason="invalid_base64"
            ) from exc
        if len(decoded) > MAX_IMAGE_BYTES:
            raise InvalidImageAttachmentError(
                image_too_large_message(len(decoded)), reason="too_large"
            )
        alias = Path(str(block.uri)).name if block.uri else f"pasted-image{ext}"
        attachments.append(
            ImageAttachment(
                source=InlineImageSource(data=block.data),
                alias=alias,
                mime_type=block.mime_type,
            )
        )
    return attachments


def _project_v2_embedded_resource(
    block: v2.EmbeddedResourceContentBlock,
) -> UserTextResource | UserBlobResource:
    match block.resource:
        case v2.TextResourceContents():
            return UserTextResource(
                uri=str(block.resource.uri),
                media_type=block.resource.mime_type,
                text=block.resource.text,
            )
        case v2.BlobResourceContents():
            return UserBlobResource(
                uri=str(block.resource.uri),
                media_type=block.resource.mime_type,
                blob=block.resource.blob,
            )
        case _:
            raise InvalidRequestError("Unsupported embedded resource content block")


def _is_automatic_block(block: v2.ContentBlock) -> bool:
    meta = getattr(block, "field_meta", None)
    return isinstance(meta, dict) and bool(meta.get("automatic"))


def project_v2_prompt(
    blocks: Sequence[v2.ContentBlock], *, available_skills: Sequence[SkillSummary] = ()
) -> V2ProjectedPrompt:
    for block in blocks:
        if isinstance(block, v2.OtherContentBlock):
            raise InvalidRequestError(
                f"Unsupported ACP v2 content block: {block.type!r}"
            )
    invocable = {
        skill.name.casefold(): skill.name
        for skill in available_skills
        if skill.user_invocable
    }
    automatic = [block for block in blocks if _is_automatic_block(block)]
    ordered = [block for block in blocks if block not in automatic] + automatic
    text: list[str] = []
    resources: list[UserResource] = []
    title_content: list[AppServerContentBlock] = []
    skill_names: list[str] = []

    for block in ordered:
        include_in_title = block not in automatic
        match block:
            case v2.TextContentBlock():
                text.append(block.text)
                if include_in_title:
                    title_content.append(AppServerTextContentBlock(text=block.text))
            case v2.EmbeddedResourceContentBlock():
                resource = _project_v2_embedded_resource(block)
                resources.append(resource)
                if include_in_title:
                    title_content.append(
                        AppServerResourceContentBlock(resource=resource)
                    )
            case v2.ResourceContentBlock():
                uri_text = str(block.uri)
                resource = UserResourceLink(
                    uri=uri_text,
                    name=block.name,
                    title=block.title,
                    description=block.description,
                    media_type=block.mime_type,
                    size=block.size,
                )
                resources.append(resource)
                if include_in_title:
                    title_content.append(
                        AppServerResourceContentBlock(resource=resource)
                    )
            case v2.ImageContentBlock():
                continue
            case v2.SkillContentBlock():
                canonical = invocable.get(block.name.casefold())
                if canonical is None:
                    raise InvalidRequestError(f"Unknown skill: {block.name!r}")
                skill_names.append(canonical)
                invocation = f"/{canonical}"
                text.append(invocation)
                if include_in_title:
                    title_content.append(AppServerTextContentBlock(text=invocation))
            case _:
                raise InvalidRequestError(
                    f"Unsupported ACP v2 content block: {block.type!r}"
                )

    return V2ProjectedPrompt(
        text="\n\n".join(text),
        images=_extract_v2_image_attachments(ordered),
        resources=resources,
        title_content=title_content,
        skill_names=tuple(skill_names),
    )


def project_v2_mcp_servers(
    servers: Sequence[V2McpServer], cwd: Path
) -> list[SessionMCPServer]:
    seen_names: set[str] = set()
    projected: list[SessionMCPServer] = []
    for server in servers:
        match server:
            case v2.HttpMcpServer():
                if not server.name or server.name in seen_names:
                    raise InvalidRequestError(
                        f"Duplicate or empty MCP server name: {server.name!r}"
                    )
                seen_names.add(server.name)
                projected.append(
                    SessionMCPHttpServer(
                        transport="streamable-http",
                        name=server.name,
                        url=str(server.url),
                        headers={
                            header.name: header.value
                            for header in (server.headers or ())
                        },
                    )
                )
            case v2.StdioMcpServer():
                if not server.name or server.name in seen_names:
                    raise InvalidRequestError(
                        f"Duplicate or empty MCP server name: {server.name!r}"
                    )
                if not Path(server.command).is_absolute():
                    raise InvalidRequestError(
                        f"MCP stdio command must be an absolute path: {server.command!r}"
                    )
                seen_names.add(server.name)
                projected.append(
                    SessionMCPStdioServer(
                        name=server.name,
                        command=server.command,
                        args=list(server.args or ()),
                        env={
                            variable.name: variable.value
                            for variable in (server.env or ())
                        },
                        cwd=str(cwd),
                    )
                )
            case v2.AcpMcpServer():
                raise InvalidRequestError(
                    f"MCP server {server.name!r} uses unsupported ACP transport"
                )
            case _:
                raise InvalidRequestError(
                    f"Unsupported MCP server transport: {server.type!r}"
                )
    return projected


def v2_notice_update(
    severity: Literal["info", "warning", "error"],
    title: str,
    description: str | None = None,
) -> v2.SessionNotice:
    if description is not None:
        return v2.SessionNotice(
            severity=severity, title=title.strip() or "Notice", description=description
        )
    return v2.SessionNotice(severity=severity, title=title.strip() or "Notice")


def v2_entity_from_update(update: v2.SessionUpdate) -> tuple[str, str] | None:
    result: tuple[str, str] | None = None
    match update:
        case (
            v2.UserMessageUpdate(message_id=mid) | v2.UserMessageChunk(message_id=mid)
        ) if mid:
            result = ("user_message", mid)
        case (
            v2.AgentMessageUpdate(message_id=mid) | v2.AgentMessageChunk(message_id=mid)
        ) if mid:
            result = ("agent_message", mid)
        case (
            v2.AgentThoughtUpdate(message_id=mid) | v2.AgentThoughtChunk(message_id=mid)
        ) if mid:
            result = ("agent_thought", mid)
        case (
            v2.SessionMessageUpdate(message_id=mid)
            | v2.SessionMessageChunkUpdate(message_id=mid)
        ) if mid:
            result = ("session_message", mid)
        case (
            v2.SessionToolCallUpdate(tool_call_id=tid)
            | v2.ToolCallContentChunkUpdate(tool_call_id=tid)
        ) if tid:
            result = ("tool_call", tid)
        case v2.SessionCompactionUpdate(compaction_id=cid) if cid:
            result = ("compaction", cid)
    return result


def build_v2_fork_cursor_update(
    user_entry_id: str, entity_type: str, entity_id: str
) -> v2.SessionCursorUpdate | None:
    anchor: (
        v2.UserMessageCursorAnchor
        | v2.AgentMessageCursorAnchor
        | v2.AgentThoughtCursorAnchor
        | v2.SessionMessageCursorAnchor
        | v2.ToolCallCursorAnchor
        | v2.CompactionCursorAnchor
        | None
    )
    match entity_type:
        case "user_message":
            anchor = v2.UserMessageCursorAnchor(message_id=entity_id, position="after")
        case "agent_message":
            anchor = v2.AgentMessageCursorAnchor(message_id=entity_id, position="after")
        case "agent_thought":
            anchor = v2.AgentThoughtCursorAnchor(message_id=entity_id, position="after")
        case "session_message":
            anchor = v2.SessionMessageCursorAnchor(
                message_id=entity_id, position="after"
            )
        case "tool_call":
            anchor = v2.ToolCallCursorAnchor(tool_call_id=entity_id, position="after")
        case "compaction":
            anchor = v2.CompactionCursorAnchor(
                compaction_id=entity_id, position="after"
            )
        case _:
            anchor = None
    if anchor is None:
        return None
    return v2.SessionCursorUpdate(
        cursor_id=f"turn:{user_entry_id}",
        capabilities=v2.CursorCapabilities(fork=v2.CursorForkCapabilities()),
        anchor=anchor,
    )


def build_v2_rewind_cursor_update(user_entry_id: str) -> v2.SessionCursorUpdate:
    return v2.SessionCursorUpdate(
        cursor_id=f"rewind:{user_entry_id}",
        capabilities=v2.CursorCapabilities(rewind=v2.CursorRewindCapabilities()),
        anchor=v2.UserMessageCursorAnchor(message_id=user_entry_id, position="before"),
    )


def v2_subagent_update_for_child(
    child: PublicChildSession,
    *,
    cwd: str | None = None,
    additional_directories: list[str] | None = None,
) -> v2.SessionSubagentUpdate:
    state: v2.RunningState | v2.RequiresActionState | v2.IdleState
    match child.status:
        case RunningSessionStatus():
            state = v2.RunningState()
        case BlockedSessionStatus():
            state = v2.RequiresActionState()
        case FailedSessionStatus(message=message):
            state = v2.IdleState(
                stop_reason="error",
                error=v2.Error(
                    code=INTERNAL_ERROR, message=message or "Subagent failed"
                ),
            )
        case IdleSessionStatus() | ArchivedSessionStatus():
            state = v2.IdleState(stop_reason="end_turn")
        case _:
            state = v2.IdleState()
    abs_cwd = cwd if cwd and Path(cwd).is_absolute() else None
    abs_dirs = (
        [entry for entry in additional_directories if Path(entry).is_absolute()]
        if additional_directories
        else None
    )
    return v2.SessionSubagentUpdate(
        session_id=child.id,
        title=child.name or child.agent_type or None,
        description=child.agent_type or None,
        capabilities=v2.SubagentSessionCapabilities(),
        state=state,
        cwd=abs_cwd,
        additional_directories=abs_dirs or None,
    )


def v2_display_title(session: PublicSession) -> str | None:
    return session.title or session.preview or None


def v2_session_info_update(
    title: str | None, updated_at: datetime | None
) -> v2.SessionInfoUpdate:
    if title is not None and updated_at is not None:
        return v2.SessionInfoUpdate(title=title, updated_at=updated_at)
    if title is not None:
        return v2.SessionInfoUpdate(title=title)
    if updated_at is not None:
        return v2.SessionInfoUpdate(updated_at=updated_at)
    return v2.SessionInfoUpdate()


def v2_replay_session_updates(
    state: PublicSessionState,
    *,
    include_rewind_cursors: bool,
    fork_cursors_out: dict[str, str] | None = None,
    rewind_cursors_out: dict[str, str] | None = None,
    cursor_order_out: list[tuple[str, str]] | None = None,
    announced_children_out: set[str] | None = None,
) -> list[v2.SessionUpdate]:
    updates: list[v2.SessionUpdate] = []
    announced_children: set[str] = set()
    for child in state.child_sessions:
        updates.append(
            v2_subagent_update_for_child(
                child,
                cwd=state.session.cwd,
                additional_directories=state.session.workspace_roots,
            )
        )
        announced_children.add(child.id)
    if announced_children_out is not None:
        announced_children_out.update(announced_children)

    seen_entities: set[tuple[str, str]] = set()
    current_user_id: str | None = None
    last_turn_entity: tuple[str, str] | None = None

    def flush_turn_cursor() -> None:
        nonlocal last_turn_entity
        if current_user_id is None or last_turn_entity is None:
            return
        cursor = build_v2_fork_cursor_update(
            current_user_id, last_turn_entity[0], last_turn_entity[1]
        )
        if cursor is not None:
            updates.append(cursor)
            if fork_cursors_out is not None:
                fork_cursors_out[cursor.cursor_id] = current_user_id
            if cursor_order_out is not None:
                cursor_order_out.append((current_user_id, cursor.cursor_id))
        last_turn_entity = None

    for entry in state.history or []:
        if isinstance(entry, PublicNoticeEntry) and isinstance(
            entry.detail, SessionTitleUpdatedNoticeDetail
        ):
            continue
        if isinstance(entry, PublicMessageEntry) and entry.role == "user":
            flush_turn_cursor()
            current_user_id = entry.id
        if (
            isinstance(entry, PublicEffectEntry)
            and isinstance(entry.detail, SubagentEffectDetail)
            and entry.detail.child_session_id is not None
            and entry.detail.child_session_id not in announced_children
        ):
            child_id = entry.detail.child_session_id
            agent_label = entry.detail.input.agent if entry.detail.input else None
            abs_cwd = (
                state.session.cwd
                if state.session.cwd and Path(state.session.cwd).is_absolute()
                else None
            )
            updates.append(
                v2.SessionSubagentUpdate(
                    session_id=child_id,
                    title=agent_label or entry.title,
                    description=agent_label,
                    capabilities=v2.SubagentSessionCapabilities(),
                    state=v2.IdleState(stop_reason="end_turn"),
                    cwd=abs_cwd,
                )
            )
            announced_children.add(child_id)
            if announced_children_out is not None:
                announced_children_out.add(child_id)

        entry_updates = _replay_history_entry(
            entry, announced_children=announced_children
        )
        for update in entry_updates:
            updates.append(update)
            entity = v2_entity_from_update(update)
            if entity is not None and entity not in seen_entities:
                seen_entities.add(entity)
                last_turn_entity = entity
        if (
            include_rewind_cursors
            and isinstance(entry, PublicMessageEntry)
            and entry.role == "user"
            and ("user_message", entry.id) in seen_entities
        ):
            rewind_cursor = build_v2_rewind_cursor_update(entry.id)
            updates.append(rewind_cursor)
            if rewind_cursors_out is not None:
                rewind_cursors_out[rewind_cursor.cursor_id] = entry.id
            if cursor_order_out is not None:
                cursor_order_out.append((entry.id, rewind_cursor.cursor_id))
    flush_turn_cursor()
    return updates


def v2_updates_for_event(
    event: AppServerEvent,
    *,
    omit_user_message_id: str | None = None,
    announced_children: set[str] | None = None,
) -> list[v2.SessionUpdate]:
    updates: list[v2.SessionUpdate] = []
    match event:
        case HistoryEntryAdded(entry=entry) | HistoryEntryUpdated(entry=entry) if (
            _is_user_message(entry, omit_user_message_id)
        ):
            pass
        case HistoryEntryAdded(entry=entry):
            if not (
                isinstance(entry, PublicNoticeEntry)
                and isinstance(entry.detail, SessionTitleUpdatedNoticeDetail)
            ):
                updates = _replay_history_entry(
                    entry, announced_children=announced_children
                )
        case HistoryEntryUpdated(previous=previous, entry=entry):
            updates = _updated_entry_updates(
                previous, entry, announced_children=announced_children
            )
        case SessionUpdated(previous=previous, session=session):
            display_title = v2_display_title(session)
            if v2_display_title(previous) != display_title:
                updates = [
                    v2_session_info_update(
                        display_title, epoch_ms_to_datetime(session.updated_at)
                    )
                ]
    return updates


def _is_user_message(entry: PublicHistoryEntry, message_id: str | None) -> bool:
    return (
        message_id is not None
        and isinstance(entry, PublicMessageEntry)
        and entry.role == "user"
        and entry.id == message_id
    )


def _replay_history_entry(
    entry: PublicHistoryEntry, *, announced_children: set[str] | None = None
) -> list[v2.SessionUpdate]:
    match entry:
        case PublicMessageEntry():
            return _whole_message_updates(entry)
        case PublicReasoningEntry():
            return _whole_reasoning_updates(entry)
        case PublicEffectEntry():
            return _effect_replay_updates(entry, announced_children=announced_children)
        case PublicCheckpointEntry():
            return _checkpoint_updates(entry)
        case PublicNoticeEntry():
            return _notice_updates(entry)
        case _:
            return []


def _updated_entry_updates(
    previous: PublicHistoryEntry,
    entry: PublicHistoryEntry,
    *,
    announced_children: set[str] | None = None,
) -> list[v2.SessionUpdate]:
    updates: list[v2.SessionUpdate] = []
    if isinstance(previous, PublicMessageEntry) and isinstance(
        entry, PublicMessageEntry
    ):
        if delta := _text_delta(previous.text, entry.text):
            block = v2.TextContentBlock(text=delta)
            updates = [
                v2.UserMessageChunk(message_id=entry.id, content=block)
                if entry.role == "user"
                else v2.AgentMessageChunk(message_id=entry.id, content=block)
            ]
    elif isinstance(previous, PublicReasoningEntry) and isinstance(
        entry, PublicReasoningEntry
    ):
        if delta := _text_delta(previous.text, entry.text):
            updates = [
                v2.AgentThoughtChunk(
                    message_id=entry.id, content=v2.TextContentBlock(text=delta)
                )
            ]
    elif isinstance(previous, PublicEffectEntry) and isinstance(
        entry, PublicEffectEntry
    ):
        updates = _effect_progress_updates(
            previous, entry, announced_children=announced_children
        )
    elif isinstance(previous, PublicCheckpointEntry) and isinstance(
        entry, PublicCheckpointEntry
    ):
        updates = _checkpoint_updates(entry)
    return updates


def _message_content_blocks(entry: PublicMessageEntry) -> list[v2.ContentBlock]:
    blocks: list[v2.ContentBlock] = []
    for block in entry.content:
        match block:
            case AppServerTextContentBlock(text=block_text) if block_text:
                blocks.append(v2.TextContentBlock(text=block_text))
            case AppServerImageContentBlock(attachment=attachment):
                source = attachment.source
                if isinstance(source, InlineImageSource):
                    blocks.append(
                        v2.ImageContentBlock(
                            data=source.data, mime_type=attachment.mime_type
                        )
                    )
                elif isinstance(source, FileImageSource):
                    if (uri := _as_any_url(source.path)) is not None:
                        blocks.append(
                            v2.ResourceContentBlock(
                                name=attachment.alias,
                                uri=uri,
                                mime_type=attachment.mime_type,
                            )
                        )
            case AppServerResourceContentBlock(resource=resource):
                projected = _project_app_resource_to_v2(resource)
                if projected is not None:
                    blocks.append(projected)
    return blocks


def _project_app_resource_to_v2(
    resource: UserResource,
) -> v2.EmbeddedResourceContentBlock | v2.ResourceContentBlock | None:
    match resource:
        case UserTextResource():
            if (uri := _as_any_url(resource.uri)) is None:
                return None
            return v2.EmbeddedResourceContentBlock(
                resource=v2.TextResourceContents(
                    uri=uri, mime_type=resource.media_type, text=resource.text
                )
            )
        case UserBlobResource():
            if (uri := _as_any_url(resource.uri)) is None:
                return None
            return v2.EmbeddedResourceContentBlock(
                resource=v2.BlobResourceContents(
                    uri=uri, mime_type=resource.media_type, blob=resource.blob
                )
            )
        case UserResourceLink():
            if (uri := _as_any_url(resource.uri)) is None:
                return None
            return v2.ResourceContentBlock(
                name=resource.name or resource.title or resource.uri,
                uri=uri,
                title=resource.title,
                description=resource.description,
                mime_type=resource.media_type,
                size=resource.size,
            )
        case _:
            assert_never(resource)


def _whole_message_updates(entry: PublicMessageEntry) -> list[v2.SessionUpdate]:
    blocks = _message_content_blocks(entry)
    if not blocks:
        return []
    if entry.role == "user":
        return [v2.UserMessageUpdate(message_id=entry.id, content=blocks)]
    return [v2.AgentMessageUpdate(message_id=entry.id, content=blocks)]


def _whole_reasoning_updates(entry: PublicReasoningEntry) -> list[v2.SessionUpdate]:
    if not entry.text:
        return []
    return [
        v2.AgentThoughtUpdate(
            message_id=entry.id, content=[v2.TextContentBlock(text=entry.text)]
        )
    ]


def _notice_updates(entry: PublicNoticeEntry) -> list[v2.SessionUpdate]:
    match entry.detail:
        case SessionTitleUpdatedNoticeDetail(title=title):
            return [
                v2_session_info_update(title, epoch_ms_to_datetime(entry.updated_at))
            ]
        case HookNoticeDetail() as detail:
            if (
                detail.kind != "hook_completed"
                or not detail.hook_name
                or not detail.content
            ):
                return []
            return [
                v2.AgentThoughtUpdate(
                    message_id=entry.id,
                    content=[
                        v2.TextContentBlock(
                            text=f"[{detail.hook_name}] {detail.content}"
                        )
                    ],
                )
            ]
        case (
            GoalNoticeDetail()
            | ScheduledLoopFiredNoticeDetail()
            | UnreadableEntryNoticeDetail()
        ) if entry.message.strip():
            return [v2_notice_update(entry.level, entry.message)]
        case _:
            return []


def _checkpoint_updates(entry: PublicCheckpointEntry) -> list[v2.SessionUpdate]:
    if entry.kind in _JOURNAL_ONLY_CHECKPOINT_KINDS:
        return []
    if entry.kind == "compaction":
        status: Literal["in_progress", "completed"] = (
            "completed"
            if entry.generation_status is PublicEntryGenerationStatus.COMPLETED
            else "in_progress"
        )
        return [
            v2.SessionCompactionUpdate(
                compaction_id=entry.id,
                status=status,
                summary=(
                    [v2.TextContentBlock(text=entry.message)] if entry.message else None
                ),
                field_meta={"checkpoint_kind": entry.kind},
            )
        ]
    return [
        v2.SessionToolCallUpdate(
            tool_call_id=entry.id,
            title=entry.message or entry.kind.replace("_", " ").capitalize(),
            kind="think",
            status=(
                "completed"
                if entry.generation_status is PublicEntryGenerationStatus.COMPLETED
                else "in_progress"
            ),
            content=(
                [_text_tool_content(entry.message)]
                if entry.message is not None
                else None
            ),
            raw_input=entry.details,
            field_meta={"checkpoint_kind": entry.kind},
        )
    ]


def _effect_replay_updates(
    entry: PublicEffectEntry, *, announced_children: set[str] | None = None
) -> list[v2.SessionUpdate]:
    updates: list[v2.SessionUpdate] = [
        v2.SessionToolCallUpdate(
            tool_call_id=entry.id,
            title=entry.detail.display.summary
            or entry.title
            or _tool_name(entry.detail),
            name=_tool_name(entry.detail),
            kind=_TOOL_KINDS[entry.detail.kind],
            status=_effect_status(entry),
            content=_replayed_effect_content(
                entry, announced_children=announced_children
            ),
            locations=_effect_locations(entry),
            raw_input=effect_input_json(entry.detail),
            raw_output=_raw_output(entry),
            field_meta=_effect_meta(entry),
        )
    ]
    if plan := _plan_update(entry):
        updates.append(plan)
    return updates


def _effect_progress_updates(
    previous: PublicEffectEntry,
    entry: PublicEffectEntry,
    *,
    announced_children: set[str] | None = None,
) -> list[v2.SessionUpdate]:
    previous_output = _output_text(previous)
    output = _output_text(entry)
    output_delta = _text_delta(previous_output, output)
    became_terminal = (
        previous.generation_status is PublicEntryGenerationStatus.IN_PROGRESS
        and entry.generation_status is PublicEntryGenerationStatus.COMPLETED
    )
    running = entry.generation_status is PublicEntryGenerationStatus.IN_PROGRESS
    if (
        (became_terminal or running)
        and isinstance(entry.detail, ShellEffectDetail)
        and previous_output
        and not output.startswith(previous_output)
    ):
        output_delta = ""
    state_changed = previous.state.status != entry.state.status
    detail_changed = previous.detail != entry.detail

    updates: list[v2.SessionUpdate] = []
    if output_delta:
        updates.append(
            v2.ToolCallContentChunkUpdate(
                tool_call_id=entry.id, content=_text_tool_content(output_delta)
            )
        )

    extra_content: list[V2ToolCallContent] = []
    if became_terminal or state_changed:
        extra_content.extend(_result_effect_content(entry, output_delta))
    if detail_changed:
        extra_content.extend(_call_effect_content(entry.detail) or [])
    if (
        child_session_id := _newly_linked_child_session_id(
            previous, entry, announced_children=announced_children
        )
    ) is not None:
        extra_content.append(v2.SessionToolCallContent(session_id=child_session_id))

    if became_terminal or state_changed or detail_changed or extra_content:
        updates.append(
            v2.SessionToolCallUpdate(
                tool_call_id=entry.id,
                title=(
                    (entry.detail.display.summary or entry.title)
                    if detail_changed
                    else None
                ),
                name=_tool_name(entry.detail) if detail_changed else None,
                kind=_TOOL_KINDS[entry.detail.kind],
                status=_effect_status(entry),
                content=extra_content or None,
                locations=(
                    _effect_locations(entry)
                    if detail_changed or became_terminal or state_changed
                    else None
                ),
                raw_input=effect_input_json(entry.detail) if detail_changed else None,
                raw_output=(
                    _raw_output(entry) if became_terminal or state_changed else None
                ),
                field_meta=_effect_meta(entry),
            )
        )
    if (plan := _plan_update(entry)) is not None and (became_terminal or state_changed):
        updates.append(plan)
    return updates


def _newly_linked_child_session_id(
    previous: PublicEffectEntry,
    entry: PublicEffectEntry,
    *,
    announced_children: set[str] | None,
) -> str | None:
    if not isinstance(entry.detail, SubagentEffectDetail):
        return None
    child_id = entry.detail.child_session_id
    if child_id is None:
        return None
    if (
        isinstance(previous.detail, SubagentEffectDetail)
        and previous.detail.child_session_id == child_id
    ):
        return None
    if announced_children is not None and child_id not in announced_children:
        return None
    return child_id


def _replayed_effect_content(
    entry: PublicEffectEntry, *, announced_children: set[str] | None = None
) -> list[V2ToolCallContent] | None:
    if entry.generation_status is PublicEntryGenerationStatus.IN_PROGRESS:
        content: list[V2ToolCallContent] = _call_effect_content(entry.detail) or []
        if output := _output_text(entry):
            content.append(_text_tool_content(output))
    else:
        output = _output_text(entry)
        content = _result_effect_content(entry, output)
        if output:
            content.insert(0, _text_tool_content(output))
    if (
        isinstance(entry.detail, SubagentEffectDetail)
        and entry.detail.child_session_id is not None
        and (
            announced_children is None
            or entry.detail.child_session_id in announced_children
        )
    ):
        content.append(
            v2.SessionToolCallContent(session_id=entry.detail.child_session_id)
        )
    return content or None


def _build_diff_content(
    raw_path: str, old_text: str | None, new_text: str
) -> V2ToolCallContent:
    abs_path = _resolved_path(raw_path)
    if abs_path is None:
        return _text_tool_content(new_text)
    if old_text is None:
        change: v2.AddDiffChange | v2.ModifyDiffChange = v2.AddDiffChange(
            path=abs_path, file_type="text"
        )
        old_lines: list[str] = []
        from_header = "/dev/null"
        mode_line = "new file mode 100644\n"
    else:
        change = v2.ModifyDiffChange(path=abs_path, file_type="text")
        old_lines = old_text.splitlines(keepends=True)
        from_header = abs_path
        mode_line = ""
    new_lines = new_text.splitlines(keepends=True)
    unified = "".join(
        difflib.unified_diff(
            old_lines, new_lines, fromfile=from_header, tofile=abs_path, n=3
        )
    )
    patch = (
        v2.DiffPatch(
            format="git_patch",
            text=f"diff --git {abs_path} {abs_path}\n{mode_line}{unified}",
        )
        if unified
        else None
    )
    return v2.DiffToolCallContent(changes=[change], patch=patch)


def _result_effect_content(
    entry: PublicEffectEntry, output_delta: str
) -> list[V2ToolCallContent]:
    content: list[V2ToolCallContent] = []
    match entry.detail:
        case ShellEffectDetail() if isinstance(entry.state, CompletedEffectState):
            return []
        case FileEditEffectDetail():
            if value := _effect_output(entry, FileEditEffectOutput):
                if value.occurrences:
                    content.extend(
                        _build_diff_content(
                            value.file, occurrence.old_text, occurrence.new_text
                        )
                        for occurrence in value.occurrences
                    )
                elif value.old_string is not None and value.new_string is not None:
                    content.append(
                        _build_diff_content(
                            value.file, value.old_string, value.new_string
                        )
                    )
        case FileWriteEffectDetail():
            if value := _effect_output(entry, FileWriteEffectOutput):
                content.append(
                    _build_diff_content(value.file_path, None, value.content)
                )
    display = _result_display_text(entry)
    if display and display != output_delta:
        content.append(_text_tool_content(display))
    return content


def _call_effect_content(detail: EffectDetail) -> list[V2ToolCallContent] | None:
    match detail:
        case FileEditEffectDetail(input=FileEditEffectInput() as value):
            old_text, new_text = normalize_edit_strings(
                value.old_string, value.new_string
            )
            return [_build_diff_content(value.file_path, old_text, new_text)]
        case FileEditEffectDetail(input=FileEditEffectBatchInput() as value):
            return [
                _build_diff_content(value.file_path, old_text, new_text)
                for old_text, new_text in (
                    normalize_edit_strings(change.old_string, change.new_string)
                    for change in value.changes
                )
            ]
        case FileWriteEffectDetail(input=FileWriteEffectInput() as value):
            return [_build_diff_content(value.file_path, None, value.content)]
    text = detail.display.content
    return [_text_tool_content(text)] if text else None


def _effect_locations(entry: PublicEffectEntry) -> list[v2.ToolCallLocation] | None:
    # ACP v2 (ACP-PATCH-217): every locations[].path must be an absolute native path.
    locations: list[v2.ToolCallLocation] | None = None
    match entry.detail:
        case FileEditEffectDetail(input=value) if value is not None:
            output = _effect_output(entry, FileEditEffectOutput)
            path = output.file if output is not None else value.file_path
            locations = _file_locations(path)
        case FileWriteEffectDetail(input=value) if value is not None:
            output = _effect_output(entry, FileWriteEffectOutput)
            path = output.file_path if output is not None else value.file_path
            locations = _file_locations(path)
        case FileSearchEffectDetail():
            output = _effect_output(entry, FileSearchEffectOutput)
            if output is not None:
                found = [
                    v2.ToolCallLocation(path=abs_path, line=match.line)
                    for match in output.parsed_matches
                    if (abs_path := _resolved_path(match.path)) is not None
                ]
                locations = found or None
        case FileReadEffectDetail(input=FileReadEffectInput() as value):
            output = _effect_output(entry, FileReadEffectOutput)
            raw_path = output.file_path if output is not None else value.file_path
            line = output.requested_offset if output is not None else value.offset
            abs_path = _resolved_path(raw_path)
            locations = (
                [v2.ToolCallLocation(path=abs_path, line=line)] if abs_path else None
            )
        case SkillEffectDetail():
            output = _effect_output(entry, SkillEffectOutput)
            if output is not None and output.skill_dir is not None:
                locations = _file_locations(output.skill_dir)
    return locations


def _file_locations(value: str) -> list[v2.ToolCallLocation] | None:
    path = _resolved_path(value)
    return [v2.ToolCallLocation(path=path)] if path is not None else None


def _resolved_path(value: str) -> str | None:
    try:
        resolved = Path(value).resolve()
    except (OSError, ValueError, RuntimeError):
        return None
    return str(resolved) if resolved.is_absolute() else None


def _effect_output[ModelT: BaseModel](
    entry: PublicEffectEntry, model_type: type[ModelT]
) -> ModelT | None:
    if not isinstance(entry.state, CompletedEffectState) or entry.state.output is None:
        return None
    return model_type.model_validate(entry.state.output)


def _todo_items(entry: PublicEffectEntry) -> list[TodoEffectItem]:
    if not isinstance(entry.detail, TodoEffectDetail):
        return []
    if output := _effect_output(entry, TodoEffectOutput):
        return output.todos
    if isinstance(entry.detail.input, TodoEffectInput):
        return entry.detail.input.todos or []
    return []


def _effect_status(entry: PublicEffectEntry) -> V2ToolCallStatus:
    state = entry.state
    if isinstance(state, PendingEffectState):
        return "pending"
    if isinstance(state, RunningEffectState | BlockedEffectState):
        return "in_progress"
    if isinstance(state, CompletedEffectState):
        if isinstance(entry.detail, SubagentEffectDetail):
            output = _effect_output(entry, SubagentEffectOutput)
            if output is not None and not output.completed:
                return "failed"
        return "completed"
    if isinstance(state, CancelledEffectState):
        return "cancelled"
    return "failed"


def _raw_output(entry: PublicEffectEntry) -> JsonValue:
    state = entry.state
    if isinstance(state, CompletedEffectState):
        return state.output
    if isinstance(state, FailedEffectState):
        if state.output is not None:
            return state.output
        return state.error.model_dump(mode="json", by_alias=True)
    if isinstance(state, CancelledEffectState | SkippedEffectState):
        return state.reason
    return None


def _output_text(entry: PublicEffectEntry) -> str:
    state = entry.state
    if isinstance(
        state,
        RunningEffectState
        | BlockedEffectState
        | CompletedEffectState
        | FailedEffectState
        | CancelledEffectState,
    ):
        return state.output_text
    return ""


def _result_display_text(entry: PublicEffectEntry) -> str:
    state = entry.state
    if isinstance(state, CompletedEffectState | FailedEffectState):
        return state.display.text
    if isinstance(state, CancelledEffectState) and state.display is not None:
        return state.display.text
    if isinstance(state, SkippedEffectState):
        return state.display.text
    return ""


def _tool_name(detail: EffectDetail) -> str:
    return {
        "file_system.read_file": "read_file",
        "file_system.write_file": "write_file",
        "file_system.edit": "edit",
        "file_system.bash": "bash",
        "skill.read": "skill",
    }.get(detail.tool_name, detail.tool_name)


def _tool_meta(detail: EffectDetail) -> dict[str, JsonValue]:
    return {"tool_name": _tool_name(detail), "effect_kind": detail.kind.value}


def _effect_meta(entry: PublicEffectEntry) -> dict[str, JsonValue]:
    meta = _tool_meta(entry.detail)
    match entry.detail:
        case ShellEffectDetail():
            output = _effect_output(entry, ShellEffectOutput)
            if output is not None and output.truncated:
                meta["output_truncated"] = True
        case FileSearchEffectDetail(input=FileSearchEffectInput() as value):
            meta.update(
                query=value.pattern,
                search_path=_resolved_path(value.path) or value.path,
            )
        case WebSearchEffectDetail(input=WebSearchEffectInput() as value):
            meta["query"] = value.query
        case SkillEffectDetail(input=SkillEffectInput() as value):
            output = _effect_output(entry, SkillEffectOutput)
            meta["skill_name"] = output.name if output is not None else value.name
        case SubagentEffectDetail(input=value):
            if value is not None:
                meta.update(agent=value.agent, task=value.task)
            if entry.detail.child_session_id is not None:
                meta["child_session_id"] = entry.detail.child_session_id
            if output := _effect_output(entry, SubagentEffectOutput):
                meta.update(turn_count=output.turns_used, response=output.response)
    return meta


def _plan_update(entry: PublicEffectEntry) -> v2.SessionPlanUpdate | None:
    if not isinstance(entry.detail, TodoEffectDetail):
        return None
    plan_entries: list[v2.PlanEntry] = []
    for item in _todo_items(entry):
        status = item.status.value
        if status == "cancelled":
            continue
        if status not in {"pending", "in_progress", "completed"}:
            status = "pending"
        plan_entries.append(
            v2.PlanEntry(
                content=item.content,
                status=cast(Literal["pending", "in_progress", "completed"], status),
                priority=cast(Literal["low", "medium", "high"], item.priority.value),
            )
        )
    return v2.SessionPlanUpdate(
        plan=v2.PlanUpdateItems(plan_id="todo", entries=plan_entries),
        field_meta={"effect_entry_id": entry.id},
    )


def _text_tool_content(text: str) -> v2.ContentToolCallContent:
    return v2.ContentToolCallContent(content=v2.TextContentBlock(text=text))


def _text_delta(previous: str, current: str) -> str:
    return current[len(previous) :] if current.startswith(previous) else current


def v2_config_options(
    policies: Sequence[ApprovalPolicySummary],
    active_policy: ApprovalPolicySummary,
    agents: Sequence[AgentSummary],
    active_agent: AgentSummary,
    config: ConfigView,
) -> list[V2ConfigOption]:
    effective_policies = list(policies)
    if all(policy.name != active_policy.name for policy in effective_policies):
        effective_policies.append(active_policy)
    options: list[V2ConfigOption] = [
        v2.SelectSessionConfigOption(
            config_id="mode",
            name="Session Mode",
            category="mode",
            current_value=active_policy.name,
            options=[
                v2.SessionConfigSelectOption(
                    value=policy.name,
                    name=policy.display_name,
                    description=policy.description,
                )
                for policy in effective_policies
            ],
        )
    ]
    primary_agents = [agent for agent in agents if agent.agent_type is AgentType.AGENT]
    if all(agent.name != active_agent.name for agent in primary_agents):
        primary_agents.append(active_agent)
    if len(primary_agents) > 1:
        options.append(
            v2.SelectSessionConfigOption(
                config_id="agent",
                name="Agent",
                current_value=active_agent.name,
                options=[
                    v2.SessionConfigSelectOption(
                        value=agent.name,
                        name=agent.display_name,
                        description=agent.description,
                    )
                    for agent in primary_agents
                ],
            )
        )
    model_choices = [
        v2.SessionConfigSelectOption(
            value=model.alias,
            name=model.display_name,
            description=model.name,
            field_meta={"thinking_levels": list(model.thinking_levels)},
        )
        for model in config.models
        if model.requires is None
    ]
    if all(choice.value != config.active_model.alias for choice in model_choices):
        model_choices.append(
            v2.SessionConfigSelectOption(
                value=config.active_model.alias,
                name=config.active_model.display_name,
                description=config.active_model.name,
            )
        )
    options.append(
        v2.SelectSessionConfigOption(
            config_id="model",
            name="Model",
            category="model",
            current_value=config.active_model.alias,
            options=model_choices,
        )
    )
    thinking_levels = list(config.active_model.thinking_levels)
    if config.active_model.thinking not in thinking_levels:
        thinking_levels.append(config.active_model.thinking)
    if thinking_levels:
        options.append(
            v2.SelectSessionConfigOption(
                config_id="thinking",
                name="Thinking",
                category="thought_level",
                current_value=config.active_model.thinking,
                options=[
                    v2.SessionConfigSelectOption(value=level, name=level.capitalize())
                    for level in thinking_levels
                ],
            )
        )
    return options


def v2_available_commands(
    commands: Sequence[AcpCommand],
    skills: Sequence[SkillSummary],
    *,
    include_skills: bool,
) -> list[V2AvailableCommand]:
    seen: set[str] = set()
    advertised: list[V2AvailableCommand] = []
    for command in sorted(commands, key=lambda item: item.name):
        name = "".join(command.name.split())
        if not name or name in seen:
            continue
        seen.add(name)
        input_spec = (
            v2.TextAvailableCommandInput(hint=command.input_hint)
            if command.input_hint
            else None
        )
        advertised.append(
            v2.SlashCommand(
                name=name, description=command.description, input=input_spec
            )
        )
    if include_skills:
        for skill in sorted(skills, key=lambda item: item.name):
            if not skill.user_invocable:
                continue
            name = "".join(skill.name.split())
            if not name or name in seen:
                continue
            seen.add(name)
            advertised.append(
                v2.SkillCommand(
                    name=name, description=skill.description, path=skill.path
                )
            )
    return advertised


def v2_quota_pools_from_account(account: AccountView) -> list[v2.QuotaPool]:
    budget = account.budget
    if budget is None:
        return []

    def meter_status(used_percent: float) -> Literal["ok", "warning", "exceeded"]:
        if used_percent >= _QUOTA_EXCEEDED_PERCENT:
            return "exceeded"
        if used_percent >= _QUOTA_WARNING_PERCENT:
            return "warning"
        return "ok"

    meters: list[v2.QuotaMeter] = [
        v2.QuotaMeter(
            meter_id="monthly",
            label="Monthly allowance",
            used_percent=round(budget.usage_percentage, 2),
            window="P1M",
            resets_at=parse_iso_aware_datetime(budget.reset_at),
            status=meter_status(budget.usage_percentage),
        )
    ]
    window_durations = {"week": "P7D", "day": "P1D"}
    for window in budget.windows:
        meters.append(
            v2.QuotaMeter(
                meter_id=window.name,
                label=f"{window.name.capitalize()} allowance",
                used_percent=round(window.usage_percentage, 2),
                window=window_durations.get(window.name),
                resets_at=parse_iso_aware_datetime(window.resets_at),
                status=meter_status(window.usage_percentage),
            )
        )
    state: Literal["available", "exhausted"] = (
        "exhausted"
        if budget.usage_percentage >= _QUOTA_EXCEEDED_PERCENT
        and not budget.payg_enabled
        else "available"
    )
    return [
        v2.QuotaPool(
            pool_id="mistral-vibe-allowance",
            label="Mistral Vibe Plan",
            state=state,
            meters=meters,
        )
    ]


def v2_permission_options(detail: ApprovalCallbackDetail) -> list[v2.PermissionOption]:
    return [
        v2.PermissionOption(
            option_id=option.option_id,
            name=option.name,
            kind=option.kind,
            field_meta=option.field_meta,
        )
        for option in build_permission_options(detail)
    ]


def v2_permission_tool_call(
    tool_call_id: str, title: str, effect: EffectDetail
) -> v2.ToolCallUpdate:
    return v2.ToolCallUpdate(
        tool_call_id=tool_call_id,
        title=effect.display.summary or title or _tool_name(effect),
        name=_tool_name(effect),
        kind=_TOOL_KINDS[effect.kind],
        content=_call_effect_content(effect),
        raw_input=effect_input_json(effect),
        field_meta=_tool_meta(effect),
    )


def v2_build_elicitation_schema(request: UserQuestionRequest) -> v2.ElicitationSchema:
    properties: dict[
        str,
        v2.ElicitationStringPropertySchema
        | v2.ElicitationNumberPropertySchema
        | v2.ElicitationIntegerPropertySchema
        | v2.ElicitationBooleanPropertySchema
        | v2.ElicitationMultiSelectPropertySchema
        | v2.ElicitationOtherPropertySchema,
    ] = {}
    for index, question in enumerate(request.questions):
        key = f"q{index}"
        options = [
            v2.EnumOption(const=opt.label, title=opt.label) for opt in question.options
        ]
        context = question.context.strip()
        description = (
            f"{question.question}\n\n{context}" if context else question.question
        )
        if question.multi_select:
            properties[key] = v2.ElicitationMultiSelectPropertySchema(
                title=question.header or None,
                description=description,
                items=v2.TitledMultiSelectItems(any_of=options),
            )
        else:
            properties[key] = v2.ElicitationStringPropertySchema(
                title=question.header or None, description=description, one_of=options
            )
    return v2.ElicitationSchema(
        properties=properties,
        required=list(properties),
        description=request.footer_note,
    )


def v2_elicit_user_answers(
    schema: v2.ElicitationSchema,
    request: UserQuestionRequest,
    content: dict[str, object],
) -> list[UserAnswer]:
    answers: list[UserAnswer] = []
    for key, question in zip(schema.properties or {}, request.questions, strict=True):
        labels = {opt.label for opt in question.options}
        raw = content.get(key)
        if question.multi_select:
            if not isinstance(raw, list) or not raw:
                raise InvalidRequestError(
                    f"Elicitation response for {key} must be a non-empty array"
                )
            joined = ", ".join(str(item) for item in raw)
            is_other = any(str(item) not in labels for item in raw)
            answers.append(
                UserAnswer(question=question.question, answer=joined, is_other=is_other)
            )
        else:
            if not isinstance(raw, str) or not raw:
                raise InvalidRequestError(
                    f"Elicitation response for {key} must be a non-empty string"
                )
            answers.append(
                UserAnswer(
                    question=question.question, answer=raw, is_other=raw not in labels
                )
            )
    return answers


def v2_is_valid_tool_option(option_id: str) -> bool:
    try:
        ToolOption(option_id)
    except ValueError:
        return False
    return True
