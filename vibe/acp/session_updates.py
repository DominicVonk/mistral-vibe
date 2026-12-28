from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, assert_never, cast

from acp.schema import (
    AgentMessageChunk,
    AgentPlanContentUpdate,
    AgentPlanUpdate,
    AgentThoughtChunk,
    BlobResourceContents as AcpBlobResourceContents,
    ContentToolCallContent,
    CursorAnchor1,
    CursorAnchor2,
    CursorAnchor3,
    CursorAnchor4,
    CursorAnchor5,
    CursorAnchor6,
    CursorCapabilities,
    CursorForkCapabilities,
    EmbeddedResourceContentBlock as AcpEmbeddedResourceContentBlock,
    Error as AcpError,
    FileEditToolCallContent,
    ImageContentBlock as AcpImageContentBlock,
    PlanEntry,
    PlanUpdateItems,
    ResourceContentBlock as AcpResourceContentBlock,
    SessionInfoUpdate,
    SessionUpdateCompactionUpdate,
    SessionUpdateCursorUpdate,
    SessionUpdateNotice,
    SessionUpdateSessionMessage,
    SessionUpdateSubagentUpdate,
    StateUpdate1,
    StateUpdate3,
    StateUpdate210,
    StateUpdate215,
    StateUpdate217,
    SubagentSessionCapabilities,
    TextContentBlock as AcpTextContentBlock,
    TextResourceContents as AcpTextResourceContents,
    ToolCallContentSession,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    ToolCallStatus,
    ToolCallUpdate,
    ToolKind,
    UserMessageChunk,
)
from pydantic import BaseModel, JsonValue

from vibe.acp._schema import SessionUpdate, ToolCallContentVariant
from vibe.acp.exceptions import INTERNAL_ERROR
from vibe.acp.user_display_content import USER_DISPLAY_CONTENT_META_KEY
from vibe.app_server.events import (
    AppServerEvent,
    HistoryEntryAdded,
    HistoryEntryUpdated,
    SessionUpdated,
)
from vibe.app_server.models import (
    ArchivedSessionStatus,
    BlockedEffectState,
    BlockedSessionStatus,
    CancelledEffectState,
    CompletedEffectState,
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
    ImageContentBlock,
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
    ResourceContentBlock,
    RunningEffectState,
    RunningSessionStatus,
    ScheduledLoopFiredNoticeDetail,
    SessionTitleUpdatedNoticeDetail,
    ShellEffectDetail,
    ShellEffectOutput,
    SkillEffectDetail,
    SkillEffectInput,
    SkillEffectOutput,
    SkippedEffectState,
    SubagentEffectDetail,
    SubagentEffectOutput,
    TextContentBlock,
    TodoEffectDetail,
    TodoEffectInput,
    TodoEffectItem,
    TodoEffectOutput,
    UnreadableEntryNoticeDetail,
    WebFetchEffectDetail,
    WebFetchEffectInput,
    WebFetchEffectOutput,
    WebSearchEffectDetail,
    WebSearchEffectInput,
    WebSearchEffectOutput,
    effect_input_json,
)
from vibe.user_content import UserBlobResource, UserResourceLink, UserTextResource
from vibe.utils.io import normalize_edit_strings
from vibe.utils.tool_presentation import ToolEffectKind

type _AcpMessageChunk = UserMessageChunk | AgentMessageChunk


_TOOL_KINDS: dict[ToolEffectKind, ToolKind] = {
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
    # Session-private notes, not project files: an editor should not show them
    # as workspace edits.
    ToolEffectKind.SCRATCHPAD: "other",
}


# Recorded in the session journal but not shown in the conversation.
_JOURNAL_ONLY_CHECKPOINT_KINDS = frozenset({"agent_change"})
_DEFAULT_OPTIONS_INSTANCE: SessionUpdateOptions | None = None


@dataclass(frozen=True, slots=True)
class SessionUpdateOptions:
    plan_operations: bool = False
    compaction: bool = False
    notices: bool = False
    cursors: bool = False
    subagents: bool = False


def _resolved_options(options: SessionUpdateOptions | None) -> SessionUpdateOptions:
    global _DEFAULT_OPTIONS_INSTANCE
    if options is not None:
        return options
    if _DEFAULT_OPTIONS_INSTANCE is None:
        _DEFAULT_OPTIONS_INSTANCE = SessionUpdateOptions()
    return _DEFAULT_OPTIONS_INSTANCE


def notice_update(
    severity: Literal["info", "warning", "error"],
    title: str,
    description: str | None = None,
) -> SessionUpdateNotice:
    return SessionUpdateNotice(
        session_update="notice",
        severity=severity,
        title=title.strip() or "Notice",
        description=description,
    )


def entity_from_update(update: SessionUpdate) -> tuple[str, str] | None:
    result: tuple[str, str] | None = None
    match update:
        case UserMessageChunk(message_id=message_id) if message_id:
            result = ("user_message", message_id)
        case AgentMessageChunk(message_id=message_id) if message_id:
            result = ("agent_message", message_id)
        case AgentThoughtChunk(message_id=message_id) if message_id:
            result = ("agent_thought", message_id)
        case ToolCallStart(tool_call_id=tool_call_id) if tool_call_id:
            result = ("tool_call", tool_call_id)
        case SessionUpdateCompactionUpdate(compaction_id=compaction_id) if (
            compaction_id
        ):
            result = ("compaction", compaction_id)
        case SessionUpdateSessionMessage(message_id=message_id) if message_id:
            result = ("session_message", message_id)
    return result


def build_fork_cursor_update(
    user_entry_id: str, entity_type: str, entity_id: str
) -> SessionUpdateCursorUpdate | None:
    anchor: (
        CursorAnchor1
        | CursorAnchor2
        | CursorAnchor3
        | CursorAnchor4
        | CursorAnchor5
        | CursorAnchor6
        | None
    )
    match entity_type:
        case "user_message":
            anchor = CursorAnchor1(
                type="user_message", message_id=entity_id, position="after"
            )
        case "agent_message":
            anchor = CursorAnchor2(
                type="agent_message", message_id=entity_id, position="after"
            )
        case "agent_thought":
            anchor = CursorAnchor3(
                type="agent_thought", message_id=entity_id, position="after"
            )
        case "session_message":
            anchor = CursorAnchor4(
                type="session_message", message_id=entity_id, position="after"
            )
        case "tool_call":
            anchor = CursorAnchor5(
                type="tool_call", tool_call_id=entity_id, position="after"
            )
        case "compaction":
            anchor = CursorAnchor6(
                type="compaction", compaction_id=entity_id, position="after"
            )
        case _:
            anchor = None
    if anchor is None:
        return None
    return SessionUpdateCursorUpdate(
        session_update="cursor_update",
        cursor_id=f"turn:{user_entry_id}",
        capabilities=CursorCapabilities(fork=CursorForkCapabilities()),
        anchor=anchor,
    )


def subagent_update_for_child(
    child: PublicChildSession,
    *,
    cwd: str | None = None,
    additional_directories: list[str] | None = None,
) -> SessionUpdateSubagentUpdate:
    state: (
        StateUpdate1 | StateUpdate3 | StateUpdate210 | StateUpdate215 | StateUpdate217
    )
    match child.status:
        case RunningSessionStatus():
            state = StateUpdate1(state="running")
        case BlockedSessionStatus():
            state = StateUpdate3(state="requires_action")
        case FailedSessionStatus(message=message):
            state = StateUpdate215(
                state="idle",
                stop_reason="error",
                error=AcpError(
                    code=INTERNAL_ERROR, message=message or "Subagent failed"
                ),
            )
        case IdleSessionStatus() | ArchivedSessionStatus():
            state = StateUpdate210(state="idle", stop_reason="end_turn")
        case _:
            state = StateUpdate217(state="idle")
    abs_cwd = cwd if cwd and Path(cwd).is_absolute() else None
    abs_dirs = (
        [entry for entry in additional_directories if Path(entry).is_absolute()]
        if additional_directories
        else None
    )
    return SessionUpdateSubagentUpdate(
        session_update="subagent_update",
        session_id=child.id,
        title=child.name or child.agent_type or None,
        description=child.agent_type or None,
        capabilities=SubagentSessionCapabilities(),
        state=state,
        cwd=abs_cwd,
        additional_directories=abs_dirs or None,
    )


def replay_session_updates(
    state: PublicSessionState,
    *,
    options: SessionUpdateOptions | None = None,
    fork_cursors_out: dict[str, str] | None = None,
) -> list[SessionUpdate]:
    resolved = _resolved_options(options)
    updates: list[SessionUpdate] = []
    if display_title := _display_title(state.session):
        updates.append(_session_info_update(display_title, state.session.updated_at))
    announced_children: set[str] = set()
    if resolved.subagents:
        for child in state.child_sessions:
            updates.append(
                subagent_update_for_child(
                    child,
                    cwd=state.session.cwd,
                    additional_directories=state.session.workspace_roots,
                )
            )
            announced_children.add(child.id)
    seen_entities: set[tuple[str, str]] = set()
    current_user_id: str | None = None
    last_turn_entity: tuple[str, str] | None = None

    def flush_turn_cursor() -> None:
        nonlocal last_turn_entity
        if not resolved.cursors or current_user_id is None or last_turn_entity is None:
            return
        cursor = build_fork_cursor_update(
            current_user_id, last_turn_entity[0], last_turn_entity[1]
        )
        if cursor is not None:
            updates.append(cursor)
            if fork_cursors_out is not None:
                fork_cursors_out[cursor.cursor_id] = current_user_id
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
            resolved.subagents
            and isinstance(entry, PublicEffectEntry)
            and isinstance(entry.detail, SubagentEffectDetail)
            and entry.detail.child_session_id is not None
            and entry.detail.child_session_id not in announced_children
        ):
            child_id = entry.detail.child_session_id
            agent_label = entry.detail.input.agent if entry.detail.input else None
            updates.append(
                SessionUpdateSubagentUpdate(
                    session_update="subagent_update",
                    session_id=child_id,
                    title=agent_label or entry.title,
                    description=agent_label,
                    capabilities=SubagentSessionCapabilities(),
                    state=StateUpdate210(state="idle", stop_reason="end_turn"),
                    cwd=state.session.cwd
                    if state.session.cwd and Path(state.session.cwd).is_absolute()
                    else None,
                )
            )
            announced_children.add(child_id)
        entry_updates = replay_history_entry(
            entry, options=resolved, announced_children=announced_children
        )
        for update in entry_updates:
            updates.append(update)
            entity = entity_from_update(update)
            if entity is not None and entity not in seen_entities:
                seen_entities.add(entity)
                last_turn_entity = entity
    flush_turn_cursor()
    return updates


def _checkpoint_updates(
    entry: PublicCheckpointEntry,
    *,
    options: SessionUpdateOptions,
    progress: bool = False,
) -> list[SessionUpdate]:
    if entry.kind in _JOURNAL_ONLY_CHECKPOINT_KINDS:
        return []
    if entry.kind == "compaction" and options.compaction:
        return [_compaction_update(entry)]
    return [_checkpoint_progress(entry) if progress else _checkpoint_start(entry)]


def replay_history_entry(
    entry: PublicHistoryEntry,
    *,
    options: SessionUpdateOptions | None = None,
    announced_children: set[str] | None = None,
) -> list[SessionUpdate]:
    resolved = _resolved_options(options)
    match entry:
        case PublicMessageEntry():
            return _message_updates(entry)
        case PublicReasoningEntry():
            return _reasoning_updates(entry)
        case PublicEffectEntry():
            return _effect_replay_updates(
                entry, options=resolved, announced_children=announced_children
            )
        case PublicCheckpointEntry():
            return _checkpoint_updates(entry, options=resolved)
        case PublicNoticeEntry():
            return _notice_updates(entry, options=resolved)
        case _:
            return []


def _notice_updates(
    entry: PublicNoticeEntry, *, options: SessionUpdateOptions
) -> list[SessionUpdate]:
    match entry.detail:
        case SessionTitleUpdatedNoticeDetail(title=title):
            return [_session_info_update(title, entry.updated_at)]
        case HookNoticeDetail() as detail:
            return _hook_updates(entry.id, detail)
        case (
            GoalNoticeDetail()
            | ScheduledLoopFiredNoticeDetail()
            | UnreadableEntryNoticeDetail()
        ) if options.notices and entry.message.strip():
            return [notice_update(entry.level, entry.message)]
        case _:
            return []


def _hook_updates(entry_id: str, detail: HookNoticeDetail) -> list[SessionUpdate]:
    # Like the TUI, show only a finished hook's output; lifecycle notices stay hidden.
    if detail.kind != "hook_completed" or not detail.hook_name or not detail.content:
        return []
    return [
        AgentThoughtChunk(
            session_update="agent_thought_chunk",
            content=AcpTextContentBlock(
                type="text", text=f"[{detail.hook_name}] {detail.content}"
            ),
            message_id=entry_id,
        )
    ]


def session_updates_for_event(
    event: AppServerEvent,
    *,
    omit_user_message_id: str | None = None,
    options: SessionUpdateOptions | None = None,
    announced_children: set[str] | None = None,
) -> list[SessionUpdate]:
    resolved = _resolved_options(options)
    match event:
        case HistoryEntryAdded(entry=entry) | HistoryEntryUpdated(entry=entry) if (
            _is_user_message(entry, omit_user_message_id)
        ):
            return []
        case HistoryEntryAdded(entry=entry):
            return _added_entry_updates(
                entry, options=resolved, announced_children=announced_children
            )
        case HistoryEntryUpdated(previous=previous, entry=entry):
            return _updated_entry_updates(
                previous, entry, options=resolved, announced_children=announced_children
            )
        case SessionUpdated(previous=previous, session=session):
            # The client renders the title verbatim, so fold the first-message
            # preview into the effective title: an untitled session still gets a
            # readable label, and the update fires when the preview first lands.
            display_title = _display_title(session)
            if _display_title(previous) == display_title:
                return []
            return [_session_info_update(display_title, session.updated_at)]
        case _:
            return []


def _is_user_message(entry: PublicHistoryEntry, message_id: str | None) -> bool:
    return (
        message_id is not None
        and isinstance(entry, PublicMessageEntry)
        and entry.role == "user"
        and entry.id == message_id
    )


def _added_entry_updates(
    entry: PublicHistoryEntry,
    *,
    options: SessionUpdateOptions,
    announced_children: set[str] | None = None,
) -> list[SessionUpdate]:
    if isinstance(entry, PublicNoticeEntry) and isinstance(
        entry.detail, SessionTitleUpdatedNoticeDetail
    ):
        return []
    return replay_history_entry(
        entry, options=options, announced_children=announced_children
    )


def _updated_entry_updates(
    previous: PublicHistoryEntry,
    entry: PublicHistoryEntry,
    *,
    options: SessionUpdateOptions,
    announced_children: set[str] | None = None,
) -> list[SessionUpdate]:
    if isinstance(previous, PublicMessageEntry) and isinstance(
        entry, PublicMessageEntry
    ):
        delta = _text_delta(previous.text, entry.text)
        return _message_updates(entry, text=delta) if delta else []
    if isinstance(previous, PublicReasoningEntry) and isinstance(
        entry, PublicReasoningEntry
    ):
        delta = _text_delta(previous.text, entry.text)
        return _reasoning_updates(entry, text=delta) if delta else []
    if isinstance(previous, PublicEffectEntry) and isinstance(entry, PublicEffectEntry):
        return _effect_progress_updates(
            previous, entry, options=options, announced_children=announced_children
        )
    if isinstance(previous, PublicCheckpointEntry) and isinstance(
        entry, PublicCheckpointEntry
    ):
        return _checkpoint_updates(entry, options=options, progress=True)
    return []


def _message_updates(
    entry: PublicMessageEntry, *, text: str | None = None
) -> list[SessionUpdate]:
    if text is not None:
        block = AcpTextContentBlock(type="text", text=text)
        return [_message_chunk(entry, block)]

    updates: list[SessionUpdate] = []
    for block in entry.content:
        match block:
            case TextContentBlock(text=block_text) if block_text:
                updates.append(
                    _message_chunk(
                        entry, AcpTextContentBlock(type="text", text=block_text)
                    )
                )
            case ImageContentBlock(attachment=attachment):
                source = attachment.source
                if isinstance(source, InlineImageSource):
                    updates.append(
                        _message_chunk(
                            entry,
                            AcpImageContentBlock(
                                type="image",
                                data=source.data,
                                mime_type=attachment.mime_type,
                            ),
                        )
                    )
                elif isinstance(source, FileImageSource):
                    updates.append(
                        _message_chunk(
                            entry,
                            AcpResourceContentBlock(
                                type="resource_link",
                                name=attachment.alias,
                                uri=source.path,
                                mime_type=attachment.mime_type,
                            ),
                        )
                    )
            case ResourceContentBlock(resource=resource):
                match resource:
                    case UserTextResource():
                        content = AcpEmbeddedResourceContentBlock(
                            type="resource",
                            resource=AcpTextResourceContents(
                                uri=resource.uri,
                                mime_type=resource.media_type,
                                text=resource.text,
                            ),
                        )
                    case UserBlobResource():
                        content = AcpEmbeddedResourceContentBlock(
                            type="resource",
                            resource=AcpBlobResourceContents(
                                uri=resource.uri,
                                mime_type=resource.media_type,
                                blob=resource.blob,
                            ),
                        )
                    case UserResourceLink():
                        content = AcpResourceContentBlock(
                            type="resource_link",
                            name=resource.name or resource.title or resource.uri,
                            uri=resource.uri,
                            title=resource.title,
                            description=resource.description,
                            mime_type=resource.media_type,
                            size=resource.size,
                        )
                    case _:
                        assert_never(resource)
                updates.append(_message_chunk(entry, content))
    return updates


def _message_chunk(
    entry: PublicMessageEntry,
    content: AcpTextContentBlock
    | AcpImageContentBlock
    | AcpResourceContentBlock
    | AcpEmbeddedResourceContentBlock,
) -> _AcpMessageChunk:
    if entry.role == "user":
        field_meta = (
            {
                USER_DISPLAY_CONTENT_META_KEY: entry.user_display_content.model_dump(
                    mode="json", by_alias=True
                )
            }
            if entry.user_display_content is not None
            else None
        )
        return UserMessageChunk(
            session_update="user_message_chunk",
            content=content,
            message_id=entry.id,
            field_meta=field_meta,
        )
    return AgentMessageChunk(
        session_update="agent_message_chunk", content=content, message_id=entry.id
    )


def _reasoning_updates(
    entry: PublicReasoningEntry, *, text: str | None = None
) -> list[SessionUpdate]:
    value = entry.text if text is None else text
    if not value:
        return []
    return [
        AgentThoughtChunk(
            session_update="agent_thought_chunk",
            content=AcpTextContentBlock(type="text", text=value),
            message_id=entry.id,
        )
    ]


def _effect_replay_updates(
    entry: PublicEffectEntry,
    *,
    options: SessionUpdateOptions,
    announced_children: set[str] | None = None,
) -> list[SessionUpdate]:
    updates: list[SessionUpdate] = [
        _effect_start(entry, options=options, announced_children=announced_children)
    ]
    if plan := _plan_update(entry, options=options):
        updates.append(plan)
    return updates


def _effect_start(
    entry: PublicEffectEntry,
    *,
    options: SessionUpdateOptions,
    announced_children: set[str] | None = None,
) -> ToolCallStart:
    return ToolCallStart(
        session_update="tool_call",
        tool_call_id=entry.id,
        title=entry.detail.display.summary or entry.title,
        name=_tool_name(entry.detail),
        kind=_TOOL_KINDS[entry.detail.kind],
        status=_effect_status(entry),
        content=_replayed_effect_content(
            entry, options=options, announced_children=announced_children
        ),
        locations=_effect_locations(entry),
        raw_input=effect_input_json(entry.detail),
        raw_output=_raw_output(entry),
        field_meta=_effect_meta(entry),
    )


def permission_tool_call(
    tool_call_id: str, title: str, effect: EffectDetail
) -> ToolCallUpdate:
    return ToolCallUpdate(
        tool_call_id=tool_call_id,
        title=effect.display.summary or title,
        name=_tool_name(effect),
        kind=_TOOL_KINDS[effect.kind],
        content=_call_effect_content(effect),
        raw_input=effect_input_json(effect),
        field_meta=_tool_meta(effect),
    )


def _newly_linked_child_session_id(
    previous: PublicEffectEntry,
    entry: PublicEffectEntry,
    *,
    options: SessionUpdateOptions,
    announced_children: set[str] | None,
) -> str | None:
    if not options.subagents or not isinstance(entry.detail, SubagentEffectDetail):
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


def _effect_progress_updates(
    previous: PublicEffectEntry,
    entry: PublicEffectEntry,
    *,
    options: SessionUpdateOptions,
    announced_children: set[str] | None = None,
) -> list[SessionUpdate]:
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
        # The client only appends to what it holds. The result's text joins
        # stdout and stderr captured apart, so it may order them differently
        # from the output streamed as it came, and a running call's output
        # may start over. Sending it whole would show the output twice;
        # ``raw_output`` still carries the result.
        output_delta = ""
    state_changed = previous.state.status != entry.state.status
    detail_changed = previous.detail != entry.detail

    content: list[ToolCallContentVariant] = []
    if output_delta:
        content.append(_text_tool_content(output_delta))
    if became_terminal or state_changed:
        content.extend(_result_effect_content(entry, output_delta))
    if detail_changed:
        content.extend(_call_effect_content(entry.detail) or [])
    if (
        child_session_id := _newly_linked_child_session_id(
            previous, entry, options=options, announced_children=announced_children
        )
    ) is not None:
        content.append(
            ToolCallContentSession(type="session", session_id=child_session_id)
        )

    progress = ToolCallProgress(
        session_update="tool_call_update",
        tool_call_id=entry.id,
        title=(entry.detail.display.summary or entry.title) if detail_changed else None,
        name=_tool_name(entry.detail) if detail_changed else None,
        kind=_TOOL_KINDS[entry.detail.kind],
        status=_effect_status(entry),
        content=content or None,
        locations=(
            _effect_locations(entry)
            if detail_changed or became_terminal or state_changed
            else None
        ),
        raw_input=effect_input_json(entry.detail) if detail_changed else None,
        raw_output=(_raw_output(entry) if became_terminal or state_changed else None),
        field_meta=_effect_meta(entry),
    )
    updates: list[SessionUpdate] = [progress]
    if plan := _plan_update(entry, options=options):
        if became_terminal or state_changed:
            updates.append(plan)
    return updates


def _replayed_effect_content(
    entry: PublicEffectEntry,
    *,
    options: SessionUpdateOptions,
    announced_children: set[str] | None = None,
) -> list[ToolCallContentVariant] | None:
    if entry.generation_status is PublicEntryGenerationStatus.IN_PROGRESS:
        content = _call_effect_content(entry.detail) or []
        if output := _output_text(entry):
            content.append(_text_tool_content(output))
    else:
        output = _output_text(entry)
        content = _result_effect_content(entry, output)
        if output:
            content.insert(0, _text_tool_content(output))
    if (
        options.subagents
        and isinstance(entry.detail, SubagentEffectDetail)
        and entry.detail.child_session_id is not None
        and (
            announced_children is None
            or entry.detail.child_session_id in announced_children
        )
    ):
        content.append(
            ToolCallContentSession(
                type="session", session_id=entry.detail.child_session_id
            )
        )
    return content or None


def _result_effect_content(
    entry: PublicEffectEntry, output_delta: str
) -> list[ToolCallContentVariant]:
    content: list[ToolCallContentVariant] = []
    match entry.detail:
        case ShellEffectDetail() if isinstance(entry.state, CompletedEffectState):
            # The transcript arrives as output; a trailer would repeat its tail.
            return []
        case FileEditEffectDetail():
            if value := _effect_output(entry, FileEditEffectOutput):
                if value.occurrences:
                    content.extend(
                        FileEditToolCallContent(
                            type="diff",
                            path=value.file,
                            old_text=occurrence.old_text,
                            new_text=occurrence.new_text,
                        )
                        for occurrence in value.occurrences
                    )
                elif value.old_string is not None and value.new_string is not None:
                    content.append(
                        FileEditToolCallContent(
                            type="diff",
                            path=value.file,
                            old_text=value.old_string,
                            new_text=value.new_string,
                        )
                    )
        case FileWriteEffectDetail():
            if value := _effect_output(entry, FileWriteEffectOutput):
                content.append(
                    FileEditToolCallContent(
                        type="diff",
                        path=value.file_path,
                        old_text=None,
                        new_text=value.content,
                    )
                )
    display = _result_display_text(entry)
    if display and display != output_delta:
        content.append(_text_tool_content(display))
    return content


def _call_effect_content(detail: EffectDetail) -> list[ToolCallContentVariant] | None:
    match detail:
        case FileEditEffectDetail(input=FileEditEffectInput() as value):
            old_text, new_text = normalize_edit_strings(
                value.old_string, value.new_string
            )
            return [
                FileEditToolCallContent(
                    type="diff",
                    path=value.file_path,
                    old_text=old_text,
                    new_text=new_text,
                )
            ]
        case FileEditEffectDetail(input=FileEditEffectBatchInput() as value):
            return [
                FileEditToolCallContent(
                    type="diff",
                    path=value.file_path,
                    old_text=old_text,
                    new_text=new_text,
                )
                for old_text, new_text in (
                    normalize_edit_strings(change.old_string, change.new_string)
                    for change in value.changes
                )
            ]
        case FileWriteEffectDetail(input=FileWriteEffectInput() as value):
            return [
                FileEditToolCallContent(
                    type="diff",
                    path=value.file_path,
                    old_text=None,
                    new_text=value.content,
                )
            ]
    text = detail.display.content
    if text:
        return [_text_tool_content(text)]
    return None


def _effect_locations(entry: PublicEffectEntry) -> list[ToolCallLocation] | None:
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
            locations = _file_search_locations(entry)
        case FileReadEffectDetail(input=FileReadEffectInput() as value):
            output = _effect_output(entry, FileReadEffectOutput)
            if output is not None:
                location = _read_result_location(output)
            else:
                location = _read_call_location(value)
            locations = [location] if location is not None else None
        case WebSearchEffectDetail():
            locations = _web_search_locations(entry)
        case WebFetchEffectDetail(input=WebFetchEffectInput() as value):
            locations = _web_fetch_locations(entry, value)
        case SkillEffectDetail():
            locations = _skill_locations(entry)
        case _:
            locations = None
    return locations


def _file_search_locations(entry: PublicEffectEntry) -> list[ToolCallLocation] | None:
    output = _effect_output(entry, FileSearchEffectOutput)
    if output is None:
        return None
    locations = [
        ToolCallLocation(path=match.path, line=match.line)
        for match in output.parsed_matches
    ]
    return locations or None


def _web_search_locations(entry: PublicEffectEntry) -> list[ToolCallLocation] | None:
    output = _effect_output(entry, WebSearchEffectOutput)
    if output is None:
        return None
    locations = [
        ToolCallLocation(
            path=source.url, field_meta={"type": "url", "title": source.title}
        )
        for source in output.sources
    ]
    return locations or None


def _web_fetch_locations(
    entry: PublicEffectEntry, value: WebFetchEffectInput
) -> list[ToolCallLocation]:
    output = _effect_output(entry, WebFetchEffectOutput)
    if output is None:
        return [
            ToolCallLocation(
                path=_normalized_web_url(value.url), field_meta={"type": "url"}
            )
        ]
    return [
        ToolCallLocation(
            path=output.url,
            field_meta={
                "type": "url",
                "char_count": len(output.content),
                "truncated": output.was_truncated,
            },
        )
    ]


def _skill_locations(entry: PublicEffectEntry) -> list[ToolCallLocation] | None:
    output = _effect_output(entry, SkillEffectOutput)
    if output is None or output.skill_dir is None:
        return None
    return _file_locations(output.skill_dir)


def _file_locations(value: str) -> list[ToolCallLocation] | None:
    path = _resolved_path(value)
    return [ToolCallLocation(path=path)] if path is not None else None


def _read_call_location(value: FileReadEffectInput) -> ToolCallLocation | None:
    path = _resolved_path(value.file_path)
    if path is None:
        return None
    if value.limit != FileReadEffectInput.DEFAULT_LIMIT:
        return ToolCallLocation(
            path=path,
            field_meta={
                "type": "file_range",
                "offset": value.offset,
                "limit": value.limit,
            },
        )
    return ToolCallLocation(path=path, line=value.offset, field_meta={"type": "file"})


def _read_result_location(value: FileReadEffectOutput) -> ToolCallLocation | None:
    path = _resolved_path(value.file_path)
    if path is None:
        return None
    if (
        value.requested_limit != FileReadEffectInput.DEFAULT_LIMIT
        or value.was_truncated
    ):
        return ToolCallLocation(
            path=path,
            field_meta={
                "type": "file_range",
                "offset": value.start_line,
                "limit": value.num_lines,
            },
        )
    return ToolCallLocation(
        path=path, line=value.requested_offset, field_meta={"type": "file"}
    )


def _resolved_path(value: str) -> str | None:
    # Tool-call paths come from model output and may be invalid for the OS.
    try:
        return str(Path(value).resolve())
    except (OSError, ValueError, RuntimeError):
        return None


def _normalized_web_url(value: str) -> str:
    raw = value.lstrip("/") if value.startswith("//") else value
    if raw.startswith(("http://", "https://")):
        return raw
    return f"https://{raw}"


def _effect_output[ModelT: BaseModel](
    entry: PublicEffectEntry, model_type: type[ModelT]
) -> ModelT | None:
    if not isinstance(entry.state, CompletedEffectState):
        return None
    if entry.state.output is None:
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


def _effect_status(entry: PublicEffectEntry) -> ToolCallStatus:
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


def _plan_update(
    entry: PublicEffectEntry, *, options: SessionUpdateOptions
) -> AgentPlanUpdate | AgentPlanContentUpdate | None:
    if not isinstance(entry.detail, TodoEffectDetail):
        return None

    plan_entries: list[PlanEntry] = []
    for item in _todo_items(entry):
        status = item.status.value
        if status == "cancelled":
            continue
        if status not in {"pending", "in_progress", "completed"}:
            status = "pending"
        plan_entries.append(
            PlanEntry(
                content=item.content,
                status=cast(Literal["pending", "in_progress", "completed"], status),
                priority=cast(Literal["low", "medium", "high"], item.priority.value),
            )
        )
    if options.plan_operations:
        return AgentPlanContentUpdate(
            session_update="plan_update",
            plan=PlanUpdateItems(type="items", plan_id="todo", entries=plan_entries),
            field_meta={"effect_entry_id": entry.id},
        )
    return AgentPlanUpdate(
        session_update="plan",
        entries=plan_entries,
        field_meta={"effect_entry_id": entry.id},
    )


def _compaction_update(entry: PublicCheckpointEntry) -> SessionUpdateCompactionUpdate:
    return SessionUpdateCompactionUpdate(
        session_update="compaction_update",
        compaction_id=entry.id,
        status=(
            "completed"
            if entry.generation_status is PublicEntryGenerationStatus.COMPLETED
            else "in_progress"
        ),
        summary=(
            [AcpTextContentBlock(type="text", text=entry.message)]
            if entry.message
            else None
        ),
        field_meta={"checkpoint_kind": entry.kind},
    )


def _checkpoint_start(entry: PublicCheckpointEntry) -> ToolCallStart:
    return ToolCallStart(
        session_update="tool_call",
        tool_call_id=entry.id,
        title=entry.message or _checkpoint_title(entry.kind),
        kind="think",
        status=(
            "completed"
            if entry.generation_status is PublicEntryGenerationStatus.COMPLETED
            else "in_progress"
        ),
        content=(
            [_text_tool_content(entry.message)] if entry.message is not None else None
        ),
        raw_input=entry.details,
        field_meta={"checkpoint_kind": entry.kind},
    )


def _checkpoint_progress(entry: PublicCheckpointEntry) -> ToolCallProgress:
    return ToolCallProgress(
        session_update="tool_call_update",
        tool_call_id=entry.id,
        title=entry.message or _checkpoint_title(entry.kind),
        kind="think",
        status=(
            "completed"
            if entry.generation_status is PublicEntryGenerationStatus.COMPLETED
            else "in_progress"
        ),
        content=(
            [_text_tool_content(entry.message)] if entry.message is not None else None
        ),
        raw_output=entry.details,
        field_meta={"checkpoint_kind": entry.kind},
    )


def _checkpoint_title(kind: str) -> str:
    return kind.replace("_", " ").capitalize()


def _text_tool_content(text: str) -> ContentToolCallContent:
    return ContentToolCallContent(
        type="content", content=AcpTextContentBlock(type="text", text=text)
    )


def _text_delta(previous: str, current: str) -> str:
    if current.startswith(previous):
        return current[len(previous) :]
    return current


def _display_title(session: PublicSession) -> str | None:
    # The client renders the title verbatim with no preview fallback, so an
    # untitled session should still show its first-message preview.
    return session.title or session.preview or None


def _session_info_update(title: str | None, updated_at: int) -> SessionInfoUpdate:
    return SessionInfoUpdate(
        session_update="session_info_update",
        title=title,
        updated_at=datetime.fromtimestamp(updated_at / 1000, tz=UTC).isoformat(),
    )
