from __future__ import annotations

from acp.schema import (
    AgentMessageChunk,
    AgentPlanContentUpdate,
    AgentPlanRemovedUpdate,
    AgentPlanUpdate,
    AgentThoughtChunk,
    AudioContentBlock,
    AvailableCommandsUpdate,
    ConfigOptionUpdate,
    ContentToolCallContent,
    CurrentModeUpdate,
    EmbeddedResourceContentBlock,
    FileEditToolCallContent,
    ImageContentBlock,
    ResourceContentBlock,
    SessionInfoUpdate,
    SessionUpdateCompactionSummaryChunk,
    SessionUpdateCompactionUpdate,
    SessionUpdateCursorUpdate,
    SessionUpdateNotice,
    SessionUpdatePromptSuggestionsUpdate,
    SessionUpdateSessionMessage,
    SessionUpdateSessionMessageChunk,
    SessionUpdateSubagentUpdate,
    SessionUpdateTokenUsage,
    TerminalToolCallContent,
    TextContentBlock,
    ToolCallContentSession,
    ToolCallProgress,
    ToolCallStart,
    UsageUpdate,
    UserMessageChunk,
)

# Unions that agent-client-protocol removed with `acp.helpers` in 1.0.0.
type ContentBlock = (
    TextContentBlock
    | ImageContentBlock
    | AudioContentBlock
    | ResourceContentBlock
    | EmbeddedResourceContentBlock
)

type SessionUpdate = (
    UserMessageChunk
    | AgentMessageChunk
    | AgentThoughtChunk
    | ToolCallStart
    | ToolCallProgress
    | AgentPlanUpdate
    | AgentPlanContentUpdate
    | AgentPlanRemovedUpdate
    | AvailableCommandsUpdate
    | CurrentModeUpdate
    | ConfigOptionUpdate
    | SessionInfoUpdate
    | UsageUpdate
    | SessionUpdateNotice
    | SessionUpdateCompactionUpdate
    | SessionUpdateCompactionSummaryChunk
    | SessionUpdatePromptSuggestionsUpdate
    | SessionUpdateCursorUpdate
    | SessionUpdateTokenUsage
    | SessionUpdateSubagentUpdate
    | SessionUpdateSessionMessage
    | SessionUpdateSessionMessageChunk
)

type ToolCallContentVariant = (
    ContentToolCallContent
    | FileEditToolCallContent
    | TerminalToolCallContent
    | ToolCallContentSession
)
