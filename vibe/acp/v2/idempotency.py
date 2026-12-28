from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from pydantic import BaseModel

from vibe.observability.logging import logger
from vibe.utils.io import read_safe
from vibe.utils.vibe_home import get_vibe_home

_MAX_RECORDS = 2000
_RECORD_PAIR_LEN = 2
_STORE_FILENAME = "acp_v2_idempotency.json"


def prompt_payload_hash(blocks: Sequence[BaseModel]) -> str:
    payload = [
        block.model_dump(mode="json", by_alias=True, exclude_none=True)
        for block in blocks
    ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class PromptIdempotencyStore:
    def __init__(self, path: Path | None = None) -> None:
        self._explicit_path = path
        self._entries: OrderedDict[str, tuple[str, str]] = OrderedDict()
        self._loaded_path: Path | None = None

    def _store_path(self) -> Path:
        if self._explicit_path is not None:
            return self._explicit_path
        return get_vibe_home() / _STORE_FILENAME

    @staticmethod
    def _record_key(session_id: str, idempotency_key: str) -> str:
        raw = f"{session_id}\0{idempotency_key}".encode()
        return hashlib.sha256(raw).hexdigest()

    def _ensure_loaded(self) -> None:
        path = self._store_path()
        if self._loaded_path == path:
            return
        self._loaded_path = path
        self._entries.clear()
        if not path.is_file():
            return
        try:
            raw: Any = json.loads(read_safe(path, raise_on_error=True).text)
        except Exception:
            logger.debug("Skipping unreadable ACP v2 idempotency cache", exc_info=True)
            return
        if not isinstance(raw, dict):
            return
        for key, value in raw.items():
            if (
                isinstance(key, str)
                and isinstance(value, list)
                and len(value) == _RECORD_PAIR_LEN
                and isinstance(value[0], str)
                and isinstance(value[1], str)
            ):
                self._entries[key] = (value[0], value[1])

    def lookup(self, session_id: str, idempotency_key: str) -> tuple[str, str] | None:
        self._ensure_loaded()
        digest = self._record_key(session_id, idempotency_key)
        hit = self._entries.get(digest)
        if hit is not None:
            self._entries.move_to_end(digest)
        return hit

    def record(
        self,
        session_id: str,
        idempotency_key: str,
        *,
        payload_hash: str,
        message_id: str,
    ) -> None:
        self._ensure_loaded()
        digest = self._record_key(session_id, idempotency_key)
        self._entries[digest] = (payload_hash, message_id)
        self._entries.move_to_end(digest)
        while len(self._entries) > _MAX_RECORDS:
            self._entries.popitem(last=False)
        self._persist()

    def _persist(self) -> None:
        path = self._store_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(
                {k: [v[0], v[1]] for k, v in self._entries.items()},
                separators=(",", ":"),
            )
            fd, tmp_name = tempfile.mkstemp(
                prefix=".acp_v2_idempotency_", dir=str(path.parent)
            )
            try:
                os.chmod(tmp_name, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(serialized)
                os.replace(tmp_name, path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except Exception:
            logger.debug("Could not persist ACP v2 idempotency cache", exc_info=True)
