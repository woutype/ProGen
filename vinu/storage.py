"""Chat session storage and results folder management for ViNu."""

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import uuid

from vinu.config import AppConfig, DATA_DIR

CHATS_FILE = DATA_DIR / "chats.json"


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def sanitize_folder_name(name: str) -> str:
    """Sanitize a chat title into a safe single-segment directory name."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = cleaned.strip(". ")
    return cleaned or "chat"


@dataclass
class ChatMessage:
    """Single message inside a ViNu chat session."""

    id: str
    role: str  # "user" | "assistant"
    text: str
    timestamp: str
    ref_images: list[str] = field(default_factory=list)
    image_path: str | None = None
    aspect: str = "3:4"
    quality: str = "Макс"
    is_demo: bool = False


@dataclass
class ChatSession:
    """A named chat session mapped 1-to-1 to its own results subfolder."""

    id: str
    title: str
    folder_name: str
    created_at: str
    updated_at: str
    messages: list[ChatMessage] = field(default_factory=list)
    folder_created: bool = True


class ChatManager:
    """Manages chat sessions, JSON persistence, and per-chat result folders."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.chats: list[ChatSession] = []
        self.load()

    def load(self) -> None:
        """Load chat sessions from disk or initialize a default chat1."""
        self.chats = []
        if CHATS_FILE.exists():
            try:
                raw = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    for item in raw:
                        if not isinstance(item, dict) or not item.get("id"):
                            continue
                        msgs: list[ChatMessage] = []
                        raw_msgs = item.get("messages", [])
                        if isinstance(raw_msgs, list):
                            for m in raw_msgs:
                                if not isinstance(m, dict):
                                    continue
                                raw_refs = m.get("ref_images")
                                refs = (
                                    [str(r) for r in raw_refs if r]
                                    if isinstance(raw_refs, list)
                                    else []
                                )
                                img_path = m.get("image_path")
                                msgs.append(
                                    ChatMessage(
                                        id=str(m.get("id") or uuid.uuid4().hex[:12]),
                                        role=str(m.get("role") or "user"),
                                        text=str(m.get("text") or ""),
                                        timestamp=str(m.get("timestamp") or _now_iso()),
                                        ref_images=refs,
                                        image_path=str(img_path) if img_path else None,
                                        aspect=str(m.get("aspect") or "3:4"),
                                        quality=str(m.get("quality") or "Макс"),
                                        is_demo=bool(m.get("is_demo", False)),
                                    )
                                )
                        title = str(item.get("title") or "chat")
                        folder = str(
                            item.get("folder_name") or sanitize_folder_name(title)
                        )
                        folder_path = self.get_results_root() / folder
                        had_folder = bool(item.get("folder_created", False))
                        has_saved_imgs = any(
                            m.image_path and not m.is_demo for m in msgs
                        )
                        if (had_folder or has_saved_imgs) and not folder_path.exists():
                            # Folder was deleted externally on disk -> sync by removing this chat
                            continue
                        try:
                            folder_path.mkdir(parents=True, exist_ok=True)
                        except OSError:
                            pass
                        self.chats.append(
                            ChatSession(
                                id=str(item["id"]),
                                title=title,
                                folder_name=folder,
                                created_at=str(item.get("created_at") or _now_iso()),
                                updated_at=str(item.get("updated_at") or _now_iso()),
                                messages=msgs,
                                folder_created=True,
                            )
                        )
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                self.chats = []

        if not self.chats:
            self.create_chat(title="chat1", save=True)
        else:
            self.save()

    def save(self) -> None:
        """Persist all chat sessions to disk atomically."""
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            [asdict(chat) for chat in self.chats], ensure_ascii=False, indent=2
        )
        fd, tmp_name = tempfile.mkstemp(dir=DATA_DIR, prefix="chats_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, CHATS_FILE)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def get_results_root(self) -> Path:
        """Return configured root directory for saved images."""
        return Path(self.config.results_dir)

    def get_chat_dir(self, chat: ChatSession, create: bool = True) -> Path:
        """Return the folder path for a specific chat session."""
        path = self.get_results_root() / chat.folder_name
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def _unique_folder_name(self, base: str, exclude_chat_id: str | None = None) -> str:
        sanitized = sanitize_folder_name(base)
        used = {
            c.folder_name
            for c in self.chats
            if c.id != exclude_chat_id
        }
        root = self.get_results_root()
        candidate = sanitized
        idx = 2
        while candidate in used or (
            (root / candidate).exists()
            and not any(
                c.folder_name == candidate and c.id == exclude_chat_id
                for c in self.chats
            )
        ):
            candidate = f"{sanitized}-{idx}"
            idx += 1
        return candidate

    def create_chat(self, title: str | None = None, save: bool = True) -> ChatSession:
        """Create a new chat session with an auto-incremented default name."""
        if not title:
            existing_nums = []
            for c in self.chats:
                m = re.fullmatch(r"chat(\d+)", c.title.strip())
                if m:
                    existing_nums.append(int(m.group(1)))
            next_num = max(existing_nums, default=0) + 1
            title = f"chat{next_num}"

        folder_name = self._unique_folder_name(title)
        now = _now_iso()
        chat = ChatSession(
            id=uuid.uuid4().hex[:12],
            title=title,
            folder_name=folder_name,
            created_at=now,
            updated_at=now,
            messages=[],
            folder_created=True,
        )
        try:
            self.get_chat_dir(chat, create=True)
        except OSError:
            chat.folder_created = False
        self.chats.insert(0, chat)
        if save:
            self.save()
        return chat

    def get_chat(self, chat_id: str) -> ChatSession | None:
        """Look up a chat by id."""
        for c in self.chats:
            if c.id == chat_id:
                return c
        return None

    def rename_chat(self, chat_id: str, new_title: str) -> ChatSession | None:
        """Rename a chat and its results subfolder, updating stored image paths."""
        chat = self.get_chat(chat_id)
        if not chat:
            return None

        cleaned_title = new_title.strip()
        if not cleaned_title:
            return chat

        old_dir = self.get_chat_dir(chat, create=False)
        new_folder = self._unique_folder_name(cleaned_title, exclude_chat_id=chat.id)
        new_dir = self.get_results_root() / new_folder

        if old_dir.exists() and old_dir != new_dir:
            try:
                new_dir.parent.mkdir(parents=True, exist_ok=True)
                old_dir.rename(new_dir)
            except OSError:
                # Keep existing folder_name if filesystem rename fails
                new_folder = chat.folder_name
            else:
                for session in self.chats:
                    for msg in session.messages:
                        if msg.image_path:
                            p = Path(msg.image_path)
                            try:
                                rel = p.relative_to(old_dir)
                                msg.image_path = str(new_dir / rel)
                            except ValueError:
                                pass
                        if msg.ref_images:
                            updated_refs: list[str] = []
                            for ref in msg.ref_images:
                                rp = Path(ref)
                                try:
                                    rel = rp.relative_to(old_dir)
                                    updated_refs.append(str(new_dir / rel))
                                except ValueError:
                                    updated_refs.append(ref)
                            msg.ref_images = updated_refs

        chat.title = cleaned_title
        chat.folder_name = new_folder
        chat.updated_at = _now_iso()
        self.save()
        return chat

    def sync_with_disk(self) -> bool:
        """Remove chats whose results folder was deleted externally on disk. Returns True if changed."""
        root = self.get_results_root()
        if not root.exists():
            return False
        kept: list[ChatSession] = []
        changed = False
        for c in self.chats:
            chat_dir = root / c.folder_name
            if c.folder_created and not chat_dir.exists():
                changed = True
                continue
            kept.append(c)
        if not changed:
            return False
        self.chats = kept
        if not self.chats:
            self.create_chat(title="chat1", save=True)
        else:
            self.save()
        return True

    def delete_chat(self, chat_id: str) -> ChatSession:
        """Delete a chat from history AND remove its results folder from disk."""
        target = self.get_chat(chat_id)
        if target is not None:
            chat_dir = self.get_results_root() / target.folder_name
            if chat_dir.exists() and chat_dir.is_dir():
                shutil.rmtree(chat_dir, ignore_errors=True)
        self.chats = [c for c in self.chats if c.id != chat_id]
        if not self.chats:
            return self.create_chat(title="chat1", save=True)
        self.save()
        return self.chats[0]

    def add_message(
        self,
        chat_id: str,
        role: str,
        text: str,
        ref_images: list[str] | None = None,
        image_path: str | None = None,
        aspect: str = "3:4",
        quality: str = "Макс",
        is_demo: bool = False,
    ) -> ChatMessage:
        """Append a message to a chat and persist."""
        chat = self.get_chat(chat_id)
        if not chat:
            raise ValueError(f"Unknown chat_id: {chat_id}")

        msg = ChatMessage(
            id=uuid.uuid4().hex[:12],
            role=role,
            text=text,
            timestamp=_now_iso(),
            ref_images=list(ref_images or []),
            image_path=image_path,
            aspect=aspect,
            quality=quality,
            is_demo=is_demo,
        )
        chat.messages.append(msg)
        chat.updated_at = msg.timestamp
        self.save()
        return msg

    def delete_message(self, chat_id: str, msg_id: str) -> ChatSession | None:
        """Delete a message (and its paired assistant reply if it's a user message)."""
        chat = self.get_chat(chat_id)
        if not chat:
            return None
        idx = next((i for i, m in enumerate(chat.messages) if m.id == msg_id), None)
        if idx is None:
            return chat
        if (
            chat.messages[idx].role == "user"
            and idx + 1 < len(chat.messages)
            and chat.messages[idx + 1].role == "assistant"
        ):
            del chat.messages[idx : idx + 2]
        else:
            del chat.messages[idx]
        chat.updated_at = _now_iso()
        self.save()
        return chat

    def save_generated_image(
        self, chat: ChatSession, pil_image, prefix: str = "gen"
    ) -> Path:
        """Save a PIL Image into results/<chat.folder_name>/ as PNG."""
        chat_dir = self.get_chat_dir(chat, create=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        out_path = chat_dir / f"{stamp}_{uuid.uuid4().hex[:4]}_{prefix}.png"
        pil_image.save(out_path, format="PNG")
        return out_path

    def get_history_size_bytes(self) -> int:
        """Return total size in bytes of the local chats metadata file."""
        if CHATS_FILE.exists():
            return CHATS_FILE.stat().st_size
        return 0

    def clear_history(self) -> ChatSession:
        """Clear local chat history, clean temporary previews, and start fresh with chat1."""
        for sub in ("tmp", "pasted"):
            sub_dir = DATA_DIR / sub
            if sub_dir.exists():
                shutil.rmtree(sub_dir, ignore_errors=True)
        self.chats = []
        return self.create_chat(title="chat1", save=True)
