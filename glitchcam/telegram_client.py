import asyncio
import os
import queue
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from telethon import TelegramClient
from telethon.tl.types import DocumentAttributeVideo

from .media import probe, NOTE_SIZE

CONFIG_DIR = Path.home() / ".config" / "GlitchCam"
SESSION_BASE = CONFIG_DIR / "personal_account"
SESSION_FILE = Path(str(SESSION_BASE) + ".session")


def secure_config_dir():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(CONFIG_DIR, 0o700)
    except OSError:
        pass


def session_exists():
    return SESSION_FILE.is_file()


class TelegramWorker(QThread):
    """Logs in (only if there is no saved session) and optionally sends a video note.

    The login session is saved in ~/.config/GlitchCam/personal_account.session,
    so the phone number / code / password are asked only the first time.
    """
    status = Signal(str)
    prompt = Signal(str, bool)      # text, is_secret
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, api_id, api_hash, destination="", video_path="", parent=None):
        super().__init__(parent)
        self.api_id = int(api_id)
        self.api_hash = api_hash
        self.destination = destination
        self.video_path = video_path
        self._answers = queue.Queue()

    def provide_answer(self, text):
        """Called from the UI thread; None means the user cancelled."""
        self._answers.put(text)

    def _ask(self, text, secret=False):
        self.prompt.emit(text, secret)
        answer = self._answers.get()
        if answer is None:
            raise RuntimeError("Login cancelled.")
        return answer

    def run(self):
        try:
            self.finished_ok.emit(asyncio.run(self._main()))
        except Exception as e:
            self.failed.emit(str(e) or e.__class__.__name__)

    async def _resolve(self, client, destination):
        dest = destination.strip()
        if dest.lstrip("-").isdigit():
            dest = int(dest)
        try:
            return await client.get_entity(dest)
        except ValueError:
            await client.get_dialogs()          # fill the entity cache, then retry
            return await client.get_entity(dest)

    async def _main(self):
        secure_config_dir()
        client = TelegramClient(str(SESSION_BASE), self.api_id, self.api_hash)
        try:
            self.status.emit("Connecting to Telegram…")
            await client.connect()
            if not await client.is_user_authorized():
                self.status.emit("First login: Telegram will ask for your phone and code.")
                await client.start(
                    phone=lambda: self._ask("Phone number with country code (e.g. +905xxxxxxxxx):"),
                    code_callback=lambda: self._ask("Login code that Telegram sent to your app/SMS:"),
                    password=lambda: self._ask("Two-step verification password:", True),
                )
            try:
                os.chmod(SESSION_FILE, 0o600)
            except OSError:
                pass
            me = await client.get_me()
            who = me.username and f"@{me.username}" or me.first_name or "your account"

            if not self.video_path:
                return f"Logged in as {who}. This login is saved — you won't be asked again."

            if not self.destination.strip():
                raise RuntimeError("Destination chat is empty.")
            self.status.emit("Sending video message…")
            entity = await self._resolve(client, self.destination)
            info = probe(self.video_path)
            attrs = [DocumentAttributeVideo(
                duration=max(1, int(round(info["duration"]))),
                w=NOTE_SIZE, h=NOTE_SIZE, round_message=True, supports_streaming=True)]
            await client.send_file(entity, self.video_path, video_note=True,
                                   attributes=attrs, supports_streaming=True)
            return f"Video message sent (logged in as {who})."
        finally:
            await client.disconnect()
