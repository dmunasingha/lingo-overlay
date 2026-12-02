"""Chat log: one line per phrase with the time, the voice, the language and what was said.

  21:04:13  Voice 2  [ZH]  我要买幻影 -> I'll buy Phantom
  21:04:15  Voice 1  [EN]  Spike down B.

Files go to logs/chat-YYYY-MM-DD_HH-MM-SS.txt (UTF-8), one per run.
"""

import threading
import time
from pathlib import Path


class ChatLog:
    def __init__(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / time.strftime("chat-%Y-%m-%d_%H-%M-%S.txt")
        self._lock = threading.Lock()

    @staticmethod
    def format(t_start, voice, lang, text, heard=None):
        said = f"{heard} -> {text}" if heard and heard != text else text
        who = f"{voice}  " if voice else ""
        return f"{time.strftime('%H:%M:%S', time.localtime(t_start))}  {who}[{lang.upper()}]  {said}"

    def write(self, t_start, voice, lang, text, heard=None):
        line = self.format(t_start, voice, lang, text, heard)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        return line
