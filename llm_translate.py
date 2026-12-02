"""Gaming-aware text translation with a small local LLM (llama.cpp + Qwen2.5-1.5B-Instruct).

Opus-MT translates word for word: it mangles English agent names inside Chinese ("这个clo"
-> "this cl") and renders slang literally. A small instruction-tuned model, told that the
text is game voice chat, keeps names intact and translates slang by meaning.

Runs llama.cpp's own ``llama-server`` (MIT, official Windows CPU build) as a child process
bound to 127.0.0.1 only, so nothing leaves the PC. It inherits the translator's below-normal
priority. Model: Qwen2.5-1.5B-Instruct Q4_K_M (Apache-2.0), ~1 GB RAM.

Same interface as ``mt.TextTranslator``: ``languages``, ``supports()``, ``preload()``,
``translate(text, lang)``.
"""

import atexit
import json
import os
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

LLAMA_BUILD = "b12329"
LLAMA_URL = (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/"
             f"llama-{LLAMA_BUILD}-bin-win-cpu-x64.zip")
MODEL_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL_URL = f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/{MODEL_FILE}"

LANG_NAMES = {"zh": "Chinese", "yue": "Cantonese", "ja": "Japanese", "ko": "Korean",
              "ru": "Russian", "es": "Spanish", "pt": "Portuguese", "fr": "French",
              "de": "German", "tr": "Turkish", "ar": "Arabic", "vi": "Vietnamese", "th": "Thai"}

SYSTEM_PROMPT = (
    "You translate in-game voice chat from {lang} into short, natural English subtitles for a "
    "player of the tactical shooter VALORANT. The text comes from speech recognition, so it "
    "can be informal, fragmentary or slightly misheard. Translate by meaning, the way a gamer "
    "would say it in English. Keep English words, player names, agent names (e.g. Jett, Sage, "
    "Clove, Chamber, Viper), weapon names (Vandal, Phantom, Operator, Sheriff), map callouts "
    "(A site, B main, mid, heaven, spawn) and game terms (spike, plant, defuse, rotate, eco, "
    "ult) as they are, completing obviously cut-off ones (\"clo\" -> \"Clove\"). Output only the "
    "English subtitle, nothing else."
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LLMTranslator:
    def __init__(self, root, languages, threads=4, log=print, timeout=4):
        self.root = Path(root)
        self.languages = {code for code in languages if code in LANG_NAMES}
        self.threads = threads
        self.log = log
        self.timeout = timeout  # seconds per phrase: a late subtitle is useless
        self._proc = None
        self._port = None
        self._lock = threading.Lock()

    def supports(self, lang):
        return lang in self.languages

    def _paths(self):
        exe = self.root / f"llama.cpp-{LLAMA_BUILD}" / "llama-server.exe"
        return exe, self.root / MODEL_FILE

    def _start(self):
        exe, model = self._paths()
        for path, what in ((exe, f"llama.cpp {LLAMA_BUILD} ({LLAMA_URL})"), (model, f"{MODEL_FILE} ({MODEL_URL})")):
            if not path.is_file():
                raise FileNotFoundError(f"{path} missing - download {what}, see docs/SETUP.md")
        self._port = _free_port()
        args = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(self._port),
                "-t", str(self.threads), "-c", "2048", "--no-webui", "--log-disable"]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      creationflags=flags)
        atexit.register(self.close)
        deadline = time.time() + 60
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self._proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self._port}/health", timeout=1) as r:
                    if r.status == 200:
                        return
            except OSError:
                pass
            time.sleep(0.25)
        raise TimeoutError("llama-server did not start within 60 s")

    def preload(self):
        with self._lock:
            if self._proc is None:
                self._start()

    def translate(self, text, lang):
        self.preload()
        body = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT.format(lang=LANG_NAMES.get(lang, lang))},
                {"role": "user", "content": text.strip()},
            ],
            "temperature": 0.0,
            "max_tokens": 80,
            "cache_prompt": True,  # the system prompt stays in llama.cpp's cache between calls
        }
        req = urllib.request.Request(f"http://127.0.0.1:{self._port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)["choices"][0]["message"]["content"]
        return out.strip().strip('"').strip()

    def close(self):
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":  # quick manual check: python llm_translate.py 我特别讨厌这个clo
    import sys

    t = LLMTranslator(Path(__file__).resolve().parent / "models" / "llm", ["zh"],
                      threads=int(os.environ.get("LLM_THREADS", "4")))
    try:
        for line in sys.argv[1:]:
            t0 = time.perf_counter()
            print(f"{line} -> {t.translate(line, 'zh')}  ({time.perf_counter() - t0:.2f} s)")
    finally:
        t.close()
