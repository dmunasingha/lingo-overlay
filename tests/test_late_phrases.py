"""Late or piled-up phrases go to the chat log only; unsure Chinese gets a second opinion."""

import queue
import threading
import time

import numpy as np
import pytest

pytest.importorskip("pywhispercpp")

from lingo_overlay import app  # noqa: E402
from lingo_overlay.asr import HALLUCINATIONS  # noqa: E402
from lingo_overlay.asr.whispercpp_backend import WhisperCppModel  # noqa: E402
from lingo_overlay.config import Config, ConfigError  # noqa: E402

AUDIO = np.zeros(16000, np.float32)


class Model:
    last_source = None

    def run(self, audio, *a):
        return "zh", 0.99, "hello"


def run_loop(monkeypatch, tmp_path, ages, **kw):
    cfg = Config(chat_log=True, **kw)
    monkeypatch.setattr(app, "load_model", lambda c: Model())
    monkeypatch.setattr(app, "load_lid", lambda c: None)
    monkeypatch.setattr(app, "load_voice_tracker", lambda *a: None)
    monkeypatch.setattr(app, "ROOT", tmp_path)
    seg, ui, tts = queue.Queue(), queue.Queue(), queue.Queue()
    for age in ages:
        seg.put((AUDIO, time.time() - age))
    state = {"quit": False, "enabled": True, "voice": False, "last": None}
    t = threading.Thread(target=app.translate_loop, args=(cfg, seg, ui, tts, state))
    t.start()
    time.sleep(1.0)
    state["quit"] = True
    t.join(3)
    subs = [m for m in list(ui.queue) if m[0] == "sub"]
    lines = next((tmp_path / "logs").glob("chat-*.txt")).read_text(encoding="utf-8").splitlines()
    return subs, lines


def test_on_time_is_shown_and_late_is_only_logged(monkeypatch, tmp_path):
    subs, lines = run_loop(monkeypatch, tmp_path, [0, 30], max_subtitle_lag_s=4.0)
    assert len(subs) == 1 and len(lines) == 2
    assert sum("late, not shown" in x for x in lines) == 1


def test_piled_up_phrases_are_kept_for_the_log(monkeypatch, tmp_path):
    subs, lines = run_loop(monkeypatch, tmp_path, [0] * 6, max_subtitle_lag_s=4.0)
    assert len(lines) == 6 and len(subs) == 3  # the three newest are shown


def test_no_limit_keeps_the_old_behaviour(monkeypatch, tmp_path):
    subs, lines = run_loop(monkeypatch, tmp_path, [30], max_subtitle_lag_s=0)
    assert len(subs) == 1 and "late" not in lines[0]


def test_limit_must_not_be_negative():
    with pytest.raises(ConfigError):
        Config(max_subtitle_lag_s=-1)


class MT:
    def supports(self, lang):
        return lang in {"zh", "yue"}

    def translate(self, text, lang):
        return f"EN({text})"


class ASR:
    languages = {"zh", "yue"}

    def __init__(self, lang):
        self.lang = lang

    def transcribe(self, audio):
        return "还少一个", self.lang


def model(probs, heard):
    m = WhisperCppModel.__new__(WhisperCppModel)
    m.hallucinations, m.mt, m.source_asr = set(HALLUCINATIONS), MT(), ASR(heard)
    m.last_source, m._skip, m._probs = None, set(), {}

    def detect(audio):
        m._probs = probs
        return probs

    m.detect_language = detect
    return m


def test_unsure_chinese_is_rescued():
    m = model({"zh": 0.45, "en": 0.2}, "zh")
    assert m.run(AUDIO, {"en"}, 0.25, 0.6) == ("zh", 0.45, "EN(还少一个)")


@pytest.mark.parametrize("probs,heard", [
    ({"zh": 0.45}, "en"), ({"ru": 0.5, "zh": 0.1}, "zh"), ({"en": 0.9}, "zh")])
def test_not_rescued(probs, heard):
    assert model(probs, heard).run(AUDIO, {"en"}, 0.25, 0.6)[2] is None
