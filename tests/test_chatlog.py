import time

import numpy as np

from lingo_overlay.chatlog import ChatLog
from lingo_overlay.config import Config
from lingo_overlay.speakers import VoiceTracker

SEC = np.zeros(16000 * 2, dtype=np.float32)
SHORT = np.zeros(8000, dtype=np.float32)


def tracker_with(vectors, **kw):
    it = iter(vectors)
    return VoiceTracker(lambda audio: next(it), **kw)


def test_same_voice_gets_same_label():
    t = tracker_with([[1, 0, 0], [0.95, 0.1, 0], [0, 1, 0], [0.9, 0.05, 0.1]])
    assert t.identify(SEC)[0] == "Voice 1"
    assert t.identify(SEC)[0] == "Voice 1"
    assert t.identify(SEC)[0] == "Voice 2"
    assert t.identify(SEC)[0] == "Voice 1"


def test_short_phrase_never_starts_a_new_voice():
    t = tracker_with([[1, 0, 0], [0, 1, 0], [0.99, 0, 0.1]])
    assert t.identify(SEC)[0] == "Voice 1"
    assert t.identify(SHORT) == ("?", None)
    assert t.identify(SHORT)[0] == "Voice 1"  # but may match a known one
    assert len(t.voices) == 1


def test_threshold():
    t = tracker_with([[1, 0], [0.6, 0.8]], threshold=0.7)  # cosine 0.6
    t.identify(SEC)
    assert t.identify(SEC)[0] == "Voice 2"


def test_chat_log_line_and_file(tmp_path):
    log = ChatLog(tmp_path)
    t = time.mktime((2026, 11, 27, 21, 4, 13, 0, 0, -1))
    line = log.write(t, "Voice 2", "zh", "I'll buy Phantom", heard="我要买幻影")
    assert line == "21:04:13  Voice 2  [ZH]  我要买幻影 -> I'll buy Phantom"
    log.write(t, None, "en", "Spike down B.")
    assert log.path.read_text(encoding="utf-8").splitlines() == [
        line, "21:04:13  [EN]  Spike down B."]


def test_config_defaults_off():
    cfg = Config()
    assert not cfg.chat_log and not cfg.speaker_id
    assert cfg.chat_log_skipped and cfg.speaker_threshold == 0.5
