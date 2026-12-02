"""Qwen with Opus-MT fallback, using fakes (no model, no server)."""

import pytest

from lingo_overlay.config import Config
from lingo_overlay.translate import llm


class Fake:
    languages = {"zh"}

    def __init__(self, out):
        self.out, self.calls, self.closed = out, 0, False

    def supports(self, lang):
        return lang in self.languages

    def translate(self, text, lang):
        self.calls += 1
        if isinstance(self.out, Exception):
            raise self.out
        return self.out

    def close(self):
        self.closed = True


def make(out):
    return llm.FallbackTranslator(Fake(out), Fake("opus"), log=lambda *a: None)


def test_primary_is_used_first():
    t = make("I have\nno ult")
    assert t.translate("我没大招", "zh") == "I have no ult"
    assert t.fallback.calls == 0


@pytest.mark.parametrize("bad", [OSError("refused"), "", "我没大招"])
def test_bad_answers_fall_back(bad):
    assert make(bad).translate("我没大招", "zh") == "opus"


def test_repeated_failures_turn_qwen_off():
    t = make(OSError("dead"))
    primary = t.primary
    for _ in range(llm.MAX_FAILURES + 2):
        assert t.translate("x", "zh") == "opus"
    assert t.primary is None and primary.closed and primary.calls == llm.MAX_FAILURES


def test_one_success_resets_the_count():
    t = make(OSError("slow"))
    t.translate("x", "zh")
    t.primary.out = "ok"
    assert t.translate("x", "zh") == "ok" and t._failures == 0


def test_unsupported_language_goes_to_fallback():
    t = make("qwen")
    assert t.translate("x", "ja") == "opus"


def test_missing_model_is_not_fatal(tmp_path):
    assert Config().mt_backend == "qwen"  # Opus-MT stays the fallback
    pytest.importorskip("llm_translate")
    assert llm.load_qwen(tmp_path, {"zh"}, 2, lambda *a: None) is None
