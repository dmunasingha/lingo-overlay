import pytest

from lingo_overlay.config import Config
from lingo_overlay.hotkeys import parse_hotkey


@pytest.mark.parametrize("spec, want", [
    ("ctrl+alt+t", (0x3, 0x54)),
    ("Ctrl + Shift + F9", (0x6, 0x78)),
    ("f1", (0, 0x70)),
    ("alt+5", (0x1, 0x35)),
])
def test_parse(spec, want):
    assert parse_hotkey(spec) == want


@pytest.mark.parametrize("spec", ["ctrl+nope", "hyper+t", "ctrl+", ""])
def test_bad_hotkeys(spec):
    with pytest.raises(ValueError):
        parse_hotkey(spec)


def test_default_hotkeys_parse():
    cfg = Config()
    for name in ("hotkey_toggle", "hotkey_voice", "hotkey_replay", "hotkey_quit"):
        parse_hotkey(cfg[name])
